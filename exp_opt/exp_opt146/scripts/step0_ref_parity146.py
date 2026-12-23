"""exp146 Step 0: reference parity of welq.models.nemochonk vs official modeling_nemochonk.

Protocol (fast, low-memory):
  1. Generate 16 greedy tokens from one real prompt with the streaming reference model
     (``experts='lazy'``: dense/router weights + only router-selected MXFP4 expert slices
     via safe_open get_slice, file handles closed after every layer).
  2. Run ONE lockstep forward pass of our layer-streaming model and the official
     HuggingFace ``NemoChonkDecoderLayer`` / ``WideResidualReader`` / ``NemoChonkRMSNorm``
     modules over the full 39-token sequence ``[prompt (23) + 16 generated tokens]``.
     Each layer's weights are streamed once from disk and shared by both implementations
     through ``forward_streaming``'s layer_hook; source shard handles are closed after
     every layer.
  3. Compare logits at all 39 positions (max_abs <= 1e-3), final hidden states, and the
     greedy argmax at the 16 generated positions against both the generated tokens and
     the official reference (16/16 required).

Writes one row kind='step0_ref_parity146' to results/step0_ref_parity146.jsonl.
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "exp_opt" / "exp_opt146"
WORK = EXP / "work"
SRC_ROOT = WORK / "src_root"
SRC_SHARDS = WORK / "src_shards"
RES = EXP / "results"

# Our production reference package + official source modules (script-only sys.path).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from welq.models.nemochonk import (  # noqa: E402
    NemoChonkHFStore,
    NemoChonkKVCache,
    NemoChonkModel,
    NemoChonkTextConfig,
)

DEFAULT_PROMPT = (
    "The capital of France is Paris. In one sentence, explain why the sky appears "
    "blue during a clear day."
)


def peak_rss_gb() -> float:
    # ru_maxrss is KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def current_rss_gb() -> float:
    try:
        with open("/proc/self/statm", "r") as f:
            pages = int(f.read().split()[1])
        return pages * (4096 / (1024.0 ** 3))
    except Exception:
        return peak_rss_gb()


def check_mem(limit_gb: float, where: str) -> None:
    peak = peak_rss_gb()
    cur = current_rss_gb()
    if peak > limit_gb:
        raise MemoryError(
            f"RSS limit exceeded at {where}: peak={peak:.2f} GiB current={cur:.2f} GiB > {limit_gb} GiB"
        )


def wait_for_shards(store: NemoChonkHFStore, max_wait: float) -> None:
    t0 = time.time()
    last_log = -1e9
    while True:
        missing = store.missing_shards()
        if not missing:
            return
        elapsed = time.time() - t0
        if elapsed > max_wait:
            raise TimeoutError(f"source shards still incomplete after {max_wait:.0f}s: {missing}")
        if time.time() - last_log >= 15.0:
            print(
                f"[wait] {len(missing)} shards missing (e.g. {missing[:3]}); "
                f"waited {elapsed:.0f}s / {max_wait:.0f}s",
                flush=True,
            )
            last_log = time.time()
        time.sleep(5.0)


def load_official_modules():
    import configuration_nemochonk as hf_cfg_mod
    import modeling_nemochonk as hf_mod

    return hf_cfg_mod, hf_mod


def append_result(out_path: Path, rec: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") != "step0_ref_parity146":
                rows.append(r)
    rows.append(rec)
    out_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wait", type=float, default=1200.0, help="seconds to wait for source shards")
    ap.add_argument("--n-tokens", type=int, default=16, help="number of greedy tokens to compare")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-rss-gb", type=float, default=12.0, help="abort if process peak RSS exceeds this")
    ap.add_argument("--out", default=str(RES / "step0_ref_parity146.jsonl"))
    args = ap.parse_args()

    t_start = time.time()
    out_path = Path(args.out)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    cfg = NemoChonkTextConfig.from_json(SRC_ROOT / "config.json")
    counts = cfg.layer_counts()
    print(f"[cfg] layer_pattern={cfg.hybrid_layer_pattern}", flush=True)
    print(
        f"[cfg] parsed layers={counts['n_layers']} gdp={counts['n_gdp']} "
        f"sparse_mqa={counts['n_sparse_mqa']} dense={counts['n_dense']} "
        f"moe={counts['n_moe']} no_ffn={counts['n_no_ffn']}",
        flush=True,
    )

    hf_cfg_mod, hf_mod = load_official_modules()
    hf_raw = json.loads((SRC_ROOT / "config.json").read_text())
    ocfg = hf_cfg_mod.NemoChonkTextConfig(**hf_raw["text_config"])
    assert [s["mixer_type"] for s in cfg.layer_specs] == [s["mixer_type"] for s in ocfg.layer_specs]
    assert [s["ffn_type"] for s in cfg.layer_specs] == [s["ffn_type"] for s in ocfg.layer_specs]
    assert len(cfg.layer_specs) == ocfg.num_hidden_layers == 40

    store = NemoChonkHFStore(SRC_SHARDS)
    print(f"[wait] checking {len(store.all_shards())} source shards in {SRC_SHARDS}", flush=True)
    wait_for_shards(store, args.max_wait)
    print(f"[wait] all shards present after {time.time() - t_start:.1f}s", flush=True)

    model = NemoChonkModel(store, cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(SRC_ROOT), trust_remote_code=True)
    ids = tok(args.prompt, return_tensors="pt")["input_ids"].long()
    prompt_ids = ids.to(device)
    prompt_tokens = int(prompt_ids.shape[1])
    print(f"[prompt] tokens={prompt_tokens} ids={prompt_ids[0].tolist()}", flush=True)

    # Resident boundary weights (same tensors shared by both implementations).
    embed_w = store.text_tensor("embed_tokens.weight", device=device, dtype=dtype)
    head_w = store.tensor("lm_head.weight", device=device, dtype=dtype)
    readout_w = store.text_tensor("wide_residual_readout.read_logit", device=device, dtype=dtype)
    fnorm_w = store.text_tensor("norm.weight", device=device, dtype=dtype)
    store.close_files()
    gc.collect()
    print(
        f"[mem] after boundary weights: rss={current_rss_gb():.2f} GiB peak={peak_rss_gb():.2f} GiB",
        flush=True,
    )

    # Official final norm + wide readout modules (meta init, assigned real weights).
    with torch.device("meta"):
        hf_reader = hf_mod.WideResidualReader(cfg.wide_residual_num_streams)
        hf_norm = hf_mod.NemoChonkRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    hf_reader.load_state_dict({"read_logit": readout_w}, strict=True, assign=True)
    hf_norm.load_state_dict({"weight": fnorm_w}, strict=True, assign=True)
    hf_reader.eval()
    hf_norm.eval()

    n_tokens = int(args.n_tokens)
    rec: Dict[str, Any] = {
        "kind": "step0_ref_parity146",
        "artifact": "NemoChonk-Nano-95B-A7B-Preview-HF",
        "source_dir": str(SRC_SHARDS),
        "our_reference": "welq/models/nemochonk.py pure-PyTorch layer-streaming NemoChonkModel.forward_streaming",
        "hf_reference": (
            "work/src_root/modeling_nemochonk.py NemoChonkDecoderLayer + WideResidualReader + "
            "NemoChonkRMSNorm (official modules on meta, same streamed layer weights assigned)"
        ),
        "layer_pattern": cfg.hybrid_layer_pattern,
        "layer_counts": counts,
        "layer_pattern_note": (
            "parsed from hybrid_layer_pattern: 40 layers = 32 GDP + 8 SparseMQA mixers; "
            "FFN = 4 dense + 28 ShortcutMoE + 8 none (not 12 dense)"
        ),
        "tokenizer": "transformers.AutoTokenizer from work/src_root (Tekken)",
        "prompt": args.prompt,
        "prompt_tokens": prompt_tokens,
        "prompt_token_ids": prompt_ids[0].tolist(),
        "n_layers": cfg.num_hidden_layers,
        "n_generated_tokens": n_tokens,
        "device": str(device),
    }

    try:
        # ---- 1. Greedy generation (lazy dense + selected expert slices) ----
        our_cache = NemoChonkKVCache(cfg)
        gen_tokens: List[int] = []
        gen_pass_times: List[float] = []
        gen_wall = 0.0
        last_token: Optional[int] = None
        for step in range(n_tokens):
            step_ids = prompt_ids if step == 0 else torch.tensor([[last_token]], dtype=torch.long, device=device)
            t0 = time.time()
            out = model.forward_streaming(
                input_ids=step_ids,
                cache=our_cache,
                use_cache=True,
                device=device,
                dtype=dtype,
                experts="lazy",
                compute_logits=True,
                embed_weight=embed_w,
                head_weight=head_w,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            tok_id = int(out.logits[0, -1].argmax(dim=-1))
            gen_tokens.append(tok_id)
            last_token = tok_id
            gen_pass_times.append(round(dt, 2))
            gen_wall += dt
            print(
                f"[gen {step:02d}] seq={int(step_ids.shape[1]):2d} token={tok_id} "
                f"{dt:.2f}s rss={current_rss_gb():.2f} peak={peak_rss_gb():.2f} GiB",
                flush=True,
            )
            del out
            check_mem(args.max_rss_gb, f"generation step {step}")
        print(
            f"[gen] tokens={gen_tokens} wall={gen_wall:.1f}s "
            f"rss={current_rss_gb():.2f} GiB peak={peak_rss_gb():.2f} GiB",
            flush=True,
        )

        # ---- 2. Single lockstep 39-token parity pass ----
        gen_tensor = torch.tensor([gen_tokens], dtype=torch.long, device=device)
        full_ids = torch.cat([prompt_ids, gen_tensor], dim=1)
        seq_len = int(full_ids.shape[1])
        print(
            f"[parity] full sequence length={seq_len} (prompt {prompt_tokens} + {n_tokens} generated)",
            flush=True,
        )

        layer_max = [0.0] * cfg.num_hidden_layers
        layer_sum = [0.0] * cfg.num_hidden_layers

        hf_streams: Optional[torch.Tensor] = None

        def seed_hf_streams(ids_full: torch.Tensor) -> None:
            nonlocal hf_streams
            emb = F.embedding(ids_full, embed_w).to(dtype)
            hf_streams = emb.unsqueeze(2).expand(
                1, ids_full.shape[1], cfg.wide_residual_num_streams, cfg.hidden_size
            ).contiguous()

        def layer_hook(L: int, w: Dict[str, torch.Tensor], streams_our: torch.Tensor) -> None:
            nonlocal hf_streams
            assert hf_streams is not None
            check_mem(args.max_rss_gb, f"parity layer {L}")
            with torch.device("meta"):
                block = hf_mod.NemoChonkDecoderLayer(ocfg, L, ocfg.layer_specs[L])
            block.load_state_dict(w, strict=True, assign=True)
            block.eval()
            out = block(hf_streams, attention_mask=None, past_key_values=None)
            if isinstance(out, tuple):
                out = out[0]
            hf_streams = out
            d = (hf_streams.float() - streams_our.float()).abs()
            layer_max[L] = float(d.max())
            layer_sum[L] = float(d.mean())
            del block, d

        seed_hf_streams(full_ids)
        t_pass0 = time.time()
        out_full = model.forward_streaming(
            input_ids=full_ids,
            cache=None,
            use_cache=False,
            device=device,
            dtype=dtype,
            experts="packed",
            compute_logits=True,
            layer_hook=layer_hook,
            embed_weight=embed_w,
            head_weight=head_w,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        parity_pass_wall = time.time() - t_pass0
        check_mem(args.max_rss_gb, "parity pass end")

        hf_hidden = hf_norm(hf_reader(hf_streams))
        hidden_max_abs = float((hf_hidden.float() - out_full.last_hidden.float()).abs().max())
        if cfg.unemb_logits_in_fp32:
            hf_logits = F.linear(hf_hidden.float(), head_w.float())
        else:
            hf_logits = F.linear(hf_hidden, head_w)
        assert out_full.logits is not None
        logit_diff = (out_full.logits.float() - hf_logits.float()).abs()  # [1, seq, vocab]
        logits_max_abs = float(logit_diff.max())
        logits_mean_abs = float(logit_diff.mean())
        logits_max_per_pos = [float(x) for x in logit_diff[0].amax(dim=-1).tolist()]
        del logit_diff, hf_hidden

        our_am = out_full.logits[0].argmax(dim=-1).tolist()  # [seq]
        hf_am = hf_logits[0].argmax(dim=-1).tolist()  # [seq]
        assert len(our_am) == len(hf_am) == seq_len
        gen_positions = list(range(prompt_tokens - 1, prompt_tokens - 1 + n_tokens))
        our_matches_gen = sum(our_am[pos] == gen_tokens[k] for k, pos in enumerate(gen_positions))
        official_matches_gen = sum(hf_am[pos] == gen_tokens[k] for k, pos in enumerate(gen_positions))
        greedy_matches = sum(
            (our_am[pos] == gen_tokens[k]) and (hf_am[pos] == gen_tokens[k])
            for k, pos in enumerate(gen_positions)
        )
        argmax_match_all = sum(a == b for a, b in zip(our_am, hf_am))

        max_layer_stream = max(layer_max)
        pass_logits = logits_max_abs <= 1e-3
        pass_greedy = (
            greedy_matches == n_tokens
            and our_matches_gen == n_tokens
            and official_matches_gen == n_tokens
        )
        passed = bool(pass_logits and pass_greedy)
        wall_s = time.time() - t_start
        peak_cuda_gb = (
            torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
        )

        rec.update(
            {
                "n_tokens_checked": seq_len,
                "generated_tokens": gen_tokens,
                "generated_token_ids": gen_tokens,
                "generated_positions": gen_positions,
                "greedy_matches": int(greedy_matches),
                "greedy_matches_our": int(our_matches_gen),
                "greedy_matches_official": int(official_matches_gen),
                "greedy_pct": 100.0 * greedy_matches / max(n_tokens, 1),
                "argmax_match_all_positions": int(argmax_match_all),
                "logits_max_abs": logits_max_abs,
                "logits_mean_abs": logits_mean_abs,
                "logits_max_abs_per_pos": logits_max_per_pos,
                "hidden_max_abs": hidden_max_abs,
                "layer_stream_max": max_layer_stream,
                "layer_stream_max_abs": layer_max,
                "layer_stream_mean_abs": layer_sum,
                "pass_logits": bool(pass_logits),
                "pass_greedy": bool(pass_greedy),
                "pass": passed,
                "status": "PASS" if passed else "FAIL",
                "logits_tol": 1e-3,
                "generation_wall_s": round(gen_wall, 1),
                "generation_pass_s": gen_pass_times,
                "parity_pass_wall_s": round(parity_pass_wall, 1),
                "wall_s": round(wall_s, 1),
                "peak_rss_gb": round(peak_rss_gb(), 2),
                "peak_cuda_gb": round(peak_cuda_gb, 2),
                "max_rss_limit_gb": args.max_rss_gb,
            }
        )
        append_result(out_path, rec)
        print(
            json.dumps(
                {
                    k: rec[k]
                    for k in (
                        "generated_tokens",
                        "greedy_matches",
                        "greedy_matches_our",
                        "greedy_matches_official",
                        "n_tokens_checked",
                        "logits_max_abs",
                        "hidden_max_abs",
                        "layer_stream_max",
                        "parity_pass_wall_s",
                        "generation_wall_s",
                        "wall_s",
                        "peak_rss_gb",
                        "peak_cuda_gb",
                        "status",
                    )
                },
                indent=2,
            ),
            flush=True,
        )
        assert pass_logits, f"logits max_abs {logits_max_abs:.3e} > 1e-3"
        assert pass_greedy, (
            f"greedy mismatch: both={greedy_matches} our={our_matches_gen} "
            f"official={official_matches_gen} / {n_tokens}"
        )
    except Exception as e:  # record FAIL (e.g. RSS guard) before surfacing the error
        rec.update(
            {
                "status": "FAIL",
                "pass": False,
                "error": f"{type(e).__name__}: {e}",
                "wall_s": round(time.time() - t_start, 1),
                "peak_rss_gb": round(peak_rss_gb(), 2),
                "n_tokens_checked": prompt_tokens + n_tokens,
                "generated_tokens": locals().get("gen_tokens", []),
                "greedy_matches": locals().get("greedy_matches", 0),
            }
        )
        append_result(out_path, rec)
        raise
    finally:
        store.close_files()


if __name__ == "__main__":
    main()
