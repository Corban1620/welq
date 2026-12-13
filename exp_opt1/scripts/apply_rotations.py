#!/usr/bin/env python3
"""Apply learned rotations to an HF checkpoint, with an FP invariance check first.

--verify-only: compare rotated BF16 logits against the original model on a few
windows. This must be near-zero before any expensive Cayley SGD run.

Default: write a rotated HF checkpoint usable by stock exllamav3 convert.py.
"""
import argparse
import gc
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rot_lib import (init_rotations, materialise, ensure_untied,  # noqa: E402
                     ensure_rotation_metadata, folded_weight, iter_linear_targets)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_HF_DIR"), required=True)
    ap.add_argument("--rotations", default=os.environ.get("ROT_CHECKPOINT"))
    ap.add_argument("--out", default=os.environ.get("ROTATED_MODEL_DIR"))
    ap.add_argument("--cal-dir", default=os.environ.get("ROT_CAL_DIR"))
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--linear-only", action="store_true",
                    help="per-linear gain-fold check (valid for identity R only)")
    ap.add_argument("--max-modules", type=int, default=None,
                    help="limit linear-only check to first N modules")
    ap.add_argument("--attn-impl", default=os.environ.get("ROT_ATTN_IMPL", ""),
                    help="e.g. eager to avoid Triton JIT during verification")
    ap.add_argument("--force-cuda", action="store_true",
                    help="after folding, move model to cuda (small proxy only)")
    ap.add_argument("--identity", action="store_true", help="use identity rotations (math-only check)")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--dtype", default=os.environ.get("ROT_DTYPE", "bfloat16"))
    ap.add_argument("--max-abs-tol", type=float, default=0.05)
    ap.add_argument("--max-kl-tol", type=float, default=1e-3)
    return ap.parse_args()


def load_windows(args, model):
    if args.cal_dir and os.path.exists(os.path.join(args.cal_dir, "meta.json")):
        files = sorted(f for f in os.listdir(args.cal_dir) if f.startswith("teacher_") and f.endswith(".pt"))
        return [torch.load(os.path.join(args.cal_dir, f), map_location="cpu", weights_only=True)["input_ids"]
                for f in files[:args.rows]]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(load_dataset(
        os.environ.get("DATASET", "Salesforce/wikitext"),
        os.environ.get("DATASET_CONFIG", "wikitext-2-raw-v1"),
        split=os.environ.get("DATASET_SPLIT", "test"))["text"])
    ids = tok.encode(text, add_special_tokens=False)
    return [torch.tensor(ids[i:i + 256]).unsqueeze(0)
            for i in range(0, min(args.rows * 256, len(ids) - 256), 256)]


def logits_for(model, windows, vocab):
    out = []
    with torch.inference_mode():
        for ids in windows:
            x = ids.to(model.device)
            out.append(model(input_ids=x, use_cache=False).logits[0].cpu())
    return out


def compare(original, rotated, vocab, chunk=256):
    max_abs = mean_abs = kl_sum = n = 0.0
    for a, b in zip(original, rotated):
        a = a[:, :vocab].float()
        b = b[:, :vocab].float()
        max_abs = max(max_abs, (a - b).abs().max().item())
        mean_abs += (a - b).abs().mean().item()
        for i in range(0, a.shape[0], chunk):
            la = F.log_softmax(a[i:i + chunk], dim=-1)
            lb = F.log_softmax(b[i:i + chunk], dim=-1)
            kl_sum += F.kl_div(la, lb.exp(), reduction="batchmean").item() * (min(i + chunk, a.shape[0]) - i)
        n += a.shape[0]
    return max_abs, mean_abs / len(original), kl_sum / max(n, 1)


def linear_invariance(model, R, cfg, rows=4, seed=0, max_modules=None):
    """Compare every folded linear's output against the unfolded weight.

    This validates norm-gain absorption, R1 placement, and the GQA-aware R2
    V->O mapping without running attention (and its JIT compilation).
    """
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    worst, details = 0.0, []
    for idx, (mod, kind, li, norm) in enumerate(iter_linear_targets(model)):
        if max_modules is not None and idx >= max_modules:
            break
        w0 = mod.weight.detach()
        gain = norm.weight.detach() if norm is not None else None
        w1 = folded_weight(kind, w0.clone(), R, cfg, gain, li, fake_bits=16).to(w0.dtype)
        if kind == "embed":
            ids = torch.randint(0, w0.shape[0], (rows, 8), generator=gen, device=dev)
            y0, y1 = F.embedding(ids, w0), F.embedding(ids, w1)
        else:
            x = torch.randn(rows, w0.shape[1], generator=gen, dtype=w0.dtype, device=dev)
            # Original applies the RMSNorm gain to the activation; folded form
            # applies it to the weight instead.
            x0 = x * gain if gain is not None else x
            y0, y1 = F.linear(x0, w0), F.linear(x, w1)
        d = (y0 - y1).abs().max().item()
        rel = d / (y0.abs().max().item() + 1e-6)
        worst = max(worst, rel)
        details.append((kind, li, rel))
    return worst, details


def main():
    args = get_args()
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, args.dtype)
    print(f"-- Loading original model {args.model}", flush=True)
    kwargs = dict(torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True)
    if args.attn_impl:
        kwargs["attn_implementation"] = args.attn_impl
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    vocab = model.config.vocab_size

    if args.identity:
        cfg = model.config
        d = int(cfg.hidden_size)
        hd = getattr(cfg, "head_dim", None) or d // int(cfg.num_attention_heads)
        n_kv = int(cfg.num_key_value_heads)
        nl = int(cfg.num_hidden_layers)
        R = {"R1": torch.eye(d),
             "R2": torch.eye(hd).unsqueeze(0).unsqueeze(0).repeat(nl, n_kv, 1, 1),
             "head_dim": hd, "num_kv_heads": n_kv, "hidden_size": d,
             "num_layers": nl, "seed": -1}
    else:
        if not args.rotations:
            raise SystemExit("--rotations is required unless --identity is set")
        R = ensure_rotation_metadata(
            torch.load(args.rotations, map_location="cpu", weights_only=True), model.config)

    if args.linear_only:
        ensure_untied(model)
        if args.force_cuda:
            model.to("cuda")
            R = {k: (v.to("cuda") if isinstance(v, torch.Tensor) else v) for k, v in R.items()}
        worst, details = linear_invariance(model, R, model.config, max_modules=args.max_modules)
        for kind, li, d in details:
            if d > 1e-5:
                print(f"-- {kind} layer={li}: max_abs_diff={d:.6g}", flush=True)
        print(json.dumps({"check": "linear-only", "worst_max_abs": worst,
                          "modules": len(details)}, indent=2))
        if worst > args.max_abs_tol:
            raise SystemExit(1)
        print("-- LINEAR INVARIANCE: PASS", flush=True)
        return

    windows = load_windows(args, model)[:args.rows]
    original = logits_for(model, windows, vocab)
    untied = ensure_untied(model)
    materialise(model, R, model.config, device="cuda" if args.force_cuda else "cpu")
    print("-- Rotations folded into weights" + (" (lm_head untied)" if untied else ""), flush=True)
    if args.force_cuda:
        model.to("cuda")
        print("-- Moved folded proxy model to cuda", flush=True)

    rotated = logits_for(model, windows, vocab)
    max_abs, mean_abs, kl = compare(original, rotated, vocab)
    print(json.dumps({"max_abs_diff": max_abs, "mean_abs_diff": mean_abs, "kl": kl}, indent=2))
    ok = max_abs <= args.max_abs_tol and kl <= args.max_kl_tol
    print("-- FP INVARIANCE:", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        raise SystemExit(1)
    if args.verify_only:
        return

    if not args.out:
        raise SystemExit("--out is required unless --verify-only is set")
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    except Exception as e:
        print(f"-- tokenizer copy failed: {e}", file=sys.stderr)
    print(f"-- Rotated checkpoint written to {args.out}")


if __name__ == "__main__":
    main()
