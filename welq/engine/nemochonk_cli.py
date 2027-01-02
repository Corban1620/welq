"""CLI helpers for the NemoChonk-Nano-95B WELQ engine (exp146)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch


def load_tok(ckpt):
    try:
        from welq.models.registry import load_family_tokenizer
        tok, _tdir = load_family_tokenizer(ckpt)
        return tok
    except Exception:
        from transformers import AutoTokenizer
        ck = Path(ckpt)
        for cand in (ck / 'tokenizer', ck):
            if (cand / 'tokenizer.json').exists() or (cand / 'tokenizer_config.json').exists():
                return AutoTokenizer.from_pretrained(str(cand), trust_remote_code=True)
        return AutoTokenizer.from_pretrained(str(ck), trust_remote_code=True)


def encode_chat(tok, messages, add_generation_prompt=True, reasoning_effort='high',
                tools=None, extra_tools=None):
    """Canonical Mistral-v15 chat encoding shared with eval/serving."""
    from welq.chat.nemochonk_v15 import encode_chat as _encode_chat
    return _encode_chat(tok, messages, add_generation_prompt=add_generation_prompt,
                        reasoning_effort=reasoning_effort, tools=tools,
                        extra_tools=extra_tools)


def sample_tok(logits, temperature=0.0, top_p=0.95, top_k=0, generator=None):
    if temperature is None or float(temperature) <= 0.0:
        return int(logits.argmax().item())
    x = logits.detach().float() / float(temperature)
    if top_k and int(top_k) > 0:
        k = min(int(top_k), x.numel())
        vv, ii = torch.topk(x, k)
        y = torch.full_like(x, float('-inf')); y[ii] = vv; x = y
    if top_p and 0.0 < float(top_p) < 1.0:
        vv, ii = torch.sort(x, descending=True)
        pr = torch.softmax(vv, -1); cum = torch.cumsum(pr, -1)
        mask = cum > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
        y = torch.full_like(x, float('-inf')); y[ii[keep]] = vv[keep]; x = y
    probs = torch.softmax(x, -1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


@torch.no_grad()
def prompt_logits(eng, ids):
    logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
    return logits


@torch.no_grad()
def generate_text(eng, tok, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0,
                  graph=None, stop_ids=()):
    logits = prompt_logits(eng, ids)
    gen_seed = None
    generator = None
    if temperature and float(temperature) > 0.0:
        generator = torch.Generator(device=eng.dev)
        generator.manual_seed(int(time.time() * 1000) % (2 ** 31))
    cur = sample_tok(logits, temperature, top_p, top_k, generator)
    out = []
    for i in range(int(max_tokens)):
        if cur in stop_ids:
            break
        out.append(cur)
        if i + 1 >= int(max_tokens):
            break
        eng.step(cur, use_graph=bool(eng.captured if graph is None else graph))
        cur = sample_tok(eng.logits, temperature, top_p, top_k, generator)
    return out



def _layout_snapshot(eng):
    """Best-effort T1/T2/T3 tier layout snapshot without loading anything."""
    pl = getattr(eng, '_tier_placement', None)
    if pl is None:
        ctx = getattr(eng, '_tier_ctx', None) or {}
        pl = ctx.get('placement')
    if not pl:
        return dict(n_t1=0, n_t2=0, n_t3=0, bytes_t1=0, bytes_t2=0, bytes_t3=0,
                    t1_gib=0.0, t2_gib=0.0, t3_gib=0.0, t3_zero=True)
    def _g(k):
        return round(int(pl.get(k, 0) or 0) / 2**30, 4)
    return dict(n_t1=int(pl.get('n_t1', 0) or 0), n_t2=int(pl.get('n_t2', 0) or 0),
                n_t3=int(pl.get('n_t3', 0) or 0),
                bytes_t1=int(pl.get('bytes_t1', 0) or 0), bytes_t2=int(pl.get('bytes_t2', 0) or 0),
                bytes_t3=int(pl.get('bytes_t3', 0) or 0),
                t1_gib=_g('bytes_t1'), t2_gib=_g('bytes_t2'), t3_gib=_g('bytes_t3'),
                t3_zero=bool(int(pl.get('n_t3', 0) or 0) == 0))


def runtime_info(eng, sess=None, requested_spec_mode=None):
    """Consistent CLI/server startup + /health runtime metadata."""
    wcfg = getattr(eng, 'wcfg', None) or {}
    buckets = wcfg.get('buckets') or {}
    if sess is not None and hasattr(sess, 'spec_telemetry'):
        spec = sess.spec_telemetry()
    else:
        req = str(requested_spec_mode or 'off').lower()
        spec = dict(requested_spec_mode=req, resolved_spec_mode=req,
                    spec_mode_requested=req, spec_mode=req,
                    raw_post_dflash_headroom_gib=None,
                    projected_post_dflash_t1_gib=None,
                    lookup_enabled=bool(getattr(eng, 'lookup_engine', None) is not None),
                    dflash_loaded=False)
    try:
        peak_budget = float(os.environ.get('WELQ_DYN_T1_BUDGET_GIB', '14.80') or 14.80)
    except Exception:
        peak_budget = 14.80
    try:
        from welq import __version__ as _ver
    except Exception:
        _ver = '1.0.0'
    return dict(
        family='nemochonk', version=str(_ver),
        checkpoint=str(getattr(eng, 'ckpt', '')),
        tier=wcfg.get('tier'), text_bytes=wcfg.get('total_text_bytes'),
        total_text_ceiling=wcfg.get('total_text_ceiling'),
        total_text_slack=wcfg.get('total_text_slack'),
        buckets=buckets,
        t1_t2_layout=_layout_snapshot(eng),
        requested_spec_mode=spec.get('requested_spec_mode'),
        resolved_spec_mode=spec.get('resolved_spec_mode'),
        raw_post_dflash_headroom_gib=spec.get('raw_post_dflash_headroom_gib'),
        lookup_enabled=bool(spec.get('lookup_enabled')),
        dflash_loaded=bool(spec.get('dflash_loaded')),
        peak_budget_gib=peak_budget,
    )


def format_runtime_banner(info):
    """Human-readable startup banner (tier bytes, T1/T2 layout, spec mode, peak budget)."""
    lay = info.get('t1_t2_layout') or {}
    raw = info.get('raw_post_dflash_headroom_gib')
    raw_s = 'n/a' if raw is None else f'{float(raw):.4f}'
    return (f"startup: family={info.get('family', 'nemochonk')} version={info.get('version', '1.0.0')} "
            f"checkpoint={info.get('checkpoint')} tier={info.get('tier')} "
            f"text_bytes={info.get('text_bytes')} ceiling={info.get('total_text_ceiling')} "
            f"slack={info.get('total_text_slack')} "
            f"T1/T2/T3={lay.get('t1_gib', 0.0):.3f}/{lay.get('t2_gib', 0.0):.3f}/{lay.get('t3_gib', 0.0):.3f} GiB "
            f"(n={lay.get('n_t1', 0)}/{lay.get('n_t2', 0)}/{lay.get('n_t3', 0)}) "
            f"spec_mode={info.get('requested_spec_mode')}->{info.get('resolved_spec_mode')} "
            f"raw_post_dflash_headroom_gib={raw_s} peak_budget_gib={info.get('peak_budget_gib', 0.0):.2f} "
            f"lookup_enabled={bool(info.get('lookup_enabled'))} dflash_loaded={bool(info.get('dflash_loaded'))}")

def _default_dflash_path():
    import os
    env = (os.environ.get('WELQ_NEMO_DFLASH_PATH')
           or os.environ.get('WELQ_DFLASH153') or '')
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'


def _make_spec_session(eng, spec_mode, dflash_path=None):
    from .nemochonk_dflash_spec import NemoChonkDFlashSession
    from .dflash2_nemochonk import NemoChonkDFlash2
    path = Path(dflash_path) if dflash_path else _default_dflash_path()
    factory = None
    if spec_mode in ('auto', 'dflash') and path.exists():
        factory = lambda: NemoChonkDFlash2(eng, str(path), verbose=False)
    return NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                  dflash_factory=factory, spec_mode=spec_mode)


def _make_engine(a, oc):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    return NemoChonkEngine(
        a.checkpoint, max_ctx=a.max_ctx, kv_dtype=a.kv_dtype, verbose=False,
        offload=oc.mode, vram_budget_gb=oc.vram_budget_gb, ram_budget_gb=oc.ram_budget_gb,
        offload_cpu_threads=oc.cpu_threads, prefill_head_alias=oc.prefill_head_alias,
        engram_direct_io=oc.engram_direct_io, offload_experts=oc.experts_path,
        offload_admit_margin=oc.admit_margin, offload_policy=oc.policy,
        tokenizer_dir=getattr(a, 'model_dir', None) or None)


def run_main(argv=None):
    import argparse
    from welq.engine.offload.config import add_offload_args, config_from_args
    ap = argparse.ArgumentParser(prog='welq run (nemochonk)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--max-ctx', type=int, default=32768)
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4', 'fp32'], default='bf16')
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--raw-prompt', action='store_true',
                    help='Tokenize --prompt directly instead of applying a chat template')
    ap.add_argument('--spec-mode', choices=['auto', 'dflash', 'lookup', 'off'], default='off',
                    help='Session speculation mode: auto=raw post-DFlash VRAM headroom '
                         '(<1.0 GiB -> lookup, else dflash); dflash=explicit DFlash-2+Lookup; '
                         'lookup=zero-VRAM suffix lookup; off=target-only (run default off)')
    ap.add_argument('--dflash-path', default=None, help='Frozen DFlash-2 directory override')
    add_offload_args(ap)
    a = ap.parse_args(argv)
    oc = config_from_args(a)
    if str(getattr(a, 'spec_mode', 'off')).lower() != 'off':
        from .nemochonk_dflash_spec import install_spec_runtime_defaults
        install_spec_runtime_defaults(os.environ, getattr(a, 'spec_mode', 'auto'))
    tok = load_tok(a.model_dir or a.checkpoint)
    t_load = time.perf_counter()
    eng = _make_engine(a, oc)
    eng.capture_graph(); eng.reset_state()
    load_s = time.perf_counter() - t_load
    sess = None
    if getattr(a, 'spec_mode', 'off') != 'off':
        sess = _make_spec_session(eng, a.spec_mode, getattr(a, 'dflash_path', None))
    _ri = runtime_info(eng, sess, getattr(a, 'spec_mode', 'off'))
    print(format_runtime_banner(_ri), flush=True)
    if a.raw_prompt:
        ids = [int(x) for x in tok(a.prompt, add_special_tokens=True)['input_ids']]
    else:
        ids = encode_chat(tok, [{'role': 'user', 'content': a.prompt}], add_generation_prompt=True)
    if not ids:
        raise SystemExit('prompt encoded to zero tokens')
    if len(ids) > a.max_ctx:
        raise SystemExit(f'prompt is {len(ids)} tokens > --max-ctx {a.max_ctx}')
    eos = int(getattr(tok, 'eos_token_id', None) or 2)
    t0 = time.perf_counter()
    if sess is not None:
        sess.reset_state()
        sess.prefill_cached(ids, sample=False)
        prefill_s = time.perf_counter() - t0
        gen = []; decode_s = 0.0
        while len(gen) < int(a.max_tokens):
            em, _rec = sess.step_greedy()
            for t in em:
                if int(t) == eos or len(gen) >= int(a.max_tokens):
                    break
                gen.append(int(t))
            if gen and gen[-1] == eos:
                break
        tok0 = gen[0] if gen else 0
    else:
        logits = prompt_logits(eng, ids)
        tok0 = int(logits.argmax().item())
        prefill_s = time.perf_counter() - t0
        gen = []
        cur = tok0
        decode_s = 0.0
        for i in range(a.max_tokens):
            if cur == eos:
                break
            gen.append(cur)
            if i + 1 < a.max_tokens:
                td = time.perf_counter()
                eng.step(cur, use_graph=eng.captured)
                decode_s += time.perf_counter() - td
                cur = eng.get_argmax()
    text = tok.decode(gen, skip_special_tokens=False)
    print(f'checkpoint: {a.checkpoint}')
    print(f'family: nemochonk  kv_dtype: {a.kv_dtype}  max_ctx: {a.max_ctx}  prompt_tokens: {len(ids)}')
    print(f'response: {text}')
    print(f'prefill: {len(ids) / max(prefill_s, 1e-9):.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    if decode_s > 0:
        print(f'decode: {max(1, len(gen) - 1) / decode_s:.1f} tok/s ({len(gen)} tokens in {decode_s:.3f} s)')
    v = eng.vram_gib()
    print(f"vram: {v['alloc']:.3f} GiB allocated, {v['reserved']:.3f} GiB reserved, "
          f"{v['peak_alloc']:.3f} GiB peak alloc, {v['peak_reserved']:.3f} GiB peak reserved")
    st = eng.offload_stats()
    print('offload: ' + json.dumps({k: st[k] for k in st if k in (
        'offload_mode', 'adaptive_hit_pct', 'n_hits', 'n_misses', 'vram_gib', 'rss_gib')},
        sort_keys=True))
    _ri = runtime_info(eng, sess, getattr(a, 'spec_mode', 'off'))
    print('spec: ' + json.dumps({k: _ri[k] for k in (
        'requested_spec_mode', 'resolved_spec_mode', 'raw_post_dflash_headroom_gib',
        'lookup_enabled', 'dflash_loaded', 'peak_budget_gib')}, sort_keys=True))
    if a.bench:
        n = 16
        cur = tok0
        tw = time.perf_counter()
        for _ in range(n):
            eng.step(cur, use_graph=eng.captured)
            cur = eng.get_argmax()
        torch.cuda.synchronize()
        bw = time.perf_counter() - tw
        print(f'bench: decode wall {n / bw:.2f} tok/s  load {load_s:.2f} s')
        print(f"bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / "
              f"{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved")
    return 0


def serve_main(argv=None):
    import argparse
    from welq.engine.offload.config import add_offload_args, config_from_args
    from welq.engine.nemochonk_server import run_nemochonk_server
    ap = argparse.ArgumentParser(prog='welq serve (nemochonk)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=32768)
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4', 'fp32'], default='bf16')
    ap.add_argument('--default-max-tokens', type=int, default=512)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--lookup', action='store_true', help='Enable Lookup suffix hooks (legacy shorthand for --spec-mode lookup)')
    ap.add_argument('--spec-mode', choices=['auto', 'dflash', 'lookup', 'off'], default='auto',
                    help='Session speculation mode: auto=raw post-DFlash VRAM headroom '
                         '(<1.0 GiB -> lookup, else dflash); dflash=explicit DFlash-2+Lookup; '
                         'lookup=zero-VRAM suffix lookup; off=target-only (serve default auto)')
    ap.add_argument('--dflash-path', default=None, help='Frozen DFlash-2 directory override')
    ap.add_argument('--grammar', action='store_true', help='Default strict grammar enforcement when request omits response_format')
    ap.add_argument('--vision-weights', default=None, help='Safetensors NemoChonk vision tower + projector weights for elastic GPU vision')
    add_offload_args(ap)
    a, _unknown = ap.parse_known_args(argv)
    if getattr(a, 'lookup', False) and not any(x == '--spec-mode' or x.startswith('--spec-mode=') for x in (argv or [])):
        a.spec_mode = 'lookup'
    return run_nemochonk_server(a)
