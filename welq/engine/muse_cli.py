"""CLI + OpenAI-compatible server helpers for the Muse-Glimmer WELQ family."""
from __future__ import annotations
import json, time, threading, traceback
from pathlib import Path
import torch

DATE = '2026-12-20'


def encode_chat(tok, messages, add_generation_prompt=True, extra_kwargs=None):
    kw = dict(add_generation_prompt=add_generation_prompt, current_date=DATE, tokenize=False)
    if extra_kwargs:
        kw.update(extra_kwargs)
    try:
        txt = tok.apply_chat_template(messages, **kw)
    except Exception:
        messages = [m for m in messages if m.get('role') in ('system', 'user', 'assistant')]
        for m in messages:
            m['content'] = m.get('content') if isinstance(m.get('content'), str) else str(m.get('content', ''))
        txt = tok.apply_chat_template(messages, **kw)
    return [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]


def run_muse_cli(args):
    import welq.models.registry as reg
    from welq.engine.muse_engine import MuseEngine, get_gemv_ext
    t_load = time.perf_counter()
    eng = MuseEngine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, verbose=False)
    tok, _ = reg.load_family_tokenizer(args.checkpoint, getattr(args, 'model_dir', None))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    load_s = time.perf_counter() - t_load
    msgs = [{'role': 'user', 'content': args.prompt}]
    ids = encode_chat(tok, msgs, True)
    if len(ids) > args.max_ctx:
        raise SystemExit(f'prompt is {len(ids)} tokens > --max-ctx {args.max_ctx}')
    t0 = time.perf_counter()
    logits_last, _ = eng.prefill_layer_major(ids, capture_taps=False)
    tok0 = int(logits_last.argmax().item())
    prefill_s = time.perf_counter() - t0
    out = []
    cur = int(tok0)
    gen_start = None
    # report prefill + decode consistently with qwen CLI
    gen = []
    cur = int(tok0)
    for i in range(args.max_tokens):
        if cur in eng.cfg.eos_token_ids:
            break
        gen.append(cur)
        if i + 1 < args.max_tokens:
            eng.step(cur, use_graph=eng.captured)
            cur = eng.get_argmax()
    decode_s = max(1e-9, time.perf_counter() - t0 - prefill_s) if gen else 1e-9
    response = tok.decode(gen, skip_special_tokens=True)
    print(f'checkpoint: {args.checkpoint}')
    print(f'family: muse_glimmer_dense  kv_dtype: {args.kv_dtype}  max_ctx: {args.max_ctx}  prompt_tokens: {len(ids)}')
    print(f'response: {response}')
    print(f'prefill: {len(ids) / prefill_s:.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    print(f'decode: {max(1, len(gen) - 1) / decode_s:.1f} tok/s ({len(gen)} tokens in {decode_s:.3f} s)')
    v = eng.vram_gib()
    print(f"vram: {v['alloc']:.3f} GiB allocated, {v['reserved']:.3f} GiB reserved, "
          f"{v['peak_alloc']:.3f} GiB peak alloc, {v['peak_reserved']:.3f} GiB peak reserved")
    if getattr(args, 'bench', False):
        n = 32
        cur = int(tok0)
        st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
        tw = time.perf_counter(); gpu = 0.0
        for _ in range(n):
            eng.step(cur, use_graph=eng.captured)
            st.record(); en.record(); torch.cuda.synchronize()
            gpu += st.elapsed_time(en) if False else 0.0
            cur = eng.get_argmax()
        torch.cuda.synchronize()
        bench_wall = time.perf_counter() - tw
        print(f'bench: decode wall {n / bench_wall:.2f} tok/s  load {load_s:.2f} s')
        print(f"bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / "
              f"{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved")
    return 0


def serve_muse_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='welq serve (muse_glimmer_dense)')
    # reuse server.py parser? parse minimal subset / accept common flags from server main by
    # letting server.main handle args and call this function with parsed namespace instead.
    raise RuntimeError('use welq.server.main')
