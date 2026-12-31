"""CLI + OpenAI-compatible server helpers for the Muse-Glimmer WELQ family."""
from __future__ import annotations
import json, time, threading, traceback, os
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
    from welq.engine.muse_spec import (normalize_spec_mode, resolve_spec_mode,
                                       project_post_dflash_headroom_gib)
    raw_spec = getattr(args, 'spec_mode', None)
    if raw_spec is None:
        raw_spec = 'dflash' if getattr(args, 'dflash2', False) else 'off'
    req = normalize_spec_mode(raw_spec)
    want_dflash = req in ('auto', 'dflash')
    t_load = time.perf_counter()
    eng = MuseEngine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, verbose=False,
                     embed_host=bool(req != 'off'),
                     capture_taps=bool(want_dflash),
                     build_dir=os.environ.get('WELQ_MUSE_BUILD_DIR'),
                     gemv_build_root=os.environ.get('WELQ_GEMV_BUILD_DIR'),
                     mr_build_dir=os.environ.get('WELQ_MUSE_MR_BUILD_DIR'),
                     viterbi_build_dir=os.environ.get('WELQ_VITERBI_BUILD_DIR'))
    tok, _ = reg.load_family_tokenizer(args.checkpoint, getattr(args, 'model_dir', None))
    apath = getattr(args, 'dflash2_path', None) or os.environ.get('WELQ_MUSE_ASSISTANT_PATH')
    raw_headroom = round(project_post_dflash_headroom_gib(eng), 4)
    try:
        resolved = resolve_spec_mode(eng, req,
                                     dflash_factory=(apath if (apath and want_dflash) else None),
                                     projected=raw_headroom)
    except Exception:
        resolved = 'lookup' if req == 'auto' else 'off'
    load_s = time.perf_counter() - t_load
    msgs = [{'role': 'user', 'content': args.prompt}]
    ids = encode_chat(tok, msgs, True)
    if len(ids) > args.max_ctx:
        raise SystemExit(f'prompt is {len(ids)} tokens > --max-ctx {args.max_ctx}')
    session = None; dflash = None; session_error = None
    if resolved == 'dflash':
        try:
            from .muse_dflash2 import MuseDFlash2, MuseDFlashSession
            if not apath:
                raise FileNotFoundError('pass --dflash2-path or set WELQ_MUSE_ASSISTANT_PATH')
            dflash = MuseDFlash2(eng, assistant_path=apath, verbose=False)
            md = int(os.environ.get('WELQ_MUSE_MAX_DRAFT', '15') or 15)
            session = MuseDFlashSession(eng, dflash, spec_mode='dflash',
                                        dspark_thresh=getattr(args, 'dspark_thresh', None),
                                        max_draft=min(15, max(1, md)), lookup=True)
        except Exception as e:
            session_error = f'{type(e).__name__}: {e}'
            resolved = 'lookup' if req == 'auto' else 'off'
    if session is None and resolved == 'lookup':
        from .muse_dflash2 import MuseDFlashSession
        session = MuseDFlashSession(eng, None, spec_mode='lookup', max_draft=7, lookup=True)
    if session is None:
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
    t0 = time.perf_counter()
    gen = []
    if session is not None:
        use_sample = bool(getattr(args, 'temperature', 0.0) or 0.0) and float(args.temperature) > 0.0
        gen_obj = torch.Generator(device=eng.dev).manual_seed(1234) if use_sample else None
        session.prefill_cached(ids, sample=use_sample, temperature=float(getattr(args, 'temperature', 0.0) or 0.0),
                               top_p=float(getattr(args, 'top_p', 0.95) or 0.95),
                               top_k=int(getattr(args, 'top_k', 64) or 64), generator=gen_obj)
        prefill_s = time.perf_counter() - t0
        emitted = []
        while len(gen) < int(args.max_tokens):
            em, _rec = session.step(temperature=float(getattr(args, 'temperature', 0.0) or 0.0),
                                    top_p=float(getattr(args, 'top_p', 0.95) or 0.95),
                                    top_k=int(getattr(args, 'top_k', 64) or 64), generator=gen_obj)
            for x in em:
                if int(x) in eng.cfg.eos_token_ids or len(gen) >= int(args.max_tokens):
                    break
                gen.append(int(x))
    else:
        logits_last, _ = eng.prefill_layer_major(ids, capture_taps=False)
        tok0 = int(logits_last.argmax().item())
        prefill_s = time.perf_counter() - t0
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
    print(f'spec: requested={req} resolved={resolved} raw_headroom={raw_headroom:.4f} GiB '
          f'dflash_loaded={bool(dflash is not None)} lookup_enabled={bool(session is not None and session.lookup is not None)}'
          + (f' error={session_error}' if session_error else ''))
    print(f'response: {response}')
    print(f'prefill: {len(ids) / prefill_s:.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    print(f'decode: {max(1, len(gen) - 1) / decode_s:.1f} tok/s ({len(gen)} tokens in {decode_s:.3f} s)')
    v = eng.vram_gib()
    print(f"vram: {v['alloc']:.3f} GiB allocated, {v['reserved']:.3f} GiB reserved, "
          f"{v['peak_alloc']:.3f} GiB peak alloc, {v['peak_reserved']:.3f} GiB peak reserved")
    if getattr(args, 'bench', False):
        n = 32
        tw = time.perf_counter()
        if session is not None:
            session.reset_state()
            session.prefill_cached(ids, sample=False)
            emitted_n = 0
            while emitted_n < n:
                em, _rec = session.step(temperature=0.0)
                emitted_n += len(em)
        else:
            eng.reset_state(); eng.prefill(ids, use_graph=eng.captured)
            cur = int(tok0) if 'tok0' in locals() else 0
            for _ in range(n):
                eng.step(cur, use_graph=eng.captured)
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
