"""Zero-config CLI for Sage-A1.5 (qwen3_5_moe) WELQ checkpoints (exp168)."""
from __future__ import annotations
import os, sys, json, time, argparse
from pathlib import Path
import torch

from welq.chat.sage_a15 import (load_sage_tokenizer, render_sage_text,
                                encode_sage_conversation, encode_sage_text,
                                SageA15OutputParser)


def _version():
    try:
        from welq import __version__
        return __version__
    except Exception:
        return '1.0.0'


def _find_ckpt(argv):
    for i, a in enumerate(argv or []):
        if a == '--checkpoint' and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith('--checkpoint='):
            return a.split('=', 1)[1]
    return None


def _make_engine(a, verbose=False):
    from welq.engine.sage_engine import SageEngine
    vp = getattr(a, 'vision_path', None)
    if vp is None and getattr(a, 'vision', False):
        vp = str(Path(a.checkpoint) / 'vision.safetensors')
    return SageEngine(a.checkpoint, max_ctx=int(getattr(a, 'max_ctx', 8192)),
                      kv_dtype=str(getattr(a, 'kv_dtype', 'fp32')),
                      verbose=bool(verbose), vision_path=vp, load_mtp=True)


def _resolve_spec(a, eng):
    from welq.spec.policy import resolve_sage_spec_mode
    raw = getattr(a, 'spec_mode', None)
    if raw is None:
        if getattr(a, 'mtp', False):
            raw = 'mtp'
        elif getattr(a, 'lookup', False):
            raw = 'lookup'
        else:
            raw = 'auto'
    resolved, lookup_en = resolve_sage_spec_mode(eng, raw)
    return raw, resolved, lookup_en


def _banner(eng, requested, resolved, lookup_en):
    print(f'startup: family=sage_a15 version={_version()} checkpoint={eng.ckpt_dir} '
          f'spec_mode={requested}->{resolved} lookup_enabled={bool(lookup_en)} '
          f'dflash_loaded=False raw_post_dflash_headroom_gib=0.0000', flush=True)


def _prompt_ids(tok, prompt, enable_thinking=True):
    text = render_sage_text(tok, [{'role': 'user', 'content': prompt}],
                            add_generation_prompt=True,
                            enable_thinking=bool(enable_thinking))
    return [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]


@torch.no_grad()
def generate(eng, tok, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0,
             spec_mode='auto', max_ctx=None, seed=1234, grammar_spec=None,
             grammar_flag=False, stop_ids=None, collect_stats=False):
    from welq.engine.sage_spec import SageSpecSession
    eos = int(getattr(tok, 'eos_token_id', 248044) or 248044)
    stop = set(stop_ids or ()) | {eos}
    if max_ctx is not None and len(ids) > int(max_ctx):
        raise ValueError(f'prompt {len(ids)} tokens > max_ctx {max_ctx}')
    sess = SageSpecSession(eng, mode=spec_mode, K=4, max_k=8, verbose=False, seed=seed)
    if grammar_spec is not None:
        sess.set_grammar(grammar_spec, tokenizer=tok,
                         initial_mode='think')
    t0 = time.perf_counter()
    sess.prefill(ids)
    prefill_s = time.perf_counter() - t0
    out = []
    sampled = float(temperature or 0.0) > 0.0
    while len(out) < int(max_tokens):
        if sampled:
            em, rec = sess.step_sampled(temperature=float(temperature), top_p=float(top_p),
                                        top_k=int(top_k))
        else:
            em, rec = sess.step()
        if not em:
            break
        for t in em:
            if int(t) in stop:
                return out, prefill_s, sess, rec
            out.append(int(t))
            if len(out) >= int(max_tokens):
                break
    return out, prefill_s, sess, None


def _run_impl(args, is_bench=False):
    tok = load_sage_tokenizer(args.checkpoint)
    eng = _make_engine(args, verbose=bool(getattr(args, 'verbose', False)))
    requested, resolved, lookup_en = _resolve_spec(args, eng)
    _banner(eng, requested, resolved, lookup_en)
    if args.image:
        raise SystemExit('use welq serve --vision for multimodal or pass --image with vision support; '
                         'CLI image path requires --vision')
    ids = _prompt_ids(tok, args.prompt, enable_thinking=bool(getattr(args, 'enable_thinking', True)))
    max_tokens = int(args.max_tokens)
    t0 = time.perf_counter()
    gen, prefill_s, sess, _ = generate(
        eng, tok, ids, max_tokens,
        temperature=float(args.temperature), top_p=float(args.top_p), top_k=int(args.top_k),
        spec_mode=mode_for_spec(requested), max_ctx=args.max_ctx,
        seed=int(getattr(args, 'seed', 1234)), stop_ids=set())
    decode_s = time.perf_counter() - t0
    text = tok.decode(gen, skip_special_tokens=False)
    parser = SageA15OutputParser(start_in_think=(' thinking' in text or not text.startswith(' thinking')))
    # print raw assistant text without special markers handling: strip think close/open for display
    print(text, flush=True)
    mem = eng.memory()
    print(f'prefill: {len(ids) / max(prefill_s, 1e-9):.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    denom = max(decode_s - prefill_s, 1e-9)
    print(f'decode: {len(gen) / denom:.1f} tok/s ({len(gen)} tokens in {denom:.3f} s)')
    print(f'vram: {mem["alloc_gib"]:.3f} GiB allocated, {mem["reserved_gib"]:.3f} GiB reserved, '
          f'{mem["peak_alloc_gib"]:.3f} GiB peak alloc, {mem["peak_res_gib"]:.3f} GiB peak reserved')
    print('spec: ' + json.dumps(sess.stats, sort_keys=True))
    if is_bench or getattr(args, 'bench', False):
        for _rep in range(2):
            t1 = time.perf_counter()
            gen2, pre2, sess2, _ = generate(
                eng, tok, ids, max_tokens,
                temperature=float(args.temperature), top_p=float(args.top_p), top_k=int(args.top_k),
                spec_mode=mode_for_spec(requested), max_ctx=args.max_ctx,
                seed=int(getattr(args, 'seed', 1234)) + _rep + 1, stop_ids=set())
            w = time.perf_counter() - t1
            print(f'bench: decode wall {len(gen2) / max(w - pre2, 1e-9):.2f} tok/s '
                  f'({len(gen2)} tok, prefill {pre2:.3f}s)')
    return 0


def run_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq run (sage_a15)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--kv-dtype', choices=['fp32', 'int4'], default='int4')
    ap.add_argument('--vision', action='store_true')
    ap.add_argument('--vision-path', default=None)
    ap.add_argument('--image', action='append', default=None)
    ap.add_argument('--spec-mode', choices=['auto', 'mtp', 'lookup', 'off'], default='auto')
    ap.add_argument('--mtp', action='store_true')
    ap.add_argument('--lookup', action='store_true')
    ap.add_argument('--grammar', action='store_true')
    ap.add_argument('--prefill-chunk', type=int, default=8)
    ap.add_argument('--raw-prompt', action='store_true')
    args = ap.parse_args(argv)
    if getattr(args, 'raw_prompt', False):
        tok = load_sage_tokenizer(args.checkpoint)
        eng = _make_engine(args)
        ids = encode_sage_text(tok, args.prompt)
        # handled by direct generate via run path below
        requested, resolved, lookup_en = _resolve_spec(args, eng)
        _banner(eng, requested, resolved, lookup_en)
        gen, pre, sess, _ = generate(eng, tok, ids, args.max_tokens, args.temperature,
                                     args.top_p, args.top_k,
                                     spec_mode=mode_for_spec(requested), max_ctx=args.max_ctx,
                                     seed=args.seed)
        print(tok.decode(gen, skip_special_tokens=False), flush=True)
        return 0
    return _run_impl(args, is_bench=False)


def chat_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq chat (sage_a15)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--prompt', default=None)
    ap.add_argument('--max-tokens', type=int, default=256)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--kv-dtype', choices=['fp32', 'int4'], default='int4')
    ap.add_argument('--spec-mode', choices=['auto', 'mtp', 'lookup', 'off'], default='auto')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--raw-prompt', action='store_true')
    args = ap.parse_args(argv)
    tok = load_sage_tokenizer(args.checkpoint)
    eng = _make_engine(args)
    requested, resolved, lookup_en = _resolve_spec(args, eng)
    _banner(eng, requested, resolved, lookup_en)
    history = []

    def one(prompt):
        if args.raw_prompt:
            ids = encode_sage_text(tok, prompt)
        else:
            msgs = list(history) + [{'role': 'user', 'content': prompt}]
            text = render_sage_text(tok, msgs, add_generation_prompt=True,
                                    enable_thinking=bool(args.enable_thinking))
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen, pre, sess, _ = generate(eng, tok, ids, args.max_tokens, args.temperature,
                                     args.top_p, args.top_k,
                                     spec_mode=mode_for_spec(requested), max_ctx=args.max_ctx,
                                     seed=args.seed)
        out = tok.decode(gen, skip_special_tokens=False)
        print(out, flush=True)
        if not args.raw_prompt:
            history.append({'role': 'user', 'content': prompt})
            history.append({'role': 'assistant', 'content': out})

    if args.prompt:
        one(args.prompt); return 0
    if not sys.stdin.isatty():
        for line in sys.stdin.read().splitlines():
            if line.strip(): one(line)
        return 0
    print('welq chat (blank line or Ctrl-D to exit)', flush=True)
    while True:
        try:
            line = input('> ')
        except (EOFError, KeyboardInterrupt):
            break
        if not line.strip(): break
        one(line)
    return 0


def mode_for_spec(requested):
    return requested if requested in ('auto', 'mtp', 'lookup', 'off') else 'auto'


def serve_main(argv=None):
    from welq.engine.sage_server import sage_serve_main
    return sage_serve_main(argv)


def _sess_mode(eng, requested):
    from welq.spec.policy import resolve_sage_spec_mode
    resolved, lookup_en = resolve_sage_spec_mode(eng, requested)
    return resolved, lookup_en
