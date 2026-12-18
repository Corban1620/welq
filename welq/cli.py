"""Clean command-line entrypoint for the native Qwen4 WELQ engine.

Usage:
  python -m welq.cli --checkpoint <ckpt_dir> --prompt "..." --max-tokens 16 \
      --max-ctx 8192 --kv-dtype fp8 --bench
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import argparse, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
EOS = 248044


def _ensure_tokenizer_deps():
    """The official Qwen4 tokenizer needs tiktoken (and optionally xgrammar).  If the
    active environment lacks them, add an existing repo-local pydeps directory when
    present (override with WELQ_TOKENIZER_DEPS).  The engine itself has no such deps."""
    try:
        import tiktoken  # noqa: F401
        return
    except Exception:
        pass
    cands = []
    env = os.environ.get('WELQ_TOKENIZER_DEPS')
    if env:
        cands.append(Path(env))
    for pat in ('*/work/pydeps', 'exp_opt/*/work/pydeps'):
        for p in sorted(ROOT.glob(pat), reverse=True):
            cands.append(p)
    for p in cands:
        if (p / 'tiktoken').is_dir():
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            return


def _load_tok(model_dir):
    _ensure_tokenizer_deps()
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    return load_qwen4_tokenizer(model_dir)


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m welq.cli',
                                 description='Native WELQ Qwen4-35B-A3B query/decode CLI')
    ap.add_argument('--checkpoint', required=True, help='Packed WELQ checkpoint directory')
    ap.add_argument('--prompt', default='Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:',
                    help='Text prompt (raw tokenized with the official Qwen4 tokenizer)')
    ap.add_argument('--max-tokens', type=int, default=32, help='Number of greedy decode tokens')
    ap.add_argument('--max-ctx', type=int, default=8192, help='KV/context capacity (128..32768)')
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8'], default='bf16', help='KV cache storage dtype')
    ap.add_argument('--bench', action='store_true', help='Run an extra warmed graph decode benchmark and print details')
    ap.add_argument('--model-dir', default=None, help='Optional Qwen4 HF model dir (config/tokenizer)')
    ap.add_argument('--chunk-size', type=int, default=256, help='Prefill chunk size (default 256)')
    ap.add_argument('--mtp', action='store_true', help='Enable native MTP speculative decoding')
    ap.add_argument('--mtp-path', default=str(ROOT / 'exp_opt' / 'exp_opt129' / 'work' / 'mtp_welq.pt'),
                    help='Packed MTP draft checkpoint (mtp_welq.pt)')
    ap.add_argument('--draft-k', type=int, default=2, choices=[1, 2, 3],
                    help='Number of MTP draft tokens per verify step (default 2)')
    args = ap.parse_args(argv)
    if not (1 <= args.max_tokens <= 4096):
        ap.error('--max-tokens must be in [1, 4096]')
    if not (128 <= args.max_ctx <= 32768):
        ap.error('--max-ctx must be in [128, 32768]')

    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    model_dir = resolve_model_dir(Path(args.checkpoint), args.model_dir)
    tok = _load_tok(model_dir)
    ids = [int(x) for x in tok.encode(args.prompt, add_special_tokens=False)]
    if not ids:
        ap.error('prompt encoded to zero tokens')
    if len(ids) > args.max_ctx:
        ap.error(f'prompt is {len(ids)} tokens > --max-ctx {args.max_ctx}')

    t_load = time.perf_counter()
    eng = Qwen4Engine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype,
                      verbose=False, model_dir=model_dir)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    spec = None
    if args.mtp:
        from welq.engine.qwen4_mtp import Qwen4MTP
        from welq.engine.qwen4_spec import Qwen4SpecSession
        mtp = Qwen4MTP(eng, args.mtp_path, max_ctx=args.max_ctx, kv_mode=1, verbose=False)
        spec = Qwen4SpecSession(eng, mtp, K=args.draft_k, verbose=False)
    load_s = time.perf_counter() - t_load
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize(); t0 = time.perf_counter()
    if spec is not None:
        spec.prefill(ids, chunk_size=args.chunk_size, sync=True)
    else:
        eng.prefill_chunked(ids, chunk_size=args.chunk_size)
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    gen = []; decode_s = 0.0
    if spec is not None:
        t_dec = time.perf_counter()
        while len(gen) < args.max_tokens:
            emitted, _rec = spec.step()
            for t in emitted:
                if len(gen) >= args.max_tokens: break
                gen.append(int(t))
                if int(t) == EOS: break
            if gen and gen[-1] == EOS: break
        decode_s = time.perf_counter() - t_dec
    else:
        first = int(eng.get_argmax())
        cur = first
        for _ in range(args.max_tokens):
            gen.append(cur)
            t0 = time.perf_counter()
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            decode_s += time.perf_counter() - t0
            cur = int(eng.get_argmax())
    response = tok.decode(gen, skip_special_tokens=True)

    prefill_tok_s = len(ids) / prefill_s if prefill_s > 0 else 0.0
    decode_tok_s = args.max_tokens / decode_s if decode_s > 0 else 0.0
    alloc_gib = torch.cuda.memory_allocated() / 2**30
    res_gib = torch.cuda.memory_reserved() / 2**30
    peak_alloc_gib = torch.cuda.max_memory_allocated() / 2**30
    peak_res_gib = torch.cuda.max_memory_reserved() / 2**30

    print(f'checkpoint: {args.checkpoint}')
    print(f'kv_dtype: {args.kv_dtype}  max_ctx: {args.max_ctx}  prompt_tokens: {len(ids)}')
    print(f'response: {response}')
    print(f'prefill: {prefill_tok_s:.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    print(f'decode: {decode_tok_s:.1f} tok/s ({args.max_tokens} tokens in {decode_s:.3f} s)')
    print(f'vram: {alloc_gib:.3f} GiB allocated, {res_gib:.3f} GiB reserved, '
          f'{peak_alloc_gib:.3f} GiB peak alloc, {peak_res_gib:.3f} GiB peak reserved')
    if args.bench:
        if spec is not None:
            # warmed speculative benchmark over a few rounds
            n_tok = 32; spec.prefill(ids, chunk_size=args.chunk_size, sync=True)
            tw = time.perf_counter(); emitted_total = 0; acc = 0; rounds = 0
            while emitted_total < n_tok:
                em, rec = spec.step()
                emitted_total += len(em); acc += rec['accepted_drafts']; rounds += 1
            bench_wall = time.perf_counter() - tw
            print(f'bench: spec MTP K={args.draft_k} wall {emitted_total / bench_wall:.2f} tok/s '
                  f'({emitted_total} tok in {bench_wall:.3f}s, {rounds} rounds, '
                  f'accept {acc}/{rounds * args.draft_k} = {100.0 * acc / max(1, rounds * args.draft_k):.1f}%)  '
                  f'load {load_s:.2f} s')
            print(f'bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / '
                  f'{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved')
        else:
            # extra warmed decode benchmark (graph replay only timing) from current state
            n = 32
            st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
            tw = time.perf_counter(); gpu = 0.0; pre = 0.0
            for _ in range(n):
                c = int(eng.get_argmax())
                a = time.perf_counter(); eng.pre_step(c); b = time.perf_counter(); pre += (b - a) * 1e6
                st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
                gpu += st.elapsed_time(en)
            bench_wall = time.perf_counter() - tw
            print(f'bench: decode wall {n / bench_wall:.2f} tok/s  gpu {1000.0 * n / gpu:.2f} tok/s '
                  f'({gpu / n:.3f} ms/tok)  pre_step {pre / n:.2f} us  load {load_s:.2f} s')
            print(f'bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / '
                  f'{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved  pos {int(eng.pos.item())}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
