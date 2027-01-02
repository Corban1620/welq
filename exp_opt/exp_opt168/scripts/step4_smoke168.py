"""exp168 engine smoke: load, K0 vs auto/mtp/lookup lossless greedy, speed, VRAM."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import torch
import common168 as C
from welq.chat.sage_a15 import load_sage_tokenizer, render_sage_text
from welq.engine.sage_engine import SageEngine
from welq.engine.sage_spec import SageSpecSession


def render_ids(tok, prompt, enable_thinking=False):
    txt = render_sage_text(tok, [{'role': 'user', 'content': prompt}],
                           add_generation_prompt=True, enable_thinking=enable_thinking)
    return [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]


@torch.no_grad()
def gen(eng, ids, n, mode='off', K=4):
    sess = SageSpecSession(eng, mode=mode, K=K, max_k=8, verbose=False, seed=1234)
    t0 = time.perf_counter(); sess.prefill(ids); pre = time.perf_counter() - t0
    out = []; t1 = time.perf_counter();
    while len(out) < n:
        em, rec = sess.step()
        if not em: break
        for t in em:
            if int(t) in (248044, 248046): return out, pre, time.perf_counter() - t1, sess.stats, rec
            out.append(int(t))
            if len(out) >= n: break
    return out, pre, time.perf_counter() - t1, sess.stats, None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--kv-dtype', default='fp32')
    ap.add_argument('--max-ctx', type=int, default=2048)
    ap.add_argument('--ntok', type=int, default=32)
    ap.add_argument('--max-modes', default='off,mtp,auto')
    ap.add_argument('--K', type=int, default=4)
    args = ap.parse_args()
    ckpt = C.CKPT[args.tier]
    tok = load_sage_tokenizer(str(ckpt))
    ids = render_ids(tok, 'Explain why the sky is blue in one paragraph.', True)
    print('[smoke] prompt tokens', len(ids), flush=True)
    eng = SageEngine(str(ckpt), max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, verbose=True, load_mtp=True)
    print('[smoke] loaded', eng.load_s, 'mtp', eng.mtp is not None, eng.memory(), flush=True)
    eng.capture_graph(); eng.reset_state()
    seqs = {}
    for mode in args.max_modes.split(','):
        out, pre, dec, stats, _ = gen(eng, ids, args.ntok, mode, args.K)
        seqs[mode] = out
        print('[smoke]', mode, 'n', len(out), 'prefill_s', round(pre, 3),
              'decode_tok_s', round(len(out) / max(dec, 1e-9), 2), 'mem', eng.memory(),
              'stats', {k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()},
              'text', repr(tok.decode(out, skip_special_tokens=True)[:120]), flush=True)
    base = seqs.get('off')
    for mode, out in seqs.items():
        print('[smoke] parity off vs', mode, out == base, flush=True)
    rec = dict(kind='smoke168', tier=args.tier, kv_dtype=args.kv_dtype, ntok=args.ntok, K=args.K,
               seq_equal={m: (out == base) for m, out in seqs.items()},
               mem=eng.memory(), disk_free_gib=C.disk_free_gib())
    C.append(C.RES / f'step4_smoke168_{args.tier}.jsonl', rec)

if __name__ == '__main__':
    main()
