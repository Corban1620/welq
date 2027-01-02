"""exp168 32K/64K INT4 KV NIAH (both tiers)."""
from __future__ import annotations
import os, sys, json, time, argparse, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import torch
import common168 as C
import gates168_lib as G

NEEDLE = 'The secret passcode is 739184. Remember this exact passcode for later retrieval.'
QUESTION = 'Question: What is the secret passcode? Answer: The secret passcode is'
FILLER = ('The archive catalog records many ordinary paragraphs about rivers, libraries, seasons, '
          'machines, markets and distant places with no hidden instructions in this sentence. ')


def rss_gib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--ctx', type=int, default=32768)
    ap.add_argument('--depth', type=float, default=0.5)
    ap.add_argument('--gens', type=int, default=16)
    ap.add_argument('--all-depths', action='store_true')
    args = ap.parse_args()
    out = C.RES / f'step4_niah168_{args.tier}.jsonl'
    if not args.all_depths:
        pass
    else:
        out.unlink(missing_ok=True)
    tok = G.load_tokenizer(args.tier)
    filler = [int(x) for x in tok(FILLER, add_special_tokens=False)['input_ids']]
    needle_ids = [int(x) for x in tok(' ' + NEEDLE, add_special_tokens=False)['input_ids']]
    q_ids = [int(x) for x in tok('\n' + QUESTION, add_special_tokens=False)['input_ids']]
    # keep context plus generation headroom bounded
    max_ctx = int(args.ctx) + int(args.gens) + 32
    t_load = time.time()
    eng = G.make_engine(args.tier, max_ctx=max_ctx, kv_dtype='int4', load_mtp=False)
    eng.capture_graph(); eng.reset_state()
    load_s = round(time.time() - t_load, 2)
    print(f'[niah168 {args.tier}] loaded {load_s}s ctx={args.ctx} mem={eng.memory()}', flush=True)
    depths = [0.1, 0.5, 0.9] if args.all_depths else [args.depth]
    all_ok = True
    for depth in depths:
        target = int(args.ctx) - int(args.gens)
        n_body = target - len(needle_ids) - len(q_ids)
        assert n_body > 1000
        body = []
        while len(body) < n_body:
            body.extend(filler)
        body = body[:n_body]
        pos = int(len(body) * depth)
        ids = (body[:pos] + needle_ids + body[pos:] + q_ids)[-target:]
        assert len(ids) == target
        eng.reset_state(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        eng.prefill_chunked(ids)
        torch.cuda.synchronize()
        pre_s = time.perf_counter() - t0
        cur = int(eng.get_argmax())
        gen = []
        tdec = time.perf_counter()
        for i in range(args.gens):
            gen.append(cur)
            if i + 1 < args.gens:
                eng.run_token(cur, use_graph=True, sync=True)
                cur = int(eng.get_argmax())
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - tdec
        text = tok.decode(gen, skip_special_tokens=True)
        found = '739184' in text.replace(' ', '')
        mem = eng.memory()
        rec = dict(kind='niah168', tier=args.tier, ctx=args.ctx, depth=depth,
                   prompt_tokens=target, kv_dtype='int4', load_mtp=False,
                   needle_in_output=bool(found), generated_ids=gen, generated_text=text,
                   prefill_s=round(pre_s, 2), prefill_tok_s=round(target / max(pre_s, 1e-9), 1),
                   decode_tok_s=round(args.gens / max(dec_s, 1e-9), 2),
                   peak_reserved_gib=round(mem['peak_res_gib'], 4),
                   peak_alloc_gib=round(mem['peak_alloc_gib'], 4), rss_gib=rss_gib(),
                   pass_=bool(found and mem['peak_res_gib'] <= 14.800 and rss_gib() <= 32.0))
        C.append(out, rec)
        all_ok = all_ok and rec['pass_']
        print(f'[niah168] {args.tier} ctx={args.ctx} depth={depth} found={found} '
              f'prefill={rec["prefill_tok_s"]} tok/s peak={rec["peak_reserved_gib"]} '
              f'text={text[:80]!r}', flush=True)
        eng.reset_state(); torch.cuda.empty_cache()
    C.append(out, dict(kind='niah168_summary', tier=args.tier, ctx=args.ctx,
                       all_pass=bool(all_ok), wall_s=round(time.time() - t_load, 1)))
    print('[niah168] SUMMARY', args.tier, args.ctx, 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
