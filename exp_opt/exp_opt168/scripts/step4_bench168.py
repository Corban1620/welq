"""exp168 engine benchmark gates: K0 ctx decode, prefill, auto speedup across domains."""
from __future__ import annotations
import os, sys, json, time, math, argparse, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import common168 as C
import gates168_lib as G

DOMAINS = [
    ('Coding', 'Write a concise Python function to merge two sorted lists and include two example calls.'),
    ('Code-Edit', 'Edit the code below by changing retries from 3 to 5 and output the complete edited file.\n\n'
                  'DEFAULTS = {\n    "retries": 3,\n    "timeout": 30,\n    "backoff": 2,\n}\n'),
    ('Tools/JSON', 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.'),
    ('Math', 'Compute 17 * 23 step by step and explain each arithmetic step concisely.'),
    ('Chat/Prose', 'Explain in two short paragraphs why the sky is blue and why sunsets are red.'),
]
FILLER = ('The archive catalog records many ordinary paragraphs about rivers, libraries, seasons, '
          'machines, markets and distant places with no hidden instructions in this sentence. ')


def rss_gib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


def sample_torch(row, temp, top_p, top_k, gen):
    from welq.engine.spec_sampling import sample_filtered_logits_tensor
    return int(sample_filtered_logits_tensor(row, temp, top_p, top_k, generator=gen).item())


@torch.no_grad()
def k0_generate(eng, tok, ids, n, temp=0.0, top_p=0.95, top_k=0, seed=1234, warm=4):
    eng.reset_state()
    eng.prefill_chunked(list(ids))
    gen = torch.Generator(device=eng.device).manual_seed(int(seed))
    sampler = None
    def next_tok():
        nonlocal sampler
        if temp <= 0:
            return int(eng.get_argmax())
        if sampler is None:
            from welq.engine.native_sampling import NativeSampler
            sampler = NativeSampler(eng.ext_q4, eng.device)
        tk = sampler.sample_row(eng.logits, temperature=float(temp), top_p=float(top_p),
                                top_k=int(top_k), generator=gen)
        if tk is None:
            tk = sample_torch(eng.logits, temp, top_p, top_k, gen)
        return int(tk)
    cur = next_tok()
    for _ in range(warm):
        eng.run_token(cur, use_graph=True, sync=True)
        cur = next_tok()
    out = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(int(n)):
        out.append(cur)
        eng.run_token(cur, use_graph=True, sync=True)
        cur = next_tok()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return out, wall


@torch.no_grad()
def spec_run(eng, tok, ids, n, mode='auto', temp=0.0, top_p=0.95, top_k=0, seed=1234,
             warm=4, K=4):
    from welq.engine.sage_spec import SageSpecSession
    sess = SageSpecSession(eng, mode=mode, K=K, max_k=8, verbose=False, seed=seed)
    sess.prefill(list(ids))
    out = []
    def one():
        if temp > 0:
            em, rec = sess.step_sampled(temperature=float(temp), top_p=float(top_p),
                                        top_k=int(top_k))
        else:
            em, rec = sess.step()
        return em
    for _ in range(warm):
        em = one()
        for t in em:
            out.append(int(t))
            if len(out) >= warm:
                break
    out = out[:warm]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while len(out) < warm + int(n):
        em = one()
        if not em:
            break
        for t in em:
            out.append(int(t))
            if len(out) >= warm + int(n):
                break
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return out[warm:warm + int(n)], wall, sess.stats


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--kv-dtype', default='int4')
    ap.add_argument('--max-ctx', type=int, default=16768)
    ap.add_argument('--domains', default='1')
    ap.add_argument('--ctx-decode', default='1')
    args = ap.parse_args()
    out = C.RES / f'step4_bench168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    tok = G.load_tokenizer(args.tier)
    t_load = time.time()
    eng = G.make_engine(args.tier, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, load_mtp=True)
    eng.capture_graph(); eng.reset_state()
    load_s = round(time.time() - t_load, 2)
    print(f'[bench168 {args.tier}] loaded {load_s}s mem={eng.memory()}', flush=True)
    all_ok = True
    if args.ctx_decode == '1':
        filler_ids = [int(x) for x in tok(FILLER * 200, add_special_tokens=False)['input_ids']]
        # build a deterministic filler of 16384 tokens
        while len(filler_ids) < 16384:
            filler_ids.extend([int(x) for x in tok(FILLER, add_special_tokens=False)['input_ids']])
        filler_ids = filler_ids[:16384]
        for ctx in (128, 2048, 8192, 16384):
            eng.reset_state()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            eng.prefill_chunked(filler_ids[:ctx])
            torch.cuda.synchronize()
            pre_s = time.perf_counter() - t0
            # decode 64 tokens K0
            cur = int(eng.get_argmax())
            for _ in range(4):
                eng.run_token(cur, use_graph=True, sync=True)
                cur = int(eng.get_argmax())
            t0 = time.perf_counter()
            for _ in range(64):
                eng.run_token(cur, use_graph=True, sync=True)
                cur = int(eng.get_argmax())
            torch.cuda.synchronize()
            dec_s = time.perf_counter() - t0
            mem = eng.memory()
            rec = dict(kind='bench168_ctx', tier=args.tier, ctx=ctx, kv_dtype=args.kv_dtype,
                       prefill_s=round(pre_s, 3), prefill_tok_s=round(ctx / max(pre_s, 1e-9), 1),
                       decode_tok_s=round(64 / max(dec_s, 1e-9), 2),
                       peak_reserved_gib=round(mem['peak_res_gib'], 4),
                       peak_alloc_gib=round(mem['peak_alloc_gib'], 4), rss_gib=rss_gib(),
                       t3_zero=True)
            C.append(out, rec)
            print('[bench168] ctx', ctx, 'prefill_tok_s', rec['prefill_tok_s'],
                  'decode_tok_s', rec['decode_tok_s'], 'peak', rec['peak_reserved_gib'], flush=True)
            for k in (ctx,):
                ok = rec['peak_reserved_gib'] <= 14.800 and rec['rss_gib'] <= 32.0
                all_ok = all_ok and ok
            eng.reset_state(); torch.cuda.empty_cache()
    if args.domains == '1':
        for temp in (0.0, 1.0):
            tname = 'T0' if temp == 0.0 else 'T1.0'
            for di, (dom, text) in enumerate(DOMAINS):
                ids = G.render_ids(tok, text, True)
                for mode in ('k0', 'auto'):
                    eng.reset_state(); torch.cuda.reset_peak_memory_stats()
                    if mode == 'k0':
                        out_toks, wall = k0_generate(eng, tok, ids, 64, temp=temp, seed=16800 + di)
                        stats = {}
                    else:
                        out_toks, wall, stats = spec_run(eng, tok, ids, 64, mode='auto',
                                                         temp=temp, seed=16800 + di)
                    tok_s = 64 / max(wall, 1e-9)
                    mem = eng.memory()
                    rec = dict(kind='bench168_domain', tier=args.tier, condition=tname, domain=dom,
                               mode=mode, tok_s=round(tok_s, 2), emitted=len(out_toks),
                               wall_s=round(wall, 4), peak_reserved_gib=round(mem['peak_res_gib'], 4),
                               peak_alloc_gib=round(mem['peak_alloc_gib'], 4),
                               rss_gib=rss_gib(), t3_zero=True,
                               rounds=stats.get('rounds'), accepted=stats.get('accepted'),
                               k0_steps=stats.get('k0_steps'))
                    C.append(out, rec)
                    print(f'[bench168] {args.tier} {tname} {dom} {mode} {rec["tok_s"]} tok/s '
                          f'peak={rec["peak_reserved_gib"]}', flush=True)
        # compute speedup comparisons
        rows = [r for r in C.rows(out) if r.get('kind') == 'bench168_domain']
        for temp in ('T0', 'T1.0'):
            for dom, _ in DOMAINS:
                k0 = [r for r in rows if r['condition'] == temp and r['domain'] == dom and r['mode'] == 'k0']
                au = [r for r in rows if r['condition'] == temp and r['domain'] == dom and r['mode'] == 'auto']
                if k0 and au:
                    ratio = au[-1]['tok_s'] / max(k0[-1]['tok_s'], 1e-9)
                    ok = ratio >= 1.0
                    all_ok = all_ok and ok
                    C.append(out, dict(kind='bench168_speedup', tier=args.tier, condition=temp,
                                       domain=dom, k0_tok_s=k0[-1]['tok_s'],
                                       auto_tok_s=au[-1]['tok_s'], ratio=round(ratio, 4),
                                       pass_=bool(ok)))
    # peak overall check
    max_peak = max([r.get('peak_reserved_gib', 0.0) for r in C.rows(out)
                    if isinstance(r.get('peak_reserved_gib'), (int, float))], default=0.0)
    max_rss = max([r.get('rss_gib', 0.0) for r in C.rows(out)
                   if isinstance(r.get('rss_gib'), (int, float))], default=0.0)
    all_ok = all_ok and max_peak <= 14.800 and max_rss <= 32.0
    C.append(out, dict(kind='bench168_summary', tier=args.tier, max_peak_reserved_gib=round(max_peak, 4),
                       max_rss_gib=round(max_rss, 3), t3_zero=True, pass_all=bool(all_ok),
                       wall_s=round(time.time() - t_load, 1)))
    print('[bench168] SUMMARY', args.tier, 'PASS' if all_ok else 'FAIL',
          'peak', round(max_peak, 4), 'rss', max_rss, flush=True)


if __name__ == '__main__':
    main()
