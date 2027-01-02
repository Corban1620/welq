"""exp168 Monte Carlo distribution parity: N=2000 T=1.0 top_p=0.95 TV<=0.012."""
from __future__ import annotations
import os, sys, json, math, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import common168 as C
import gates168_lib as G

SEARCH_TEXTS = [
    'Write a concise Python function that merges two sorted integer lists and include two example calls.',
    'Question: What is the capital of France? Answer: The capital of France is Paris. Question: What is 2+2? Answer:',
]


@torch.no_grad()
def find_state(eng, tok, T=1.0, TOPP=0.95, N=2000, target_noise=0.0075):
    best = None
    for si, text in enumerate(SEARCH_TEXTS):
        ids = G.render_ids(tok, text, False)
        eng.reset_state(); eng.prefill_chunked(ids)
        pos = len(ids)
        for step in range(64):
            p0_raw = eng.logits.detach().float().clone()
            p0 = G.filtered_probs_row(p0_raw, T, TOPP, 0)
            supp0 = int((p0 > 0).sum().item())
            x0 = int(torch.argmax(p0_raw).item())
            snap = G.snapshot_state(eng, kv_rows=8)
            # evaluate next-row distribution after x0
            eng.pre_step(x0); eng.graph.replay(); torch.cuda.synchronize()
            p1_raw = eng.logits.detach().float().clone()
            p1 = G.filtered_probs_row(p1_raw, T, TOPP, 0)
            supp1 = int((p1 > 0).sum().item())
            if supp1 >= 2:
                noise1 = 0.5 * math.sqrt(2.0 / (math.pi * N)) * float(
                    torch.sqrt(p1 * (1.0 - p1)).sum().item())
                cand = (noise1, si, list(ids), len(ids), x0, p1, supp1, snap)
                if best is None or (supp1 <= 64 and (best[6] > 64 or noise1 < best[0])):
                    best = cand
                if supp1 <= 64 and noise1 <= target_noise:
                    return cand
            G.restore_state(eng, snap)
            # advance greedily for next candidate state
            eng.pre_step(x0); eng.graph.replay(); torch.cuda.synchronize()
            ids = ids + [x0]; pos += 1
    return best


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--max-ctx', type=int, default=1024)
    args = ap.parse_args()
    out = C.RES / f'step4_mc168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    tok = G.load_tokenizer(args.tier)
    eng = G.make_engine(args.tier, max_ctx=args.max_ctx, kv_dtype='fp32', load_mtp=True)
    eng.capture_graph(); eng.reset_state()
    from welq.engine.sage_spec import SageSpecSession
    T = 1.0; TOPP = 0.95; N = int(args.n)
    t0 = time.time()
    cand = find_state(eng, tok, T, TOPP, N)
    assert cand is not None
    noise, si, ctx_ids, pos_ctx, x0, p1_ref, supp1, snap = cand
    p1_ref = p1_ref.double().cpu().numpy()
    print(f'[mc168 {args.tier}] state ctx={pos_ctx} x0={x0} support={supp1} noise={noise:.6f} '
          f'elapsed={time.time()-t0:.1f}s', flush=True)
    for mode in ('mtp', 'auto'):
        # fresh snapshot of chosen state (state before x0)
        G.restore_state(eng, snap)
        sess = SageSpecSession(eng, mode=mode, K=4, max_k=8, verbose=False, seed=12345)
        sess._prompt = list(ctx_ids)
        sess.lookup.reset(ctx_ids)
        sess._pending = int(x0)
        hist_toks = []
        fails = 0
        tv0 = time.time()
        for trial in range(N):
            G.restore_state(eng, snap)
            sess.last_hnorm.copy_(eng.hnorm)
            sess._pending = int(x0)
            if sess.lookup.mode != 'off':
                sess.lookup.reset(ctx_ids)
            sess.generator.manual_seed(168000 + trial * 7919)
            try:
                em, rec = sess.step_sampled(temperature=T, top_p=TOPP, top_k=0)
                if len(em) > 1:
                    tok_out = int(em[1])
                else:
                    tok_out = int(sess._pending)
                hist_toks.append(tok_out)
            except Exception as e:
                fails += 1
                if fails == 1:
                    raise
        counts = np.bincount(np.asarray(hist_toks, dtype=np.int64), minlength=p1_ref.shape[0]).astype(np.float64)
        h = counts / max(1, len(hist_toks))
        tv = 0.5 * float(np.abs(h - p1_ref).sum())
        top_idx = np.argsort(-p1_ref)[:5]
        top5 = float(np.abs(h[top_idx] - p1_ref[top_idx]).max())
        rec_out = dict(kind='mc168', tier=args.tier, mode=mode, N=N, temperature=T, top_p=TOPP,
                       ctx_tokens=int(pos_ctx), x0=int(x0), support=int(supp1),
                       expected_tv_noise=round(float(noise), 6), tv=round(tv, 6),
                       top5_err_max=round(top5, 6), trials=int(len(hist_toks)),
                       pass_tv=bool(tv <= 0.012), wall_s=round(time.time() - tv0, 1))
        C.append(out, rec_out)
        print(f'[mc168 {args.tier}] {mode} TV={tv:.6f} noise={noise:.6f} top5={top5:.6f} '
              f'pass={tv <= 0.012} wall={rec_out["wall_s"]}s', flush=True)
    all_ok = True
    rows = C.rows(out)
    all_ok = all(r['pass_tv'] for r in rows if r.get('kind') == 'mc168')
    C.append(out, dict(kind='mc168_summary', tier=args.tier, pass_all=bool(all_ok),
                       wall_s=round(time.time() - t0, 1)))
    print('[mc168] SUMMARY', args.tier, 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
