"""exp139 Step 1b: min-max domain-fairness rate allocation under exact Honkware byte ceiling.

Uses per-matrix, per-bucket sensitivities tr(W H_b W^T) from step1_sens139 on the equal
4-bucket cal_bal_nemotron subset.  Spine/shared matrices are fixed at 4.0 bpw; routed
expert up/down matrices choose from {2.5, 2.75, 3.0, 3.5, 4.0} via a dual min-max
(domain-fairness) objective with exact Col128 stored bytes (payload + fp16 scales + Delta).
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import numpy as np
import common139 as C

EXPERT_RATES = (2.5, 2.75, 3.0, 3.5, 4.0)
SPINE_RATE = 4.0
NOISE = {2.5: 0.035, 2.75: 0.025, 3.0: 0.017, 3.5: 0.0105, 4.0: 0.0065}
# Honkware 3.0bpw exact tensor ceilings
TEXT_LAYERS_CEIL = 12_029_244_240
FIXED_LAYERS_EXACT = 17_728_640
DT_ROWS_EXACT = 23 * 64 * 2688 * 2
MATRIX_BUDGET = TEXT_LAYERS_CEIL - FIXED_LAYERS_EXACT - DT_ROWS_EXACT  # 12,003,602,128


def matrix_bytes(M, N, r):
    payload = int(round(M * N * r / 8))
    assert abs(payload - M * N * r / 8) < 1e-6, (M, N, r)
    return payload + 2 * (M + N) + 4


def kL_for_rate(r):
    return {2.5: (5, 0, 9), 2.75: (5, 6, 10), 3.0: (6, 0, 8),
            3.5: (7, 0, 8), 4.0: (8, 0, 8)}[round(float(r), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sens', default=str(C.RES / 'step1_sens139.jsonl'))
    ap.add_argument('--out', default=str(C.WORK / 'allocation139.json'))
    ap.add_argument('--res-out', default=str(C.RES / 'step1_alloc139.jsonl'))
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--expert-rates', default='2.5,2.75,3.0,3.5,4.0')
    ap.add_argument('--spine-int8', action='store_true')
    args = ap.parse_args()
    global EXPERT_RATES, SPINE_RATE
    EXPERT_RATES = tuple(float(x) for x in args.expert_rates.split(','))
    rows = [json.loads(l) for l in open(args.sens) if l.strip()]
    mats = [r for r in rows if r.get('kind') == 'sens139']
    summ = [r for r in rows if r.get('kind') == 'sens_summary139'][-1]
    assert len(mats) == 6004, len(mats)
    # classify
    expert = []; spine = []
    for m in mats:
        name = m['matrix']
        is_exp = name.startswith('expert_up.') or name.startswith('expert_down.')
        (expert if is_exp else spine).append(m)
    n_exp = len(expert)
    n_spine = len(spine)
    assert n_exp == 23 * 128 * 2 and n_spine == 23 * 2 + 6 * 4 + 23 * 2 == 116
    # matrix byte tables
    spine_int8 = bool(args.spine_int8)
    for m in spine:
        if spine_int8:
            m['bytes'] = {SPINE_RATE: int(m['M'] * m['N'] + 2 * m['M'])}
        else:
            m['bytes'] = {SPINE_RATE: matrix_bytes(m['M'], m['N'], SPINE_RATE)}
    for m in expert:
        m['bytes'] = {r: matrix_bytes(m['M'], m['N'], r) for r in EXPERT_RATES}
    spine_bytes = sum(m['bytes'][SPINE_RATE] for m in spine)
    expert_budget = MATRIX_BUDGET - spine_bytes
    assert expert_budget > 0
    # per-bucket normalized loss coefficients
    s_all = np.array([[m['sensitivity'][b] for b in range(4)] for m in spine + expert], dtype=np.float64)
    U = s_all.sum(axis=0) + 1e-30
    spine_noise = 0.0004 if spine_int8 else NOISE[SPINE_RATE]
    fixed_loss = np.array([spine_noise * m['sensitivity'][b] / U[b]
                           for b in range(4) for m in spine], dtype=np.float64).reshape(4, n_spine).sum(axis=1)
    S_exp = np.array([[m['sensitivity'][b] for b in range(4)] for m in expert], dtype=np.float64) / U[None, :]  # [Ne,4]
    B_exp = np.array([[m['bytes'][r] for r in EXPERT_RATES] for m in expert], dtype=np.int64)  # [Ne,5]
    N_exp = np.array([NOISE[r] for r in EXPERT_RATES], dtype=np.float64)
    # cost matrix [Ne,4,5]: bucket loss contribution for choosing rate
    Cost = S_exp[:, :, None] * N_exp[None, None, :]  # [Ne,4,5]
    Bmin = B_exp.min(axis=1)
    Bmax = B_exp.max(axis=1)
    lam = np.ones(4) / 4.0
    best = None
    for it in range(args.iters):
        # binary search mu for budget
        lo, hi = 1e-18, 1e-2
        # find μ range where all choose max at lo, all min at hi (cost scale ~1e-4; bytes ~1e6)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            score = np.einsum('eb,ebr->er', lam[None, :] * np.ones((n_exp, 1)), Cost) if False else None
            # lam-weighted cost per rate: [Ne,5]
            wcost = np.einsum('b,ebr->er', lam, Cost)
            choice = np.argmin(wcost + mid * B_exp, axis=1)
            tot = int(B_exp[np.arange(n_exp), choice].sum())
            if tot > expert_budget:
                lo = mid
            else:
                hi = mid
        # evaluate at hi (<= budget)
        wcost = np.einsum('b,ebr->er', lam, Cost)
        choice = np.argmin(wcost + hi * B_exp, axis=1)
        tot = int(B_exp[np.arange(n_exp), choice].sum())
        if tot > expert_budget:
            # fallback choose lowest bytes
            choice = np.zeros(n_exp, dtype=np.int64); tot = int(B_exp[:, 0].sum())
        # residual greedy upgrades under lam objective
        resid = expert_budget - tot
        while True:
            best_up = None
            cur_b = B_exp[np.arange(n_exp), choice]
            cur_c = wcost[np.arange(n_exp), choice]
            for ri in range(1, len(EXPERT_RATES)):
                ok = choice < ri
                if not ok.any():
                    continue
                extra = B_exp[:, ri] - cur_b
                gain = cur_c - wcost[:, ri]
                mask = ok & (extra <= resid) & (gain > 0)
                if not mask.any():
                    continue
                ratio = np.where(mask, gain / np.maximum(extra, 1), -1e30)
                j = int(np.argmax(ratio))
                if ratio[j] > 0:
                    val = (float(ratio[j]), j, ri, int(extra[j]))
                    if best_up is None or val[0] > best_up[0]:
                        best_up = val
            if best_up is None:
                break
            _, j, ri, extra = best_up
            choice[j] = ri; resid -= extra; tot += extra
        loss = fixed_loss + Cost[np.arange(n_exp), :, choice].sum(axis=0)
        obj = float(loss.max())
        if best is None or obj < best[0] - 1e-15:
            best = (obj, lam.copy(), choice.copy(), loss.copy(), tot, resid)
        # multiplicative weights update toward max bucket
        grad = loss - loss.mean()
        lam = lam * np.exp(1.5 * grad / max(1e-12, loss.max()))
        lam = lam / lam.sum()
    obj, lam, choice, loss, tot, resid = best
    assert tot <= expert_budget and tot + spine_bytes <= MATRIX_BUDGET
    # build allocation schema
    alloc_layers = {}
    cnt = {str(r): 0 for r in EXPERT_RATES}
    for m in spine:
        L = m['layer']; name = m['matrix']
        M, N = m['M'], m['N']; r = SPINE_RATE
        k, k2, l = kL_for_rate(r)
        d = alloc_layers.setdefault(str(L), {})
        d[name] = dict(rate=('int8' if spine_int8 else r), M=M, N=N, bytes=m['bytes'][SPINE_RATE],
                       k=k, k_alt=k2, L=l, fmt=('int8_row' if spine_int8 else 'welq_col128'),
                       sensitivity=m['sensitivity'])
    for j, m in enumerate(expert):
        r = float(EXPERT_RATES[int(choice[j])])
        L = m['layer']; name = m['matrix']; M, N = m['M'], m['N']
        k, k2, l = kL_for_rate(r)
        d = alloc_layers.setdefault(str(L), {})
        d[name] = dict(rate=r, M=M, N=N, bytes=matrix_bytes(M, N, r), k=k, k_alt=k2, L=l,
                       sensitivity=m['sensitivity'])
        cnt[str(r)] += 1
    total_matrix = sum(mm['bytes'] for d in alloc_layers.values() for mm in d.values())
    assert total_matrix <= MATRIX_BUDGET
    per_layer = {L: sum(mm['bytes'] for mm in d.values()) for L, d in alloc_layers.items()}
    by_type = {}
    for m in expert:
        pass
    payload = dict(
        kind='allocation139', rates=EXPERT_RATES, spine_rate=SPINE_RATE,
        matrix_budget_bytes=MATRIX_BUDGET, spine_bytes=spine_bytes,
        expert_budget_bytes=expert_budget, total_matrix_bytes=int(total_matrix),
        slack_bytes=int(MATRIX_BUDGET - total_matrix),
        expert_counts=cnt, lambda_bucket=[float(x) for x in lam],
        bucket_normalized_loss=[float(x) for x in loss],
        bucket_loss_max=float(loss.max()), bucket_loss_min=float(loss.min()),
        bucket_loss_max_over_min=float(loss.max() / max(1e-30, loss.min())),
        noise_model={str(k): v for k, v in NOISE.items()}, spine_int8=spine_int8,
        candidate_expert_rates=[2.5, 2.75, 3.0, 3.5, 4.0],
        sens_tokens=int(summ['tokens']), sens_windows=int(summ['windows']),
        sens_win_per_bucket=int(summ['win_per_bucket']),
        recipe=dict(tile='Col128 T=64', tb_mode=2, tb_wrap=64, p2b16=True,
                    gammas=[0.35, 0.06], mult=1.04, su_mode='blend05',
                    bsub=64, bpar=16, blk=128, blk_out=128, n_lut=1024),
        layers=alloc_layers,
        per_layer_bytes=per_layer,
    )
    json.dump(payload, open(args.out, 'w'), sort_keys=True)
    rec = {k: v for k, v in payload.items() if k not in ('layers', 'per_layer_bytes')}
    C.append(args.res_out, rec)
    print('ALLOC139 DONE', json.dumps({k: rec[k] for k in (
        'total_matrix_bytes', 'slack_bytes', 'spine_bytes', 'expert_budget_bytes',
        'expert_counts', 'bucket_loss_max', 'bucket_loss_min', 'bucket_loss_max_over_min')}, indent=2))


if __name__ == '__main__':
    main()
