"""exp140 Step 1b: global cross-layer/per-expert min-max fairness allocation on cal_sc_nemotron.

Rates {2.0 (coldest dead experts only, RMS<=40% enforced in build), 2.5, 3.0, 3.5, 4.0 bpw}
with INT8 spine/shared; exact Col128 stored bytes; P4aB16 on <=3.0 bpw experts (P2B16 above).
Uses lm_head audit locked matrix budget (strictly <= 12,954,361,172 B total) with a reserve.
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import numpy as np
import common140 as C

EXPERT_RATES = (2.0, 2.5, 3.0, 3.5, 4.0)
SPINE_RATE = 4.0
NOISE = {2.0: 0.050, 2.5: 0.035, 3.0: 0.017, 3.5: 0.0105, 4.0: 0.0065}
TEXT_LAYERS_CEIL = 12_029_244_240
FIXED_LAYERS_EXACT = 17_728_640
DT_ROWS_EXACT = 23 * 64 * 2688 * 2
TOTAL_CEIL = 12_954_361_172


def matrix_bytes(M, N, r):
    payload = int(round(M * N * r / 8))
    assert abs(payload - M * N * r / 8) < 1e-6, (M, N, r)
    return payload + 2 * (M + N) + 4


def kL_for_rate(r):
    return {2.0: (4, 0, 10), 2.5: (5, 0, 9), 2.75: (5, 6, 10), 3.0: (6, 0, 8),
            3.5: (7, 0, 8), 4.0: (8, 0, 8)}[round(float(r), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sens', default=str(C.RES / 'step1_sens140.jsonl'))
    ap.add_argument('--out', default=str(C.WORK / 'allocation140.json'))
    ap.add_argument('--res-out', default=str(C.RES / 'step1_alloc140.jsonl'))
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--slack', type=int, default=200_000_000)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.sens) if l.strip()]
    mats = [r for r in rows if r.get('kind') == 'sens140']
    summ = [r for r in rows if r.get('kind') == 'sens_summary140'][-1]
    assert len(mats) == 6004, len(mats)
    audit = [json.loads(l) for l in open(C.RES / 'step1_lm_head_audit140.jsonl') if l.strip()]
    asum = [r for r in audit if r.get('kind') == 'lm_head_audit_summary140'][-1]
    full_budget = int(asum['matrix_budget_bytes'])
    text_matrix_ceiling = TEXT_LAYERS_CEIL - FIXED_LAYERS_EXACT - DT_ROWS_EXACT
    budget = min(full_budget, text_matrix_ceiling - int(args.slack))
    assert budget > 8_000_000_000
    expert = []; spine = []
    for m in mats:
        name = m['matrix']
        (expert if (name.startswith('expert_up.') or name.startswith('expert_down.')) else spine).append(m)
    n_exp = len(expert); n_spine = len(spine)
    assert n_exp == 23 * 128 * 2 and n_spine == 23 * 2 + 6 * 4 + 23 * 2 == 116
    for m in spine:
        m['bytes'] = {SPINE_RATE: int(m['M'] * m['N'] + 2 * m['M'])}
    for m in expert:
        m['bytes'] = {r: matrix_bytes(m['M'], m['N'], r) for r in EXPERT_RATES}
    spine_bytes = sum(m['bytes'][SPINE_RATE] for m in spine)
    expert_budget = budget - spine_bytes
    assert expert_budget > 0
    s_all = np.array([[m['sensitivity'][b] for b in range(4)] for m in spine + expert], dtype=np.float64)
    U = s_all.sum(axis=0) + 1e-30
    spine_noise = 0.0004
    fixed_loss = np.array([spine_noise * m['sensitivity'][b] / U[b]
                           for b in range(4) for m in spine], dtype=np.float64).reshape(4, n_spine).sum(axis=1)
    S_exp = np.array([[m['sensitivity'][b] for b in range(4)] for m in expert], dtype=np.float64) / U[None, :]
    B_exp = np.array([[m['bytes'][r] for r in EXPERT_RATES] for m in expert], dtype=np.int64)
    N_exp = np.array([NOISE[r] for r in EXPERT_RATES], dtype=np.float64)
    Cost = S_exp[:, :, None] * N_exp[None, None, :]
    smax = S_exp.max(axis=1)
    cold_q = float(np.quantile(smax, 0.10))
    cold = smax <= cold_q
    assert 50 <= int(cold.sum()) <= 800, int(cold.sum())
    lam = np.ones(4) / 4.0
    best = None
    for it in range(args.iters):
        lo, hi = 1e-18, 1e-2
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            wcost = np.einsum('b,ebr->er', lam, Cost)
            wcost[~cold, 0] += 1e6
            choice = np.argmin(wcost + mid * B_exp, axis=1)
            tot = int(B_exp[np.arange(n_exp), choice].sum())
            if tot > expert_budget: lo = mid
            else: hi = mid
        wcost = np.einsum('b,ebr->er', lam, Cost)
        wcost[~cold, 0] += 1e6
        choice = np.argmin(wcost + hi * B_exp, axis=1)
        tot = int(B_exp[np.arange(n_exp), choice].sum())
        if tot > expert_budget:
            choice = np.ones(n_exp, dtype=np.int64); tot = int(B_exp[:, 1].sum())
        resid = expert_budget - tot
        while True:
            best_up = None
            cur_b = B_exp[np.arange(n_exp), choice]
            cur_c = wcost[np.arange(n_exp), choice]
            for ri in range(1, len(EXPERT_RATES)):
                ok = choice < ri
                if not ok.any(): continue
                extra = B_exp[:, ri] - cur_b
                gain = cur_c - wcost[:, ri]
                mask = ok & (extra <= resid) & (gain > 0)
                if not mask.any(): continue
                ratio = np.where(mask, gain / np.maximum(extra, 1), -1e30)
                j = int(np.argmax(ratio))
                if ratio[j] > 0:
                    val = (float(ratio[j]), j, ri, int(extra[j]))
                    if best_up is None or val[0] > best_up[0]: best_up = val
            if best_up is None: break
            _, j, ri, extra = best_up
            choice[j] = ri; resid -= extra; tot += extra
        loss = fixed_loss + Cost[np.arange(n_exp), :, choice].sum(axis=0)
        obj = float(loss.max())
        if best is None or obj < best[0] - 1e-15:
            best = (obj, lam.copy(), choice.copy(), loss.copy(), tot, resid)
        grad = loss - loss.mean()
        lam = lam * np.exp(1.5 * grad / max(1e-12, loss.max()))
        lam = lam / lam.sum()
    obj, lam, choice, loss, tot, resid = best
    assert tot <= expert_budget and tot + spine_bytes <= budget
    assert all((int(choice[j]) != 0) or bool(cold[j]) for j in range(n_exp))
    alloc_layers = {}
    cnt = {str(r): 0 for r in EXPERT_RATES}
    for m in spine:
        L = m['layer']; name = m['matrix']; M, N = m['M'], m['N']; r = SPINE_RATE
        k, k2, l = kL_for_rate(r)
        d = alloc_layers.setdefault(str(L), {})
        d[name] = dict(rate='int8', M=M, N=N, bytes=m['bytes'][SPINE_RATE], k=k, k_alt=k2, L=l,
                       fmt='int8_row', sensitivity=m['sensitivity'])
    for j, m in enumerate(expert):
        r = float(EXPERT_RATES[int(choice[j])])
        L = m['layer']; name = m['matrix']; M, N = m['M'], m['N']
        k, k2, l = kL_for_rate(r)
        d = alloc_layers.setdefault(str(L), {})
        d[name] = dict(rate=r, M=M, N=N, bytes=matrix_bytes(M, N, r), k=k, k_alt=k2, L=l,
                       fmt='welq_col128', sensitivity=m['sensitivity'])
        cnt[str(r)] += 1
    total_matrix = sum(mm['bytes'] for d in alloc_layers.values() for mm in d.values())
    assert total_matrix <= budget
    total_tensor = (total_matrix + FIXED_LAYERS_EXACT + DT_ROWS_EXACT + 704_643_072 + 5_376 + int(asum['best_tensor_bytes']))
    assert total_tensor <= TOTAL_CEIL, (total_tensor, TOTAL_CEIL)
    per_layer = {L: sum(mm['bytes'] for mm in d.values()) for L, d in alloc_layers.items()}
    payload = dict(
        kind='allocation140', rates=list(EXPERT_RATES), spine_rate=SPINE_RATE,
        lm_head_best=asum['best'], lm_head_bytes=int(asum['best_tensor_bytes']),
        matrix_budget_full=full_budget, text_matrix_ceiling=text_matrix_ceiling, slack_reserve_bytes=int(args.slack),
        matrix_budget_bytes=budget, spine_bytes=spine_bytes,
        expert_budget_bytes=expert_budget, total_matrix_bytes=int(total_matrix),
        slack_bytes=int(budget - total_matrix),
        expected_total_tensor_bytes=int(total_tensor), total_ceiling=TOTAL_CEIL,
        expert_counts=cnt, cold_quantile=cold_q, cold_experts=int(cold.sum()),
        lambda_bucket=[float(x) for x in lam],
        bucket_normalized_loss=[float(x) for x in loss],
        bucket_loss_max=float(loss.max()), bucket_loss_min=float(loss.min()),
        bucket_loss_max_over_min=float(loss.max() / max(1e-30, loss.min())),
        noise_model={str(k): v for k, v in NOISE.items()}, spine_int8=True,
        candidate_expert_rates=list(EXPERT_RATES),
        sens_tokens=int(summ['tokens']), sens_windows=int(summ['windows']),
        sens_win_per_bucket=int(summ['win_per_bucket']), sens_cal='cal_sc_nemotron',
        recipe=dict(tile='Col128 T=64', tb_mode=2, tb_wrap=64, p4a16_le3=True, p2b16_gt3=True,
                    gammas4=[0.45, 0.20, 0.08, 0.03], gammas2=[0.35, 0.06], mult=1.04,
                    su_mode='blend05', bsub=64, bpar=16, blk=128, blk_out=128, n_lut=1024,
                    rms_max_2bpw=0.40),
        layers=alloc_layers, per_layer_bytes=per_layer,
    )
    json.dump(payload, open(args.out, 'w'), sort_keys=True)
    rec = {k: v for k, v in payload.items() if k not in ('layers', 'per_layer_bytes')}
    C.append(args.res_out, rec)
    print('ALLOC140 DONE', json.dumps({k: rec[k] for k in (
        'lm_head_best', 'lm_head_bytes', 'matrix_budget_bytes', 'total_matrix_bytes',
        'slack_bytes', 'expected_total_tensor_bytes', 'expert_counts', 'cold_experts',
        'bucket_loss_max', 'bucket_loss_min', 'bucket_loss_max_over_min')}, indent=2))


if __name__ == '__main__':
    main()
