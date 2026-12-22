"""exp141 Step 1c: exact discrete Lagrangian marginal-error-per-byte allocation.

Spine/shared fixed INT8 LDLQ (8.0 bpw); lm_head Col128 4.0 + 1-bit residual = exact 220,468,484 B;
routed experts smooth {2.25,2.5,2.75,3.0,3.5} bpw (no 2.0/4.0), calibrated H-MSE noise model,
min sum_i S_i * noise(r_i) s.t. exact text-layer ceiling <= 12,029,244,240 B (total <= 12,954,361,172).
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import numpy as np
import common141 as C

RATES = (2.25, 2.5, 2.75, 3.0, 3.5)
TEXT_CEIL = 12_029_244_240
TOTAL_CEIL = 12_954_361_172
EMBED_BYTES = 704_643_072
FNORM_BYTES = 5_376
FIXED_LAYERS = 17_728_640
DT_ROWS = 7_913_472
LM_HEAD_BYTES = 220_468_484  # Col128 4.0 (176,428,292) + 1-bit residual signs/scales (44,040,192)
LM_HEAD_BUCKET = 220_468_484
HEAD4_BYTES = 176_428_292
RES_BYTES = 44_040_192
SPINE_RATE = 8.0


def spine_bytes(M, N):
    return M * N + 2 * M


def kL_for_rate(r):
    return {2.25: (4, 5, 10), 2.5: (5, 0, 9), 2.75: (5, 6, 10), 3.0: (6, 0, 8), 3.5: (7, 0, 8)}[round(float(r), 2)]


def matrix_bytes(M, N, r):
    # exact payload bytes for Col128 T=64 fractional/fixed rate
    num = int(round(M * N * float(r) / 8.0))
    assert abs(num - M * N * float(r) / 8.0) < 1e-6, (M, N, r)
    return num + 2 * (M + N) + 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.WORK / 'allocation141.json'))
    ap.add_argument('--res-out', default=str(C.RES / 'step1_alloc141.jsonl'))
    ap.add_argument('--reserve', type=int, default=1_000_000)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(C.RES / 'step1_sens141.jsonl') if l.strip()]
    mats = [r for r in rows if r.get('kind') == 'sens141']
    summ = [r for r in rows if r.get('kind') == 'sens_summary141'][-1]
    assert len(mats) == 6004, len(mats)
    calib = [json.loads(l) for l in open(C.RES / 'step1_calib141.jsonl') if l.strip()]
    csum = [r for r in calib if r.get('kind') == 'calib_summary141'][-1]
    noise = {float(k): float(v['median']) for k, v in csum['noise_model'].items()}
    for r in RATES: assert r in noise and noise[r] > 0
    spine = []; expert = []
    for m in mats:
        nm = m['matrix']
        (expert if nm.startswith('expert_up.') or nm.startswith('expert_down.') else spine).append(m)
    assert len(expert) == 23 * 128 * 2 and len(spine) == 116
    spine_bytes_total = sum(spine_bytes(m['M'], m['N']) for m in spine)
    text_matrix_ceiling = TEXT_CEIL - FIXED_LAYERS - DT_ROWS
    expert_budget = text_matrix_ceiling - spine_bytes_total - int(args.reserve)
    # budget of all matrix bytes (spine + experts) <= text_matrix_ceiling - reserve
    assert expert_budget > 8_000_000_000
    S_exp = np.array([np.mean(m['sensitivity']) for m in expert], dtype=np.float64)
    # 2.25 bpw only for truly dead experts: lowest 5% sensitivity (295 matrices)
    cold_q = float(np.quantile(S_exp, 0.05)); cold = S_exp <= cold_q
    B_exp = np.array([[matrix_bytes(m['M'], m['N'], r) for r in RATES] for m in expert], dtype=np.int64)
    N_exp = np.array([noise[r] for r in RATES], dtype=np.float64)
    # Lagrangian: choose r minimizing S_i*noise_r + lambda*bytes
    lo, hi = 1e-18, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        score = S_exp[:, None] * N_exp[None, :] + mid * B_exp
        score[~cold, 0] += 1e6
        ch = np.argmin(score, axis=1)
        tot = int(B_exp[np.arange(len(expert)), ch].sum())
        if tot > expert_budget: lo = mid
        else: hi = mid
    score = S_exp[:, None] * N_exp[None, :] + hi * B_exp
    score[~cold, 0] += 1e6
    choice = np.argmin(score, axis=1)
    tot = int(B_exp[np.arange(len(expert)), choice].sum())
    if tot > expert_budget:
        choice = np.zeros(len(expert), dtype=np.int64)
        tot = int(B_exp[:, 0].sum())
    resid = expert_budget - tot
    # residual greedy upgrades by marginal error reduction per byte
    while True:
        cur_b = B_exp[np.arange(len(expert)), choice]
        cur_c = S_exp * N_exp[choice]
        best = None
        for ri in range(1, len(RATES)):
            ok = choice < ri
            if not ok.any(): continue
            extra = B_exp[:, ri] - cur_b
            gain = cur_c - S_exp * N_exp[ri]
            mask = ok & (extra <= resid) & (gain > 0)
            if not mask.any(): continue
            ratio = np.where(mask, gain / np.maximum(extra, 1), -1e30)
            j = int(np.argmax(ratio))
            if ratio[j] > 0:
                val = (float(ratio[j]), j, ri, int(extra[j]))
                if best is None or val[0] > best[0]: best = val
        if best is None: break
        _, j, ri, extra = best
        choice[j] = ri; resid -= extra; tot += extra
    assert tot <= expert_budget
    # build allocation
    alloc_layers = {}
    cnt = {str(r): 0 for r in RATES}
    for m in spine:
        L = m['layer']; nm = m['matrix']; M, N = m['M'], m['N']
        d = alloc_layers.setdefault(str(L), {})
        d[nm] = dict(rate='int8', M=M, N=N, bytes=spine_bytes(M, N), k=0, k_alt=0, L=0,
                     fmt='int8_row', sensitivity=m['sensitivity'])
    for j, m in enumerate(expert):
        r = float(RATES[int(choice[j])]); L = m['layer']; nm = m['matrix']; M, N = m['M'], m['N']
        k, k2, l = kL_for_rate(r)
        d = alloc_layers.setdefault(str(L), {})
        d[nm] = dict(rate=r, M=M, N=N, bytes=matrix_bytes(M, N, r), k=k, k_alt=k2, L=l,
                     fmt='welq_col128', sensitivity=m['sensitivity'])
        cnt[str(r)] += 1
    total_matrix = sum(mm['bytes'] for d in alloc_layers.values() for mm in d.values())
    text_layers = total_matrix + FIXED_LAYERS + DT_ROWS
    total_tensor = text_layers + EMBED_BYTES + FNORM_BYTES + LM_HEAD_BYTES
    assert text_layers <= TEXT_CEIL, (text_layers, TEXT_CEIL)
    assert total_tensor <= TOTAL_CEIL, (total_tensor, TOTAL_CEIL)
    assert LM_HEAD_BYTES <= LM_HEAD_BUCKET and LM_HEAD_BYTES == HEAD4_BYTES + RES_BYTES
    per_layer = {L: sum(mm['bytes'] for mm in d.values()) for L, d in alloc_layers.items()}
    # average expert bpw over all 5888 matrices (payload bits / params)
    exp_params = sum(m['M'] * m['N'] for m in expert)
    exp_payload = sum(mm['bytes'] - 2 * (mm['M'] + mm['N']) - 4
                      for d in alloc_layers.values() for mm in d.values() if mm['fmt'] == 'welq_col128')
    avg_bpw = 8.0 * exp_payload / exp_params
    # spine downsizing proxy from calibration sample
    spine_sens = sum(np.mean(m['sensitivity']) for m in spine)
    spine_vals = [r for r in calib if r.get('kind') == 'calib_spine141']
    rel6 = float(np.mean([r['int6_rel_mse'] for r in spine_vals])) if spine_vals else None
    rel8 = float(np.mean([r['int8_rel_mse'] for r in spine_vals])) if spine_vals else None
    payload = dict(
        kind='allocation141', rates=list(RATES), spine_rate='int8', spine_bytes=int(spine_bytes_total),
        lm_head_bytes=LM_HEAD_BYTES, lm_head_parts=dict(col128_4_0=HEAD4_BYTES, residual_1bit=RES_BYTES),
        lm_head_bucket=LM_HEAD_BUCKET, total_ceiling=TOTAL_CEIL, text_ceiling=TEXT_CEIL,
        fixed_layers=FIXED_LAYERS, dt_rows=DT_ROWS, embed_bytes=EMBED_BYTES, fnorm_bytes=FNORM_BYTES,
        text_matrix_ceiling=text_matrix_ceiling, expert_budget_bytes=expert_budget,
        total_matrix_bytes=total_matrix, text_layers_bytes=text_layers, total_tensor_bytes=total_tensor,
        text_unused_bytes=int(TEXT_CEIL - text_layers), total_unused_bytes=int(TOTAL_CEIL - total_tensor),
        expert_counts=cnt, expert_avg_bpw=round(avg_bpw, 4), dead_experts_2p25=int(cold.sum()),
        cal='cal_mix_nemotron', spine_quant='int8_ldlq_bcd',
        noise_model={str(k): v for k, v in noise.items()}, calib_summary=csum['noise_model'],
        spine_downsize_proxy=dict(int6_rel_mse=rel6, int8_rel_mse=rel8, spine_sensitivity=float(spine_sens)),
        lambda_=float(hi), sens_tokens=int(summ['tokens']), sens_windows=int(summ['windows']),
        sens_win_per_bucket=int(summ['win_per_bucket']), sens_cal='cal_mix_nemotron',
        recipe=dict(tile='Col128 T=64', tb_mode=2, tb_wrap=64, p4a16=True,
                    gammas4=[0.45, 0.20, 0.08, 0.03], mult=1.04, su_mode='blend05',
                    bsub=64, bpar=16, blk=128, blk_out=128, n_lut=1024),
        layers=alloc_layers, per_layer_bytes=per_layer,
    )
    json.dump(payload, open(args.out, 'w'), sort_keys=True)
    rec = {k: v for k, v in payload.items() if k not in ('layers', 'per_layer_bytes')}
    C.append(args.res_out, rec)
    print('ALLOC141 DONE', json.dumps({k: rec[k] for k in (
        'spine_bytes', 'lm_head_bytes', 'expert_budget_bytes', 'total_matrix_bytes',
        'text_layers_bytes', 'total_tensor_bytes', 'text_unused_bytes', 'total_unused_bytes',
        'expert_counts', 'expert_avg_bpw', 'noise_model')}, indent=2), flush=True)

if __name__ == '__main__':
    main()
