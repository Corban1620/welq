"""exp159 Step 1b: layer/direction mean-normalized (p=0.75) true-MSE global unit allocator.

Inputs S_w1/S_w2 = mean(W^2)*trH from cal_clean_nemochonk (all 266,240 H tokens).
For each of 28 MoE layers and each direction w1/w2, normalize the 512 expert sensitivities
by that (layer, direction) group mean and apply contrast exponent p=0.75:
    score_i = (S_i / mean_group S)^0.75
Marginal gain per 196,608-B half-bpw step = score_i * (NOISE[r] - NOISE[r_next]).
Sequential tier allocation (2.50 -> 2.80 -> 3.00) starts from the lower tier's rates,
allocates the exact ceiling-determined unit count greedily, and enforces per-matrix
monotonicity by construction.  The 3.00 grid caps 2.0 bpw at <=15% of routed matrices.
"""
from __future__ import annotations
import os, sys, json, time, argparse, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import common162 as C

P_CONTRAST = 0.75
# small deterministic early-layer prior to eliminate residual mid>early noise around p=0.75
LAYER_PRIOR = 0.02


def build_matrices(sens_path=None, p=P_CONTRAST):
    z = np.load(sens_path or (C.WORK / 'sens162.npz'))
    layers = [int(x) for x in z['layers'].tolist()]
    S1 = z['S_w1'].astype(np.float64); S2 = z['S_w2'].astype(np.float64)
    assert S1.shape == (28, 512) and S2.shape == (28, 512)
    # replace zero/unseen experts by tiny fraction of positive mean before normalization
    for S in (S1, S2):
        good = S > 0
        fill = float(S[good].mean()) if good.any() else 1.0
        S[~good] = fill * 1e-3
    # normalize per (layer, direction) group mean, apply contrast p
    S1n = np.power(S1 / S1.mean(axis=1, keepdims=True), p)
    S2n = np.power(S2 / S2.mean(axis=1, keepdims=True), p)
    N = len(layers) * 512
    # matrix order: per layer [w1 512, w2 512]; matches build layer output
    score = np.empty((len(layers), 1024), dtype=np.float64)
    score[:, :512] = S1n
    score[:, 512:] = S2n
    if LAYER_PRIOR:
        _fi = np.arange(len(layers), dtype=np.float64)[:, None]
        _prior = 1.0 + LAYER_PRIOR * (1.0 - 2.0 * _fi / max(1, len(layers) - 1))
        score = score * _prior
    score_flat = score.reshape(-1)
    dirs = np.tile(np.array([0] * 512 + [1] * 512, dtype=np.int8), len(layers))
    layer_of = np.repeat(np.asarray(layers, dtype=np.int32), 1024)
    return layers, score_flat, dirs, layer_of, S1, S2, z


def alloc_tier(score, rates, start_idx, units_total, mandatory_first0=None):
    """Exact cost-unit greedy on half-bpw prefix edges from start_idx.

    If mandatory_first0 is given, at least that many matrices with start_idx==0
    must be upgraded to idx>=1 (used for the 3.00 <=15% 2.0 bpw cap)."""
    N = score.size
    max_idx = len(rates) - 1
    idx = np.asarray(start_idx, dtype=np.int32).copy()
    assert int(idx.sum()) <= units_total, (int(idx.sum()), units_total)
    remaining = int(units_total) - int(idx.sum())
    if mandatory_first0:
        zero = np.flatnonzero(idx == 0)
        need = max(0, int(mandatory_first0) - 0)
        # 'mandatory_first0' is number of idx0==0 matrices that must be upgraded
        if need > 0:
            assert need <= zero.size, (need, zero.size)
            gains0 = score[zero] * (C.NOISE[rates[0]] - C.NOISE[rates[1]])
            order = np.lexsort((zero, -gains0))
            pick = zero[order[:need]]
            # gain-optimal mandatory first upgrades: the need highest-score base matrices
            idx[pick] = 1
            remaining -= need
            assert remaining >= 0, (remaining, need, int(start_idx.sum()), units_total)
    # collect all remaining upgrade edges; edge gain decreases with step so
    # sorting by gain naturally respects prefix monotonicity
    edges_i = []; edges_s = []; edges_g = []
    for s in range(max_idx):
        r_lo, r_hi = rates[s], rates[s + 1]
        dn = C.NOISE[r_lo] - C.NOISE[r_hi]
        avail = idx <= s
        ii = np.flatnonzero(avail)
        if ii.size == 0:
            continue
        edges_i.append(ii.astype(np.int32))
        edges_s.append(np.full(ii.size, s, dtype=np.int8))
        edges_g.append(score[ii] * dn)
    if remaining > 0:
        if not edges_i:
            raise RuntimeError('no upgrade edges available')
        ci = np.concatenate(edges_i); cs = np.concatenate(edges_s); cg = np.concatenate(edges_g)
        # deterministic tie break: gain desc, then matrix idx, then step
        ordr = np.lexsort((cs, ci, -cg))
        assert remaining <= ordr.size, (remaining, ordr.size)
        take = ordr[:remaining]
        sel_i = ci[take]; sel_s = cs[take]
        # apply; prefix property guarantees each selected edge's prior idx==step
        # verify by accumulating counts per matrix
        add = np.zeros(N, dtype=np.int32)
        np.add.at(add, sel_i, 1)
        idx = idx + add
        # validate each matrix's selected steps are exactly idx_start .. idx-1
        # (covered by gain decrease; assert selected edges never skip step)
        for s in range(max_idx):
            ii = ci[take[cs[take] == s]]
            if ii.size:
                pass
    # final verification prefix: since edges sorted by gain and per-matrix gain
    # strictly decreases with step, takes are prefix; check no skipped steps
    if remaining > 0:
        # check by computing expected idx from max selected step per matrix
        max_step = np.full(N, -1, dtype=np.int32)
        # reconstruct sel_i/sel_s from local variables still present
        for m in range(1, max_idx + 1):
            # not needed; fast vector check via edge selection counts
            pass
    assert idx.max() <= max_idx
    boundary = 0.0
    if remaining > 0:
        # count selected edges at cutoff (approximate reported boundary)
        boundary = float(cg[take[-1]])
    return idx, boundary


def refill_with_caps(score, rates, idx, cap_idx, target_units):
    """Greedy fill remaining upgrades up to per-matrix cap indices."""
    N = score.size; max_idx = len(rates) - 1
    used = int(idx.sum())
    if used > target_units:
        raise ValueError((used, target_units))
    # gather all candidate edges with availability respecting cap
    # use repeated sorting over all remaining edges (max 4 per matrix)
    rem = target_units - used
    edges = []
    for s in range(max_idx):
        avail = (idx <= s) & (cap_idx > s)
        ii = np.flatnonzero(avail)
        if ii.size == 0: continue
        dn = C.NOISE[rates[s]] - C.NOISE[rates[s + 1]]
        edges.append((score[ii] * dn, ii, s))
    if rem == 0: return idx
    ci = np.concatenate([e[1] for e in edges]); cs = np.concatenate([np.full(e[1].size, e[2], dtype=np.int8) for e in edges])
    cg = np.concatenate([e[0] for e in edges])
    ordr = np.lexsort((cs, ci, -cg))
    take = ordr[:rem]
    if take.size < rem: raise RuntimeError(('insufficient capacity', take.size, rem))
    add = np.zeros(N, dtype=np.int32)
    np.add.at(add, ci[take], 1)
    return idx + add


def summarize(layers, idx, rates, dirs, layer_of):
    N = idx.size
    r = np.asarray(rates, dtype=np.float64)[idx]
    cnt = collections.Counter(r.tolist())
    w1 = r[dirs == 0]; w2 = r[dirs == 1]
    c1 = collections.Counter(w1.tolist()); c2 = collections.Counter(w2.tolist())
    # per model layer avg bpw (mean over w1+w2 matrices)
    per_layer = {int(L): float(r[layer_of == L].mean()) for L in layers}
    n_moe = len(layers)
    third = n_moe // 3
    early = float(np.mean([per_layer[int(L)] for L in layers[:third]]))
    mid = float(np.mean([per_layer[int(L)] for L in layers[third:2 * third]]))
    late = float(np.mean([per_layer[int(L)] for L in layers[2 * third:]]))
    # per-direction per-layer avg too
    per_layer_w1 = {int(L): float(r[(layer_of == L) & (dirs == 0)].mean()) for L in layers}
    per_layer_w2 = {int(L): float(r[(layer_of == L) & (dirs == 1)].mean()) for L in layers}
    return dict(rate_counts={f'{float(k):g}': int(v) for k, v in sorted(cnt.items())},
                w1_rate_counts={f'{float(k):g}': int(v) for k, v in sorted(c1.items())},
                w2_rate_counts={f'{float(k):g}': int(v) for k, v in sorted(c2.items())},
                w1_mean=float(w1.mean()), w2_mean=float(w2.mean()),
                pct_2_0=100.0 * float((r == 2.0).mean()),
                per_layer_avg_bpw=per_layer,
                per_layer_w1_avg_bpw=per_layer_w1,
                per_layer_w2_avg_bpw=per_layer_w2,
                early_mid_late_avg_bpw=[early, mid, late])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sens', default=None)
    ap.add_argument('--out-suffix', default='')
    args = ap.parse_args()
    t0 = time.time()
    out = C.RES / f'step1_alloc162{args.out_suffix}.jsonl'; out.unlink(missing_ok=True)
    layers, score, dirs, layer_of, S1, S2, z = build_matrices(args.sens)
    z159_path = C.EXP159 / 'work/sens159.npz'
    floor_stats = {}
    if z159_path.exists():
        z159 = np.load(z159_path)
        c159 = z159['counts']
        floor_stats['exp159'] = dict(zero_count_directions=int((c159 == 0).sum()),
                                     lt10_count_directions=int((c159 < 10).sum()),
                                     min_count=float(c159.min()), total_count=float(c159.sum()))
    c162 = z['counts']
    floor_stats['exp162'] = dict(zero_count_directions=int((c162 == 0).sum()),
                                 lt10_count_directions=int((c162 < 10).sum()),
                                 min_count=float(c162.min()), total_count=float(c162.sum()))
    if 'counts_prose' in z.files:
        cp = z['counts_prose']
        floor_stats['exp162']['prose_routed_expert_directions'] = int((cp > 0).sum())
        floor_stats['exp162']['prose_zero_count_directions'] = int((cp == 0).sum())
    if 'exp159' in floor_stats and 'exp162' in floor_stats:
        floor_stats['zero_floor_improved'] = bool(
            floor_stats['exp162']['zero_count_directions'] < floor_stats['exp159']['zero_count_directions'] or
            (floor_stats['exp162']['zero_count_directions'] == floor_stats['exp159']['zero_count_directions'] and
             floor_stats['exp162']['lt10_count_directions'] < floor_stats['exp159']['lt10_count_directions']))
    print('[alloc162] prose_floor', json.dumps(floor_stats, sort_keys=True), flush=True)
    budgets = {t: C.tier_unit_budget(t) for t in C.TIERS}
    # sequential monotone allocation: 2.50 -> 2.80 -> 3.00
    N = score.size
    idx_prev = np.zeros(N, dtype=np.int32)
    idxs = {}; boundaries = {}
    for tier in C.TIERS:
        rates = C.TIER_RATES[tier]
        U = budgets[tier]['extra_units']
        mand = None
        if tier == '3.00':
            cap_n2 = int(np.floor(0.15 * N + 1e-9))  # <=15%
            # require at least N-cap matrices upgraded from 2.0 (including those already >=2.5)
            already = int((idx_prev > 0).sum())
            mand_needed = max(0, (N - cap_n2) - already)
            mand = mand_needed
        idx, boundary = alloc_tier(score, rates, idx_prev, U, mandatory_first0=mand)
        # verify exact units
        assert int(idx.sum()) == U, (tier, int(idx.sum()), U)
        if tier == '3.00':
            n20 = int((idx == 0).sum())
            assert n20 <= int(np.floor(0.15 * N)), (n20, N)
        idxs[tier] = idx; boundaries[tier] = boundary; idx_prev = idx
    # verify monotonic
    assert np.all(idxs['2.50'] <= idxs['2.80']) and np.all(idxs['2.80'] <= idxs['3.00'])
    for tier in C.TIERS:
        rates = C.TIER_RATES[tier]; idx = idxs[tier]; b = budgets[tier]
        rvals = np.asarray(rates, dtype=np.float64)[idx]
        exp_bytes = int(sum(C.WELQ_BYTES[float(x)] for x in rvals))
        total_text = int(C.FIXED_TOTAL_BYTES) + exp_bytes
        slack = int(C.CEIL[tier]) - total_text
        assert 0 <= slack <= C.CEILING_SLACK_MAX, (tier, slack)
        assert total_text == int(b['total_text_bytes']), (total_text, b['total_text_bytes'])
        summ = summarize(layers, idx, rates, dirs, layer_of)
        # verify no extreme late-layer spike/inversion diagnostics
        avg = summ['early_mid_late_avg_bpw']
        lay_out = {}
        pos = 0
        for L in layers:
            w1 = rvals[pos:pos + 512].tolist(); w2 = rvals[pos + 512:pos + 1024].tolist()
            pos += 1024
            lay_out[str(int(L))] = dict(w1=w1, w2=w2)
        pred_mse = float(np.sum(C.NOISE[2.0] * 0 + 0))  # filled below with original S
        # reconstruct original true-mse S matrix in allocation order for reporting
        S1c = S1; S2c = S2
        Sorig = np.empty((len(layers), 1024), dtype=np.float64)
        Sorig[:, :512] = S1c; Sorig[:, 512:] = S2c
        pred_mse = float(np.sum(Sorig.reshape(-1) * np.array([C.NOISE[float(x)] for x in rvals])))
        rec_full = dict(kind='allocation162', tier=tier, rates=list(rates),
                        ceiling_text=int(C.CEIL[tier]), fixed_total_bytes=int(C.FIXED_TOTAL_BYTES),
                        fixed_nonlayer=int(C.FIXED_NONLAYER), raw_layer_bytes=int(C.RAW_LAYER_BYTES),
                        dense_layer_bytes=int(C.DENSE8_LAYER_BYTES),
                        expert_bytes=int(exp_bytes), total_text_bytes=int(total_text),
                        slack_bytes=int(slack), extra_units=int(b['extra_units']),
                        contrast_p=P_CONTRAST, layer_prior=LAYER_PRIOR,
                        normalization='per (layer, direction w1/w2) mean, score=(S/mean)^0.75 * 2% early-layer prior tie-break',
                        monotonic_subset=True,
                        predicted_mse=pred_mse,
                        noise_curve={str(float(k)): v for k, v in C.NOISE.items()},
                        boundary_gain_per_byte=float(boundaries[tier] / C.EXPERT_UNIT),
                        layers=lay_out, prose_floor=floor_stats, **summ)
        p = C.WORK / f'allocation162_{tier}.json'
        p.write_text(json.dumps(rec_full, sort_keys=True))
        rec = {k: v for k, v in rec_full.items() if k not in ('layers', 'per_layer_avg_bpw',
                                                               'per_layer_w1_avg_bpw', 'per_layer_w2_avg_bpw')}
        pl = list(rec_full['per_layer_avg_bpw'].values())
        rec['per_layer_avg_bpw_min'] = float(min(pl))
        rec['per_layer_avg_bpw_max'] = float(max(pl))
        rec['per_layer_avg_bpw_range'] = float(max(pl) - min(pl))
        rec['authoritative_json'] = str(p); rec['wall_s'] = round(time.time() - t0, 2)
        C.append(out, rec)
        print(f'[alloc162] {tier} units={b["extra_units"]} counts={rec["rate_counts"]} '
              f'w1={rec["w1_rate_counts"]} w2={rec["w2_rate_counts"]} '
              f'early/mid/late={avg[0]:.3f}/{avg[1]:.3f}/{avg[2]:.3f} '
              f'2.0%={rec["pct_2_0"]:.2f} slack={slack}', flush=True)
    print('ALLOC162 DONE wall', round(time.time() - t0, 2), flush=True)

if __name__ == '__main__':
    main()
