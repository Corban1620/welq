"""exp157 Step 1b: true-MSE global Lagrangian unit allocation for 2.50/2.80/3.00 tiers.

All 28,672 routed expert matrices (28 MoE layers x 512 experts x w1/w2) are assigned
the tier-specific native rates under exact text ceilings (<=2 MB slack). Utility per
upgrade step is S_i * (noise(r_prev) - noise(r_next)) with S_i = mean(W^2)*trH from the
BF16 source calibration pass. Each 0.5 bpw step costs exactly 196,608 B; sorting all
marginal gains is the exact unit-cost Lagrangian solution.  Per-matrix monotonicity
r_2.50 <= r_2.80 <= r_3.00 is enforced by downward clamps and greedy refill.
"""
from __future__ import annotations
import os, sys, json, time, heapq, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import common157 as C


def build_matrices():
    z = np.load(C.WORK / 'sens157.npz')
    layers = [int(x) for x in z['layers'].tolist()]
    S1 = z['S_w1'].astype(np.float64); S2 = z['S_w2'].astype(np.float64)
    assert S1.shape == (28, 512) and S2.shape == (28, 512)
    S = np.concatenate([S1, S2], axis=1).reshape(-1)  # order: layer, direction w1/w2, expert
    assert S.size == C.EXPERT_MATRICES
    # fallback for zero-sensitivity rare experts
    good = S > 0
    fill = float(S[good].mean()) if good.any() else 1.0
    S = np.where(good, S, fill * 1e-3)
    return layers, S


def independent_alloc(S, rates, units):
    """Exact greedy unit allocation: top-`units` marginal gains across all step edges."""
    gains = []
    for s in range(len(rates) - 1):
        g = S * (C.NOISE[rates[s]] - C.NOISE[rates[s + 1]])
        gains.append(g)
    G = np.stack(gains, axis=1)  # [N, steps]
    # sort descending gain, deterministic index/step tie-break
    order = np.lexsort((np.tile(np.arange(G.shape[1]), G.shape[0]),
                        np.repeat(np.arange(G.shape[0]), G.shape[1]),
                        -G.reshape(-1)))
    take = np.zeros(G.shape[0] * G.shape[1], dtype=bool)
    take[order[:int(units)]] = True
    take = take.reshape(G.shape[0], G.shape[1])
    # prefix assertion (monotone gains)
    assert np.all(take[:, 1:] <= take[:, :-1]), 'marginal gain ordering violated'
    steps = take.sum(axis=1)
    rates_idx = steps
    boundary = float(G.reshape(-1)[order[int(units) - 1]]) if units > 0 else 0.0
    return rates_idx, boundary


def refill(S, rates, cur_idx, cap_idx, target_units):
    used = int(cur_idx.sum())
    heap = []
    for i in range(S.shape[0]):
        if cur_idx[i] < cap_idx[i]:
            s = int(cur_idx[i])
            gain = S[i] * (C.NOISE[rates[s]] - C.NOISE[rates[s + 1]])
            heapq.heappush(heap, (-gain, i, s))
    while used < target_units and heap:
        ng, i, s = heapq.heappop(heap)
        if cur_idx[i] != s:
            continue
        cur_idx[i] = s + 1; used += 1
        if cur_idx[i] < cap_idx[i]:
            s2 = int(cur_idx[i])
            gain = S[i] * (C.NOISE[rates[s2]] - C.NOISE[rates[s2 + 1]])
            heapq.heappush(heap, (-gain, i, s2))
    assert used == target_units, (used, target_units)
    return cur_idx


def price_to_idx(rates, price):
    return int(round((float(price) - rates[0]) / 0.5))


def cap_idx_for(rates, prices):
    """Max allowed index in `rates` with rate <= cap price."""
    out = np.zeros(prices.shape[0], dtype=np.int32)
    for j, r in enumerate(rates):
        out[prices >= r - 1e-9] = j
    return out


def main():
    t0 = time.time()
    out = C.RES / 'step1_alloc157.jsonl'
    if out.exists(): out.unlink()
    layers, S = build_matrices()
    print(f'[alloc157] matrices={S.size} layers={layers[:3]}...{layers[-2:]}', flush=True)
    allocs = {}
    # independent allocations
    for tier in C.TIERS:
        b = C.tier_unit_budget(tier)
        rates = C.TIER_RATES[tier]
        idx, boundary = independent_alloc(S, rates, b['extra_units'])
        prices = rates[0] + 0.5 * idx
        allocs[tier] = dict(idx=idx, prices=prices, boundary=boundary, budget=b, rates=rates)
        cnt = collections.Counter(prices.tolist())
        print(f'[alloc157] {tier} indep units={b["extra_units"]} counts={dict(sorted(cnt.items()))} '
              f'boundary_gain_per_byte={boundary / C.EXPERT_UNIT:.4e}', flush=True)
    # enforce monotonic prices downward: 2.50 <= 2.80 <= 3.00
    p250 = np.minimum(allocs['2.50']['prices'], allocs['2.80']['prices'])
    p280 = np.minimum(allocs['2.80']['prices'], allocs['3.00']['prices'])
    p300 = allocs['3.00']['prices'].copy()
    idx250 = np.rint((p250 - 2.0) / 0.5).astype(np.int32)
    idx280 = np.rint((p280 - 2.5) / 0.5).astype(np.int32)
    idx300 = np.rint((p300 - 2.5) / 0.5).astype(np.int32)
    # refill 2.80 under 3.00 caps first (its cap tightened by clamp)
    cap280 = cap_idx_for(C.TIER_RATES['2.80'], p300)
    assert np.all(idx280 <= cap280)
    idx280 = refill(S, C.TIER_RATES['2.80'], idx280, cap280, allocs['2.80']['budget']['extra_units'])
    p280 = 2.5 + 0.5 * idx280
    # refill 2.50 under updated 2.80 caps
    cap250 = cap_idx_for(C.TIER_RATES['2.50'], p280)
    assert np.all(idx250 <= cap250)
    idx250 = refill(S, C.TIER_RATES['2.50'], idx250, cap250, allocs['2.50']['budget']['extra_units'])
    p250 = 2.0 + 0.5 * idx250
    # check monotone
    assert np.all(p250 <= p280 + 1e-9) and np.all(p280 <= p300 + 1e-9), 'monotonicity violated'
    final_idx = {'2.50': idx250, '2.80': idx280, '3.00': idx300}
    final_prices = {'2.50': p250, '2.80': p280, '3.00': p300}
    for tier in C.TIERS:
        b = allocs[tier]['budget']; rates = C.TIER_RATES[tier]
        idx = final_idx[tier]; prices = final_prices[tier]
        counts = collections.Counter(prices.tolist())
        for r in counts:
            assert any(abs(r - x) < 1e-9 for x in rates), (tier, r, rates)
        exp_bytes = sum(C.WELQ_BYTES[r] for r in prices.tolist())
        total_text = b['fixed_nonlayer'] + b['raw_layer_bytes'] + b['dense_layer_bytes'] + exp_bytes
        slack = int(C.CEIL[tier]) - total_text
        assert 0 <= slack <= C.CEILING_SLACK_MAX, (tier, slack)
        pred_mse = float(np.sum(S * np.array([C.NOISE[r] for r in prices.tolist()])))
        # build per-layer arrays
        lay_out = {}
        pos = 0
        n_e = C.N_EXPERTS
        for L in layers:
            w1 = prices[pos:pos + n_e].tolist(); pos += n_e
            w2 = prices[pos:pos + n_e].tolist(); pos += n_e
            lay_out[str(L)] = dict(w1=w1, w2=w2)
        assert pos == prices.size
        rec_full = dict(kind='allocation157', tier=tier, rates=list(rates),
                        ceiling_text=int(C.CEIL[tier]), fixed_nonlayer=int(b['fixed_nonlayer']),
                        raw_layer_bytes=int(b['raw_layer_bytes']),
                        dense_layer_bytes=int(b['dense_layer_bytes']),
                        expert_bytes=int(exp_bytes), total_text_bytes=int(total_text),
                        slack_bytes=int(slack), extra_units=int(b['extra_units']),
                        rate_counts={f'{float(k):g}': int(v) for k, v in sorted(counts.items())},
                        predicted_mse=pred_mse, noise_curve={str(float(k)): v for k, v in C.NOISE.items()},
                        monotonic_subset=True,
                        boundary_gain_per_byte=float(allocs[tier]['boundary'] / C.EXPERT_UNIT),
                        layers=lay_out)
        p = C.WORK / f'allocation157_{tier}.json'
        p.write_text(json.dumps(rec_full, sort_keys=True))
        rec = {k: v for k, v in rec_full.items() if k != 'layers'}
        rec['authoritative_json'] = str(p); rec['wall_s'] = round(time.time() - t0, 2)
        C.append(out, rec)
        print(f'[alloc157] {tier} FINAL counts={rec["rate_counts"]} total={total_text} '
              f'slack={slack} pred_mse={pred_mse:.5e}', flush=True)
    print('ALLOC157 DONE wall', round(time.time() - t0, 2), flush=True)


if __name__ == '__main__':
    main()
