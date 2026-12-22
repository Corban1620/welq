"""Rate allocator for WELQ QUANTIZER V2.

* proxy_sensitivity (fast): cheap diagonal-H sensitivity proxy.
* lagrangian_mse (hq/ultra): true H-weighted output MSE energy combined with a
  calibrated codec noise curve, solved by a global Lagrangian multiplier over
  smooth rates with a cold floor, exact per-layer byte ceilings and <=2 MB slack.
"""
from __future__ import annotations
import math
from typing import Dict, Iterable, List, Sequence, Tuple
import torch

RATES = (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0)


def matrix_stored_bytes(M: int, N: int, bpw: float) -> int:
    """Exact packed payload + fp16 su/sv + fp32 Delta bytes for one matrix."""
    num = int(M) * int(N) * float(bpw) / 8.0
    assert abs(num - round(num)) < 1e-6, (M, N, bpw, num)
    return int(round(num)) + 2 * (int(M) + int(N)) + 4


def allowed_rates(block_mode: str = 'col256') -> Tuple[float, ...]:
    # Both locked Col256 and Col128 kernels support 2.0..4.0 (2.25/2.75 fractional).
    return RATES


def proxy_sensitivity(W: torch.Tensor, H: torch.Tensor) -> float:
    """Cheap isotropic sensitivity proxy: ||W||_F^2 * mean(diag(H)) / sqrt(M).

    Avoids the full H-weighted quadratic form; used only by the fast preset.
    """
    w2 = float(W.detach().float().square().mean().item())
    hd = float(H.detach().float().diagonal().mean().item())
    return max(w2 * hd, 1e-30)


def true_mse_energy(W: torch.Tensor, H: torch.Tensor) -> float:
    """H-weighted true expected quantization MSE for isotropic WELQ error.

    For rotated trellis quantization the post-Hadamard error is approximately
    isotropic with variance mean(W^2) * rel_noise (the calibrated noise curve).
    For input covariance H, the expected squared output error per output row is
    mean(W^2) * tr(H) * rel_noise.  This is the matrix sensitivity S used by the
    true-MSE Lagrangian allocator (units: output energy per matrix element).
    """
    Wf = W.detach().float()
    Hf = H.detach().float()
    w2 = float(Wf.square().mean().item())
    trh = float(torch.trace(Hf).item())
    return max(w2 * trh, 1e-30)


def default_noise_curve() -> Dict[float, float]:
    """Relative squared-MSE noise curve for WELQ trellis (monotone decreasing).

    Calibrated by scripts/step0_alloc144.py from actual quantizer probes and
    passed explicitly to allocate_model(); this fallback is monotone and only
    used by unit tests.
    """
    return {2.0: 0.120, 2.25: 0.085, 2.5: 0.060, 2.75: 0.043,
            3.0: 0.031, 3.5: 0.018, 4.0: 0.011}


def _rate_noise(rates: Sequence[float], noise_curve: Dict[float, float]) -> List[float]:
    out = []
    for r in rates:
        key = round(float(r), 2)
        if key in noise_curve:
            out.append(float(noise_curve[key]))
        else:
            # log-interpolate in relative distortion
            ks = sorted(float(k) for k in noise_curve)
            if key <= ks[0]: out.append(float(noise_curve[ks[0]]))
            elif key >= ks[-1]: out.append(float(noise_curve[ks[-1]]))
            else:
                lo = max(k for k in ks if k < key); hi = min(k for k in ks if k > key)
                t = (key - lo) / (hi - lo)
                out.append(float(noise_curve[lo]) * (float(noise_curve[hi]) / float(noise_curve[lo])) ** t)
    return out


def allocate_layer(matrices: List[dict], ceiling: int, target_bpw: float = 2.25,
                   cold_floor_bpw: float = 2.0, allocator: str = 'lagrangian_mse',
                   noise_curve: Dict[float, float] | None = None,
                   cold_frac: float = 0.25, lambda_: float | None = None):
    """Allocate rates for one layer under exact ceiling.

    Each matrix dict needs: layer, name, M, N, sensitivity, true_mse.
    Returns (assignments, info).
    """
    rates = allowed_rates()
    assert all(r >= cold_floor_bpw - 1e-9 for r in rates)
    noise_curve = noise_curve or default_noise_curve()
    noise = _rate_noise(rates, noise_curve)
    n = len(matrices)
    S = [float(m.get('true_mse', m['sensitivity'])) if allocator == 'lagrangian_mse'
         else float(m['sensitivity']) for m in matrices]
    # cold membership: bottom cold_frac by sensitivity
    order = sorted(range(n), key=lambda i: (S[i], i))
    n_cold = max(1, int(math.ceil(cold_frac * n)))
    cold = set(order[:n_cold])
    B = [[matrix_stored_bytes(m['M'], m['N'], r) for r in rates] for m in matrices]

    def floor_idx(i):
        # cold matrices may drop down to cold_floor_bpw; warm matrices stay >= target
        lo = cold_floor_bpw if i in cold else target_bpw
        for j, r in enumerate(rates):
            if r >= lo - 1e-9: return j
        return len(rates) - 1

    floors = [floor_idx(i) for i in range(n)]

    def choose(lam):
        ch = []
        for i in range(n):
            best = None
            for j in range(floors[i], len(rates)):
                score = S[i] * noise[j] + lam * B[i][j]
                if best is None or score < best[0] - 1e-30:
                    best = (score, j)
            ch.append(best[1])
        return ch

    # find lambda (cost per byte) giving total bytes just <= ceiling
    if lambda_ is None:
        lo, hi = 1e-30, 1e6
        # scale lambda to SHE * noise / byte
        base = max(S) * max(noise) / max(1, max(B[0]))
        lo = 0.0; hi = max(base * 1e6, 1e-6)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            ch = choose(mid)
            tot = sum(B[i][ch[i]] for i in range(n))
            if tot > ceiling: lo = mid
            else: hi = mid
        lam = hi
    else:
        lam = float(lambda_)
    choice = choose(lam)
    tot = sum(B[i][choice[i]] for i in range(n))
    if tot > ceiling:
        # fall back to floors, then greedy upgrade
        choice = list(floors)
        tot = sum(B[i][choice[i]] for i in range(n))
        if tot > ceiling:
            raise ValueError(f'allocation floors exceed ceiling: {tot} > {ceiling}')

    # greedy spend residual budget on best marginal true-MSE reduction per byte
    def gain_per_byte(i, j0, j1):
        extra = B[i][j1] - B[i][j0]
        gain = S[i] * (noise[j0] - noise[j1])
        if extra <= 0:
            return -1.0
        return gain / extra if gain > 0 else -1.0

    while True:
        resid = ceiling - tot
        best = None
        for i in range(n):
            for j in range(choice[i] + 1, len(rates)):
                extra = B[i][j] - B[i][choice[i]]
                if extra <= resid:
                    gpb = gain_per_byte(i, choice[i], j)
                    if gpb > 0 and (best is None or gpb > best[0]):
                        best = (gpb, i, j, extra)
        if best is None:
            break
        _, i, j, extra = best
        choice[i] = j; tot += extra
    # if still slack allows a non-positive-gain upgrade and slack large, don't care
    predicted_mse = sum(S[i] * noise[choice[i]] for i in range(n))
    out = []
    for i, m in enumerate(matrices):
        j = choice[i]
        out.append(dict(m, rate=float(rates[j]), bytes=int(B[i][j]),
                        relative_noise=float(noise[j]),
                        predicted_mse=float(S[i] * noise[j]),
                        cold=bool(i in cold)))
    info = dict(ceiling_bytes=int(ceiling), used_bytes=int(tot),
                slack_bytes=int(ceiling - tot), lambda_=float(lam),
                cold_count=int(n_cold), rates=rates,
                allocator=allocator, predicted_mse=float(predicted_mse),
                cold_floor_bpw=float(cold_floor_bpw))
    return out, info


def allocate_model(matrices_by_layer: Dict[int, List[dict]], ceilings: Dict[int, int],
                   target_bpw: float = 2.25, cold_floor_bpw: float = 2.0,
                   allocator: str = 'lagrangian_mse', noise_curve: Dict[float, float] | None = None,
                   cold_frac: float = 0.25, max_slack_bytes: int = 2_000_000):
    """Global Lagrangian pass + exact per-layer ceiling enforcement and slack fill."""
    noise_curve = noise_curve or default_noise_curve()
    rates = allowed_rates()
    noise = _rate_noise(rates, noise_curve)
    # flatten
    flat = []
    layer_idx = []
    for L in sorted(matrices_by_layer):
        for m in matrices_by_layer[L]:
            flat.append(dict(m, layer=L))
            layer_idx.append(L)
    n = len(flat)
    S = [float(m.get('true_mse', m['sensitivity'])) if allocator == 'lagrangian_mse'
         else float(m['sensitivity']) for m in flat]
    # Cold-floor membership is chosen per layer (bottom ceil(frac*n_layer), minimum 2)
    # so every layer can pay the tiny fp16 su/sv scale overhead while staying <= ceiling.
    per_layer_idx = {}
    for i, L in enumerate(layer_idx):
        per_layer_idx.setdefault(L, []).append(i)
    cold = set()
    for L, idxs in per_layer_idx.items():
        kc = max(2, int(math.ceil(cold_frac * len(idxs))))
        kc = min(kc, len(idxs))
        cold.update(sorted(idxs, key=lambda i: (S[i], i))[:kc])
    n_cold = len(cold)
    B = [[matrix_stored_bytes(m['M'], m['N'], r) for r in rates] for m in flat]

    def lo_idx(i):
        lo = cold_floor_bpw if i in cold else target_bpw
        for j, r in enumerate(rates):
            if r >= lo - 1e-9: return j
        return len(rates) - 1
    floors = [lo_idx(i) for i in range(n)]

    def choose(lam):
        ch = []
        for i in range(n):
            best_j = floors[i]; best_v = S[i] * noise[best_j] + lam * B[i][best_j]
            for j in range(floors[i] + 1, len(rates)):
                v = S[i] * noise[j] + lam * B[i][j]
                if v < best_v - 1e-30:
                    best_v = v; best_j = j
            ch.append(best_j)
        return ch

    total_budget = int(sum(ceilings[L] for L in sorted(ceilings)))
    # global lambda on total budget
    tot0 = sum(B[i][floors[i]] for i in range(n))
    hi = max(max(S) * max(noise) / max(1, min(B[i][floors[i]] for i in range(n))), 1e-12) * 1e6
    lo = 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        ch = choose(mid)
        tot = sum(B[i][ch[i]] for i in range(n))
        if tot > total_budget: lo = mid
        else: hi = mid
    lam = hi
    choice = choose(lam)
    # enforce per-layer ceilings
    per_layer = per_layer_idx
    for L, idxs in per_layer.items():
        cap = int(ceilings[L])
        tot = sum(B[i][choice[i]] for i in idxs)
        while tot > cap:
            # downgrade the matrix with smallest loss per byte saved
            best = None
            for i in idxs:
                cur = choice[i]
                if cur <= floors[i]: continue
                nxt = cur - 1
                saved = B[i][cur] - B[i][nxt]
                loss = S[i] * (noise[nxt] - noise[cur])
                if saved > 0:
                    score = loss / saved
                    if best is None or score < best[0]:
                        best = (score, i, saved)
            if best is None:
                raise ValueError(f'layer {L}: cannot enforce ceiling {cap}')
            _, i, saved = best
            choice[i] -= 1; tot -= saved
    # greedy fill each layer slack with best marginal gain/byte upgrades
    for L, idxs in per_layer.items():
        cap = int(ceilings[L])
        tot = sum(B[i][choice[i]] for i in idxs)
        while True:
            resid = cap - tot
            best = None
            for i in idxs:
                for j in range(choice[i] + 1, len(rates)):
                    extra = B[i][j] - B[i][choice[i]]
                    if extra <= resid:
                        gain = S[i] * (noise[choice[i]] - noise[j])
                        if gain > 0:
                            gpb = gain / extra
                            if best is None or gpb > best[0]:
                                best = (gpb, i, j, extra)
            if best is None:
                break
            _, i, j, extra = best
            choice[i] = j; tot += extra
    # build result
    assigned = {}; layer_info = {}
    for L, idxs in per_layer.items():
        out = []
        for i in idxs:
            j = choice[i]
            out.append(dict(flat[i], rate=float(rates[j]), bytes=int(B[i][j]),
                            relative_noise=float(noise[j]),
                            predicted_mse=float(S[i] * noise[j]),
                            cold=bool(i in cold)))
        assigned[L] = out
        used = sum(x['bytes'] for x in out)
        layer_info[L] = dict(ceiling_bytes=int(ceilings[L]), used_bytes=int(used),
                             slack_bytes=int(ceilings[L] - used),
                             max_slack_bytes=int(max_slack_bytes),
                             slack_ok=bool(ceilings[L] - used <= max_slack_bytes),
                             predicted_mse=float(sum(x['predicted_mse'] for x in out)),
                             rate_counts={str(r): sum(1 for x in out if abs(x['rate'] - r) < 1e-9) for r in rates})
    info = dict(allocator=allocator, lambda_=float(lam), cold_count=int(n_cold),
                cold_floor_bpw=float(cold_floor_bpw), target_bpw=float(target_bpw),
                total_bytes=int(sum(v['used_bytes'] for v in layer_info.values())),
                total_ceiling=int(total_budget),
                total_slack=int(total_budget - sum(v['used_bytes'] for v in layer_info.values())),
                max_layer_slack=int(max(v['slack_bytes'] for v in layer_info.values())),
                all_layer_ceilings_ok=bool(all(v['used_bytes'] <= v['ceiling_bytes'] for v in layer_info.values())),
                all_slack_le_2mb=bool(all(v['slack_bytes'] <= max_slack_bytes for v in layer_info.values())),
                layers={str(k): v for k, v in layer_info.items()})
    return assigned, info
