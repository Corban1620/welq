"""ReLU^2-aware Stage-3 block-scale helpers (exp164 Cascade-3 repair).

Provides:
  * bounded post-ReLU^2 weighted alpha grid matching for up projections;
  * damped/clamped linear block least-squares with dead/low-condition guards.
All functions are pure torch math, safe for unit tests and CPU/GPU.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

ALPHAS = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)


@torch.no_grad()
def post_relu2_grid_errors(yq: torch.Tensor, yt: torch.Tensor, wch: torch.Tensor,
                           block: int = 128, alphas=ALPHAS):
    """Per-block weighted post-ReLU^2 error for each candidate output scale.

    yq, yt: [T, M] pre-activations; wch: [M] downstream channel weight (e.g. down
    column energy).  Returns (errs [G, nb] float64 CPU, M).  Only active channels
    (<M) are counted; zero padding is never mixed with active ReLU^2 channels.
    """
    T, M = int(yq.shape[0]), int(yq.shape[1])
    assert yt.shape == (T, M) and wch.numel() == M
    nb = (M + block - 1) // block
    errs = np.zeros((len(alphas), nb), dtype=np.float64)
    if T == 0:
        return errs, M
    pad = nb * block - M
    a = yq.float(); b = yt.float(); w = wch.float()
    if pad:
        a = F.pad(a, (0, pad)); b = F.pad(b, (0, pad)); w = F.pad(w, (0, pad))
    a = a.reshape(T, nb, block); w = w.reshape(1, nb, block)
    at = torch.relu(b).square().reshape(T, nb, block)
    for ai, al in enumerate(alphas):
        aq = torch.relu(float(al) * a).square()
        e = ((aq - at).square() * w).sum(dim=(0, 2))
        errs[ai] = e.double().cpu().numpy()
    return errs, M


def post_relu2_block_alpha(errs: np.ndarray, alphas=ALPHAS, damping: float = 0.5,
                           clamp: float = 0.15, min_rel_gain: float = 5e-4,
                           tiny: float = 1e-30):
    """Pick bounded damped alpha per block from precomputed grid errors."""
    acc = np.asarray(errs, dtype=np.float64)
    assert acc.ndim == 2 and acc.shape[0] == len(alphas)
    # ensure 1.0 present, else nearest
    if 1.0 in alphas:
        base_idx = list(alphas).index(1.0)
    else:
        base_idx = int(np.argmin(np.abs(np.asarray(alphas) - 1.0)))
    nb = acc.shape[1]
    out = np.ones(nb, dtype=np.float32)
    lo, hi = 1.0 - clamp, 1.0 + clamp
    base = acc[base_idx]
    best = np.argmin(acc, axis=0)
    for bi in range(nb):
        b0 = float(base[bi])
        if not np.isfinite(b0) or b0 <= tiny:
            continue
        raw = float(alphas[int(best[bi])])
        err = float(acc[int(best[bi]), bi])
        if not np.isfinite(err) or err >= b0 * (1.0 - min_rel_gain):
            continue
        al = 1.0 + float(damping) * (raw - 1.0)
        al = float(np.clip(al, lo, hi))
        if abs(al - 1.0) < 0.002:
            continue
        out[bi] = np.float32(al)
    return out


def linear_block_alpha(num: np.ndarray, den: np.ndarray, damping: float = 0.5,
                       clamp: float = 0.15, tiny_rel: float = 1e-4,
                       min_abs_change: float = 0.002):
    """Damped/clamped LS alpha for 128-row output blocks with dead-block guard."""
    num = np.asarray(num, dtype=np.float64); den = np.asarray(den, dtype=np.float64)
    assert num.shape == den.shape
    a = np.ones_like(num, dtype=np.float64)
    valid = den > 1e-30
    if np.any(valid):
        pos = den[valid]
        med = float(np.median(pos))
        floor = max(1e-30, med * float(tiny_rel))
        good = valid & (den >= floor)
        raw = np.ones_like(den)
        raw[good] = num[good] / den[good]
        lo, hi = 1.0 - clamp, 1.0 + clamp
        raw = np.clip(raw, lo, hi)
        raw = 1.0 + float(damping) * (raw - 1.0)
        raw = np.where(np.abs(raw - 1.0) < min_abs_change, 1.0, raw)
        a[good] = raw[good]
    return a.astype(np.float32)
