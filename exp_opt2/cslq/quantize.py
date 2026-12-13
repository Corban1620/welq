"""
Conversion-side quantization used by CSLQ (offline reference + EXL3 patch core).

The pipeline mirrors EXL3's own quantize_exl3 for the parts we keep:

  regularise -> block-LDL error feedback -> 16x16 tile VQ -> fp16 scales

Only the VQ core changes (E8P closed-form lattice instead of the Viterbi
trellis).  The global KL sensitivity is injected at the same place EXL3 already
accepts ``out_sensitivity``: it reshapes the per-output-channel fp16 scales so
bits are spent where the final answer actually moves.

This module is pure PyTorch and runs on CPU, so quality can be measured from
already-captured Hessians while a stock conversion occupies the GPU.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from . import e8p

__all__ = [
    "hadamard", "preapply_had", "block_rms", "sensitivity_out_scales",
    "regularize", "block_ldl", "ldlq_lattice", "quantize_weight",
    "h_weighted_error", "scalar_quantize", "SQNR",
]


@lru_cache(maxsize=None)
def hadamard(n: int) -> torch.Tensor:
    """Normalised Sylvester Hadamard matrix of size n (power of two)."""
    assert n and (n & (n - 1)) == 0, "Sylvester Hadamard needs a power of two"
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
    return h / n ** 0.5


def preapply_had(x: torch.Tensor, dim: int, block: int = 128) -> torch.Tensor:
    """In-place-equivalent blockwise Hadamard along ``dim``."""
    H = hadamard(block).to(x.device, dtype=x.dtype)
    if dim == 0:
        xr = x.reshape(x.shape[0] // block, block, x.shape[1])
        out = torch.einsum("bj,mjc->mbc", H, xr)
    else:
        xr = x.reshape(x.shape[0], x.shape[1] // block, block)
        out = torch.einsum("bj,kmj->kmb", H, xr)
    return out.reshape_as(x)


def block_rms(x: torch.Tensor, dim: int, blocksize: int = 32) -> torch.Tensor:
    n = x.shape[dim]
    chunks = torch.split(x, blocksize, dim=dim)
    sq = torch.stack([c.square().sum(dim=dim, keepdim=True) for c in chunks], dim=0).sum(0)
    return (sq / n).sqrt()


def sensitivity_out_scales(scale: torch.Tensor, sensitivity: torch.Tensor,
                           floor: float = 0.02) -> torch.Tensor:
    """EXL3's optimal scale for per-channel sensitivity: t ~ (sigma^2 / s)^1/4."""
    sigma = scale.flatten().double()
    s = sensitivity.flatten().to(sigma.device).double().clamp_min_(0)
    if s.shape[0] != sigma.shape[0] or not torch.isfinite(s).all() or s.mean() <= 0:
        return scale
    s = s / s.mean() + floor
    t = (sigma.square() / s).pow(0.25)
    return (t / t.mean()).to(scale.dtype).view_as(scale)


@torch.no_grad()
def regularize(weight: torch.Tensor, sensitivity: torch.Tensor | None = None,
               apply_out_scales: bool = True, drift: float = 1.018) -> tuple:
    """Fold per-channel scales, random-sign-free Hadamards and the lattice scale.

    Returns (weight_r, su, sv, g_scale).  The reconstruction is
    ``weight ~= Had_l(Had_r(weight / sv) / su) * g_scale ...`` with the fp16
    scales stored exactly as in EXL3 (free at inference).
    """
    x = weight.float()
    # Output (row / channel) scales
    sv = torch.ones((1, x.shape[1]), dtype=torch.float)
    if apply_out_scales:
        o = block_rms(x, dim=0)
        o = (o / o.mean()).clamp_min(1e-6)
        if sensitivity is not None:
            o = sensitivity_out_scales(o, sensitivity)
        sv = o
        x = x / sv
    x = preapply_had(x, dim=1)

    # Input scales
    su = block_rms(x, dim=1).clamp_min(1e-6)
    x = x / su
    x = preapply_had(x, dim=0)

    g = e8p.e8p_g_scale(x, drift)
    x = x / g
    return x.contiguous(), su, sv, g


@torch.no_grad()
def rotate_hessian(H: torch.Tensor, su: torch.Tensor) -> torch.Tensor:
    """Hessian in the regularised domain: P diag(su) H diag(su) P^T."""
    s = su.reshape(-1).float()
    Hs = H.float() * s.unsqueeze(0) * s.unsqueeze(1)
    return preapply_had(preapply_had(Hs, dim=0), dim=1)


@torch.no_grad()
def block_ldl(H: torch.Tensor, b: int = 16) -> torch.Tensor:
    """Block LDL factor L with identity diagonal blocks (EXL3 block_ldl)."""
    n = H.shape[0]
    assert n % b == 0
    m = n // b
    L = torch.linalg.cholesky(H)
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    DL = torch.linalg.inv(DL)
    L = L.view(n, m, b)
    for i in range(m):
        L[:, i, :] = L[:, i, :] @ DL[i]
    L = L.reshape(n, n).contiguous()
    LB = L.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m)
    LB[dr, dr] = torch.eye(b, dtype=L.dtype, device=L.device)
    return L


@torch.no_grad()
def ldlq_lattice(weight_r: torch.Tensor, L: torch.Tensor,
                 code: str = "e8p", use_feedback: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-LDLQ rounding of a regularised matrix with an 8D lattice code.

    weight_r: (k, n) normalised weights.  L: block-LDL of the input Hessian.
    Returns (weight_q, indices) where indices has shape (k//16, n//16, 256).
    """
    k, n = weight_r.shape
    assert k % 16 == 0 and n % 16 == 0
    q = torch.zeros_like(weight_r)
    idx_out = torch.zeros((k // 16, n // 16, 256), dtype=torch.int16)
    tiles_n = n // 16
    for bi in range(k // 16 - 1, -1, -1):
        i0 = bi * 16
        rows = weight_r[i0:i0 + 16]
        if use_feedback and i0 + 16 < k:
            err = weight_r[i0 + 16:] - q[i0 + 16:]
            rows = rows + L[i0 + 16:, i0:i0 + 16].T @ err
        # (16, n) -> (tiles_n, 16, 16) -> (tiles_n, 256) in tile-major order
        tiles = rows.reshape(16, tiles_n, 16).permute(1, 0, 2).reshape(tiles_n, 256)
        if code == "e8p":
            qt, ei = e8p.quantize_tiles_e8p(tiles)
        elif code == "scalar2":
            qt, ei = scalar_quantize(tiles)
        else:
            raise ValueError(code)
        qt = qt.reshape(tiles_n, 16, 16).permute(1, 0, 2).reshape(16, n)
        q[i0:i0 + 16] = qt
        idx_out[bi] = ei
    return q, idx_out


@torch.no_grad()
def scalar_quantize(x: torch.Tensor, levels: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal uniform 2-bit scalar quantiser (comparison baseline)."""
    # Lloyd-Max levels for N(0,1) at 2 bits, scaled to the E8P operating RMS.
    cent = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104], dtype=x.dtype) * (e8p.E8P_RMS)
    edge = torch.tensor([-0.9816, 0.0, 0.9816], dtype=x.dtype) * (e8p.E8P_RMS)
    i = torch.bucketize(x.contiguous(), edge).clamp_(0, levels - 1)
    return cent[i], i.to(torch.int16)


@torch.no_grad()
def quantize_weight(W: torch.Tensor, H: torch.Tensor, code: str = "e8p",
                    sensitivity: torch.Tensor | None = None,
                    use_feedback: bool = True, use_scales: bool = True,
                    h_diag_only: bool = False, refit: bool = False) -> dict:
    """End-to-end offline quantisation of one weight matrix.

    W: (in, out) float; H: (in, in) input Hessian from captured activations.
    Returns a dict with W_q and several quality/accounting metrics.
    """
    if h_diag_only:
        H_use = torch.diag(H.diag())
    else:
        H_use = H
    Wr, su, sv, g = regularize(W, sensitivity=sensitivity, apply_out_scales=use_scales)
    Hq = rotate_hessian(H_use, su)
    # Calibration covers far fewer rows than input channels, so the empirical
    # Hessian is rank-deficient.  EXL3 damps it with sigma_reg * mean(diag).
    damp = 0.025 * Hq.diag().mean()
    Hq = Hq + torch.eye(Hq.shape[0]) * damp
    L = block_ldl(Hq)
    q, idx = ldlq_lattice(Wr, L, code=code, use_feedback=use_feedback)
    # Back to the original basis (the fp16 scales are stored, not re-quantised)
    x = preapply_had(q, dim=0)
    x = x * su
    x = preapply_had(x, dim=1) * sv
    if refit:
        H_damped = H_use + torch.eye(H_use.shape[0]) * 0.025 * H_use.diag().mean()
        x, su, sv = refit_scales(W, x, H_damped, su, sv, damping=0.025)
    E = x - W.float()
    num = h_weighted_error(E, H)
    den = h_weighted_error(W.float(), H)
    proxy = num / max(den, 1e-12)
    # The metric the global target actually optimises: per-output-channel
    # squared error weighted by how much that channel moves the final output.
    if sensitivity is not None:
        target_proxy = weighted_proxy(E, W.float(), H, sensitivity)
    else:
        target_proxy = None
    return {
        "W_q": x, "idx": idx, "su": su, "sv": sv, "g_scale": g,
        "proxy": proxy, "sqnr": SQNR(proxy),
        "target_proxy": target_proxy,
        "mse": float(E.square().mean()),
        "num": num, "den": den,
        "idx_bytes_per_weight": 2.0,
    }


@torch.no_grad()
def h_weighted_error(E: torch.Tensor, H: torch.Tensor, chunk: int = 512) -> float:
    """tr(E H E^T) computed in row chunks (no full k*k intermediate)."""
    num = 0.0
    for s in range(0, E.shape[1], chunk):
        Ec = E[:, s:s + chunk]
        num += (Ec * (H @ Ec)).sum().item()
    return num


@torch.no_grad()
def refit_scales(weight: torch.Tensor, weight_q: torch.Tensor, H: torch.Tensor,
                 su: torch.Tensor, sv: torch.Tensor, rounds: int = 2,
                 chunk: int = 4096, damping: float = 0.0) -> tuple:
    """EXL3's free post-quant scale refit, in the Hessian metric.

    Same closed-form updates as exllamav3's ``refit_scales``: per output channel
    c_n = (q_n^T H w_n)/(q_n^T H q_n), per input row solve ((Q Q^T) o H) r =
    rowsum(Q o (H W)).  Holds the quantised indices fixed; only the stored fp16
    scales change, so it is free at inference.
    """
    Wq = weight_q.float().clone()
    k, n = Wq.shape
    su = su.float().view(k, 1).clone()
    sv = sv.float().view(1, n).clone()
    H = H.float()
    if damping > 0:
        off = damping * H.diagonal().mean()
        H_err = H.clone()
        H_err.diagonal().sub_(off)
    else:
        H_err = H

    for _ in range(rounds):
        num = torch.zeros(n)
        den = torch.zeros(n)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            wc, qc = weight[:, a:b].float(), Wq[:, a:b]
            num[a:b] = (qc * (H @ wc)).sum(0)
            den[a:b] = (qc * (H @ qc)).sum(0)
        c = torch.where(den > 1e-30, num / den.clamp_min(1e-30), torch.ones_like(num))
        Wq *= c.view(1, n)
        sv *= c.view(1, n)

        A = (Wq @ Wq.T) * H
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        b_vec = torch.zeros(k)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            b_vec += (Wq[:, a:b] * (H @ weight[:, a:b].float())).sum(1)
        r = torch.linalg.solve(A, b_vec)
        r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
        Wq *= r.view(k, 1)
        su *= r.view(k, 1)
    return Wq, su, sv


@torch.no_grad()
def weighted_proxy(E: torch.Tensor, W: torch.Tensor, H: torch.Tensor,
                   sensitivity: torch.Tensor, chunk: int = 512) -> float:
    """tr(E H E^T diag(s)) / tr(W H W^T diag(s)).

    The diagonal of E H E^T is the output-channel error energy under the
    calibration input distribution; multiplying by the global KL sensitivity
    turns it into the quantity the final answer actually cares about.
    """
    s = sensitivity.float().reshape(-1).to(E.device)
    num = den = 0.0
    for c in range(0, E.shape[1], chunk):
        Ec, Wc = E[:, c:c + chunk], W[:, c:c + chunk]
        sc = s[c:c + chunk].unsqueeze(0)
        num += ((Ec * (H @ Ec)) * sc).sum().item()
        den += ((Wc * (H @ Wc)) * sc).sum().item()
    return num / max(den, 1e-12)


def SQNR(proxy_error: float) -> float:
    """Proxy error is normalised by ||W||_H^2 in quantize_weight."""
    return -10.0 * torch.tensor(proxy_error).log10().item() if proxy_error > 0 else float("inf")
