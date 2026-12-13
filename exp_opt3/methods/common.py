"""Shared block-LDLQ feedback loop for the exp_opt3 candidates."""

from __future__ import annotations

import torch

from . import harness as H


@torch.no_grad()
def per_channel_scales(W: torch.Tensor, kind: str = "fp16"):
    """Return (su (k,1), sv (1,n), scale_bits)."""
    k, n = W.shape
    sv = H.Q.block_rms(W, dim=0).clamp_min(1e-8)
    x = W / sv
    su = H.Q.block_rms(x, dim=1).clamp_min(1e-8).reshape(k, 1)
    bits = H.per_channel_fp16(k, n) if kind == "fp16" else 8 * (k + n)
    return su, sv, bits


@torch.no_grad()
def scaled_hessian(Hmat: torch.Tensor, su: torch.Tensor, damping: float = 0.025):
    s = su.reshape(-1)
    Hs = Hmat * s.unsqueeze(0) * s.unsqueeze(1)
    return H.damped_hessian(Hs, damping)


@torch.no_grad()
def ldlq(W: torch.Tensor, Hmat: torch.Tensor, quant_fn, block: int = 16,
         damping: float = 0.025):
    """Feedback in the original basis: same LDL recursion as EXL3, custom VQ.

    quant_fn(rows) -> (quantised_rows, payload_bits) where rows has shape (block, n).
    """
    k, n = W.shape
    su, sv, scale_bits = per_channel_scales(W)
    x = W / su / sv
    L = H.block_ldl(scaled_hessian(Hmat, su, damping), block)
    q = torch.zeros_like(x)
    bits = 0
    for i0 in range(k // block - 1, -1, -1):
        rows = x[i0 * block:(i0 + 1) * block]
        if i0 + 1 < k // block:
            err = x[(i0 + 1) * block:] - q[(i0 + 1) * block:]
            rows = rows + L[(i0 + 1) * block:, i0 * block:(i0 + 1) * block].T @ err
        qt, b = quant_fn(rows.contiguous())
        q[i0 * block:(i0 + 1) * block] = qt
        bits += b
    Wq = q * su * sv
    return Wq, su, sv, bits, scale_bits
