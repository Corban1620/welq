"""Candidate 1: no-Hadamard asinh-companded scalar quantiser (31 bits / 16 weights)."""

from __future__ import annotations

import math
import time

import torch

from . import common, harness as H

LEVELS4 = torch.tensor([-0.75, -0.25, 0.25, 0.75])
LEVELS2 = torch.tensor([-0.5, 0.5])
EDGES4 = torch.tensor([-0.5, 0.0, 0.5])


def warp(x: torch.Tensor, a: float) -> torch.Tensor:
    return torch.asinh(a * x) / math.asinh(a)


def unwarp(u: torch.Tensor, a: float) -> torch.Tensor:
    return torch.sinh(u * math.asinh(a)) / a


def quant_u(u: torch.Tensor) -> torch.Tensor:
    """31 bits per 16 values: one 1-bit symbol, fifteen 2-bit symbols."""
    g = u.reshape(-1, 16)
    q = torch.empty_like(g)
    q[:, 0] = LEVELS2[(g[:, 0] > 0).long()]
    q[:, 1:] = LEVELS4[torch.bucketize(g[:, 1:].contiguous(), EDGES4)]
    return q.reshape_as(u)


def tune_a(x: torch.Tensor) -> float:
    sample = x[:, ::8].reshape(-1)[:262144]
    best, best_mse = 1.0, float("inf")
    for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        q = unwarp(quant_u(warp(sample, a)), a)
        mse = float((q - sample).square().mean())
        if mse < best_mse:
            best, best_mse = a, mse
    return best


def run(case: H.Case) -> dict:
    t0 = time.perf_counter()
    su, sv, _ = common.per_channel_scales(case.W)
    x = case.W / su / sv
    a = tune_a(x)
    B = 16

    def quant_fn(rows):
        u = warp(rows, a)
        q = unwarp(quant_u(u), a)
        return q, 31 * (rows.numel() // 16)

    Wq, su, sv, index_bits, scale_bits = common.ldlq(case.W, case.H, quant_fn, block=B)
    Wq, su, sv = H.refit(case, Wq, su, sv)
    secs = time.perf_counter() - t0
    out = H.score(case, Wq)
    budget = H.Budget(case.W.numel(), index_bits, scale_bits, meta_bits=32)
    out.update({"seconds": secs, "budget": budget.as_dict(), "warp_a": a})
    return out
