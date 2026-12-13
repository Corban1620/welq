"""Candidate 2: 64D polar/butterfly source quantiser with polar-style bit allocation.

The Arikan-Hadamard butterfly F = [[1,1],[1,-1]]/sqrt(2) is orthogonal, so the
same G is used for encode and decode (pure add/subtract network, no Viterbi).
Bits are allocated across the 64 subchannels by a greedy water-filling rule,
127 bits per 64 weights = 1.984375 bpw payload.
"""

from __future__ import annotations

import time

import torch

from . import common, harness as H

N = 64
TOTAL_BITS = 127            # 127/64 = 1.984375 bpw


def butterfly(n: int = 6) -> torch.Tensor:
    F = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / 2 ** 0.5
    G = F
    for _ in range(n - 1):
        G = torch.kron(G, F)
    return G.contiguous()


def allocate_bits(sigma: torch.Tensor, total: int = TOTAL_BITS, cap: int = 5):
    b = torch.zeros(N, dtype=torch.int64)
    for _ in range(total):
        gain = sigma.square() / (4.0 ** b.float())
        gain[b >= cap] = -1
        i = int(gain.argmax())
        b[i] += 1
    return b


def make_levels(b: torch.Tensor, sigma: torch.Tensor):
    levels = []
    edges = []
    for i in range(N):
        bi = int(b[i])
        if bi == 0:
            levels.append(torch.zeros(1))
            edges.append(torch.tensor([]))
        else:
            m = 1 << bi
            lv = torch.arange(m, dtype=torch.float32) * 2 - m + 1   # odd integers
            levels.append(lv / m * sigma[i])
            edges.append(torch.arange(1, m, dtype=torch.float32) / m * sigma[i])
    return levels, edges


def run(case: H.Case) -> dict:
    t0 = time.perf_counter()
    G = butterfly()
    su, sv, _ = common.per_channel_scales(case.W)
    x = case.W / su / sv
    # Reliability (variance) of each subchannel, from a subsample of the matrix.
    xs = x[:, ::4]
    u = G @ xs[:64]
    sigma = (u.square().mean(dim=1) + 1e-8).sqrt()
    b = allocate_bits(sigma)
    levels, edges = make_levels(b, sigma)

    def quant_fn(rows):
        uu = G @ rows
        q = torch.zeros_like(uu)
        for i in range(N):
            if int(b[i]) > 0:
                q[i] = levels[i][torch.bucketize(uu[i], edges[i])]
        return G.T @ q, TOTAL_BITS * (rows.numel() // N)

    Wq, su, sv, index_bits, scale_bits = common.ldlq(case.W, case.H, quant_fn, block=N)
    Wq, su, sv = H.refit(case, Wq, su, sv)
    secs = time.perf_counter() - t0
    out = H.score(case, Wq)
    meta_bits = 32 * N + 8 * N  # 64 fp32 sigmas + 64 bit allocations
    budget = H.Budget(case.W.numel(), index_bits, scale_bits, meta_bits)
    out.update({"seconds": secs, "budget": budget.as_dict(),
                "bit_alloc": b.tolist(), "frozen": int((b == 0).sum())})
    return out
