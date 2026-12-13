"""Candidate 3: Golay/Construction-A Leech quantiser, 47 bits per 24 weights.

Leech lattice (scaled): points z/sqrt(8) with z in Z^24, z mod 2 in the extended
Golay code [24,12,8] and sum(z_i) == 0 mod 4. Encoding rounds to a bounded
2-bit coordinate alphabet, corrects the parity syndrome with a bounded-distance
Golay decoder (weight <= 4, no giant table), then fixes the mod-4 coset.
The receiver needs only the 47-bit payload plus fixed parity rules.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import torch

from . import common, harness as H

POLY = [1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]   # Golay [23,12,7] generator polynomial
M = 1 << 12
BITS_PER_TILE = 47


def gf2_rref(mat: np.ndarray):
    mat = mat.copy() % 2
    rows, cols = mat.shape
    piv = []
    r = 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if mat[i, c]), None)
        if p is None:
            continue
        mat[[r, p]] = mat[[p, r]]
        for i in range(rows):
            if i != r and mat[i, c]:
                mat[i] ^= mat[r]
        piv.append(c)
        r += 1
        if r == rows:
            break
    return mat, piv


def golay():
    rows = []
    for i in range(12):
        row = [0] * 23
        for d, c in enumerate(POLY):
            if c:
                row[i + d] ^= 1
        rows.append(row)
    g = np.array(rows, dtype=np.uint8)
    G = np.concatenate([g, g.sum(1, keepdims=True) % 2], axis=1)
    R, piv = gf2_rref(G.astype(np.int64))
    assert len(piv) == 12 and np.all(R[:, :12] == np.eye(12, dtype=np.int64))
    P = R[:, 12:].astype(np.uint8)
    Hp = np.concatenate([P.T % 2, np.eye(12, dtype=np.uint8)], axis=1)
    assert not np.any((Hp @ G.T) % 2)
    return G, Hp.astype(np.uint8)


def syndrome_table(Hp: np.ndarray) -> np.ndarray:
    """For every 12-bit syndrome, the minimum-weight 24-bit error pattern."""
    table = np.full((M, 24), 255, dtype=np.uint8)
    table[0] = 0
    powers = (1 << np.arange(12)).astype(np.int64)
    for w in (1, 2, 3, 4):
        for comb in itertools.combinations(range(24), w):
            e = np.zeros(24, dtype=np.uint8)
            e[list(comb)] = 1
            s = int((Hp @ e) % 2 @ powers)
            if table[s, 0] == 255:
                table[s] = e
    assert np.all(table[:, 0] != 255), "syndrome table incomplete"
    return table


def tune_step(x: torch.Tensor) -> float:
    sample = x[:, ::8].reshape(-1)[:262144]
    best, best_mse = 1.0, float("inf")
    for step in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4):
        z = torch.clamp(torch.round(sample / step + 1.5), 0, 3)
        q = (z - 1.5) * step
        mse = float((q - sample).square().mean())
        if mse < best_mse:
            best, best_mse = step, mse
    return best


def run(case: H.Case) -> dict:
    t0 = time.perf_counter()
    G, Hp = golay()
    table = torch.from_numpy(syndrome_table(Hp))
    powers = torch.tensor([1 << i for i in range(12)], dtype=torch.int64)
    Ht = torch.from_numpy(Hp.astype(np.int64))

    # block-LDLQ needs a multiple of 24 rows; pad with dead rows and crop later.
    pad = (-case.k) % 24
    Wp = torch.nn.functional.pad(case.W, (0, 0, 0, pad))
    Hp = torch.nn.functional.pad(case.H, (0, pad, 0, pad))
    Hp[-pad:, -pad:] = torch.eye(pad) * case.H.diag().mean() if pad else Hp[-pad:, -pad:]
    su, sv, _ = common.per_channel_scales(Wp)
    x = Wp / su / sv
    step = tune_step(x)

    def quant_fn(rows):
        # rows: (24, n) -> n independent 24-vectors
        v = rows.T.contiguous()                       # (n, 24)
        z = torch.clamp(torch.round(v / step + 1.5), 0, 3).to(torch.int64)
        p = (z & 1).to(torch.int64)
        s = (p @ Ht.T) % 2
        sidx = (s * powers).sum(dim=1)
        e = table[sidx].to(torch.int64)               # (n, 24) bits
        z = z ^ e
        r = z.sum(dim=1) % 4
        # Fix the mod-4 coset at the coordinate with the largest residual.
        resid = (v / step + 1.5 - z.float()).abs()
        j = resid.argmax(dim=1)
        z[torch.arange(z.shape[0]), j] = torch.clamp(z[torch.arange(z.shape[0]), j] - r, 0, 3)
        q = ((z.float() - 1.5) * step).T.contiguous()
        return q, BITS_PER_TILE * (rows.numel() // 24)

    Wq, su, sv, index_bits, scale_bits = common.ldlq(Wp, Hp, quant_fn, block=24)
    if pad:
        index_bits -= pad * case.n * BITS_PER_TILE // 24   # dead rows are not stored
        Wq, su = Wq[:case.k], su[:case.k]
    Wq, su, sv = H.refit(case, Wq, su, sv)
    secs = time.perf_counter() - t0
    out = H.score(case, Wq)
    budget = H.Budget(case.W.numel(), index_bits, scale_bits, meta_bits=32)
    out.update({"seconds": secs, "budget": budget.as_dict(), "step": step})
    return out
