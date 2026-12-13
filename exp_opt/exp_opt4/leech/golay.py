"""Extended binary Golay code G24 and bounded-distance syndrome decoding.

Generator: cyclic [23,12,7] code with g(x)=x^11+x^10+x^6+x^5+x^4+x^2+1,
extended by an overall parity bit. Verified weight enumerator:
1 + 759 y^8 + 2576 y^12 + 759 y^16 + y^24.
"""
from __future__ import annotations
import itertools
import torch

POLY = [1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]


def _gf2_rref(mat):
    a = mat.copy() % 2
    rows, cols = a.shape
    piv, r = [], 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if a[i, c]), None)
        if p is None:
            continue
        a[[r, p]] = a[[p, r]]
        for i in range(rows):
            if i != r and a[i, c]:
                a[i] ^= a[r]
        piv.append(c); r += 1
        if r == rows: break
    return a, piv


def build():
    rows = []
    for i in range(12):
        row = [0] * 23
        for d, c in enumerate(POLY):
            if c: row[i + d] ^= 1
        rows.append(row)
    g = __import__("numpy").array(rows, dtype=int)
    G = __import__("numpy").concatenate([g, g.sum(1, keepdims=True) % 2], axis=1)
    R, piv = _gf2_rref(G.copy())
    assert len(piv) == 12 and (R[:, :12] == __import__("numpy").eye(12, dtype=int)).all()
    P = R[:, 12:] % 2
    Hp = __import__("numpy").concatenate([P.T, __import__("numpy").eye(12, dtype=int)], axis=1) % 2
    assert not __import__("numpy").any((Hp @ G.T) % 2)
    return G, Hp


G_NP, H_NP = build()
G = torch.from_numpy(G_NP.astype(int))
H = torch.from_numpy(H_NP.astype(int))
POW = torch.tensor([1 << i for i in range(12)], dtype=torch.int64)
POW24 = torch.tensor([1 << i for i in range(24)], dtype=torch.int64)

# codeword (12 info bits) -> 24-bit pattern, and inverse
_CODE = {}
for m in range(1 << 12):
    bits = torch.tensor([(m >> i) & 1 for i in range(12)], dtype=torch.int64)
    v = (bits @ G) % 2
    idx = int((v * POW24).sum().item())
    _CODE[idx] = (m, v)
_INV = {tuple((bits @ G % 2).tolist()): m for m, (bits, v) in []}  # replaced below
_INV = {}
for idx, (m, v) in _CODE.items():
    _INV[tuple(v.tolist())] = m


def info_bits(pattern: torch.Tensor) -> int:
    return _INV[tuple((pattern.long() % 2).tolist())]


def syndrome(pattern: torch.Tensor) -> int:
    return int((((pattern.long() % 2) @ H.T % 2) * POW).sum().item())


def syndrome_leaders(max_weight: int = 4):
    """syndrome -> list of error patterns (24-bit int tensors), sorted by weight."""
    out = [[] for _ in range(1 << 12)]
    out[0].append(torch.zeros(24, dtype=torch.int64))
    for w in range(1, max_weight + 1):
        for comb in itertools.combinations(range(24), w):
            e = torch.zeros(24, dtype=torch.int64)
            e[list(comb)] = 1
            s = syndrome(e)
            out[s].append(e)
    return out


LEADERS = syndrome_leaders(6)
assert all(out for out in LEADERS)
