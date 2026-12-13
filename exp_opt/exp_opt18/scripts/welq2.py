"""WELQ 2.0: 16D Barnes-Wall (BW16) Construction-A lattice quantiser.

BW16 integer formulation: x in Z^16 with (x mod 2) in RM(1,4) (length-16
Reed-Muller code, dim 5) and sum x_i == 0 mod 4, scaled by 1/sqrt(2).
The 32-bit payload stores the 16 base-4 residues; a bounded-distance RM decoder
repairs the parity. Decode is integer modulo + small syndrome correction: no
4D sub-lattices, no LUT beyond a tiny syndrome table.
"""
from __future__ import annotations
import itertools, torch


def rm14_code():
    idx = torch.arange(16)
    bits = [((idx >> k) & 1).float() for k in range(4)]
    basis = [torch.ones(16)] + bits
    G = torch.stack(basis).long()               # (5,16)
    return G


def parity_check(G):
    # GF2 nullspace of G (11 x 16)
    n, k = G.shape[1], G.shape[0]
    rows = []
    for m in range(1 << n):
        v = torch.tensor([(m >> i) & 1 for i in range(n)], dtype=torch.int64)
        if not ((v @ G.T) % 2).any():
            rows.append(v)
    rows = rows[1:1 + (n - k)]
    return torch.stack(rows) % 2


def syndrome_table(H, max_w=6):
    """Full 2048-entry syndrome -> minimum-weight error pattern table."""
    n = H.shape[1]
    table = {}
    for w in range(max_w + 1):
        for comb in itertools.combinations(range(n), w):
            e = torch.zeros(n, dtype=torch.int64)
            e[list(comb)] = 1
            s = int((((e @ H.T) % 2) * (1 << torch.arange(H.shape[0]))).sum())
            if s not in table:
                table[s] = e
    return table


class BW16:
    def __init__(self):
        self.G = rm14_code()
        self.H = parity_check(self.G)
        self.TAB = syndrome_table(self.H)
        self.POW = (1 << torch.arange(self.H.shape[0]))

    def syndrome(self, p):
        return (p.long() @ self.H.T % 2) * self.POW[None, :]
    def syn_int(self, p):
        return self.syndrome(p).sum(-1).long()

    @torch.no_grad()
    def correct(self, z):
        """z (B,16) base-4 residues -> valid BW16 integer vector (centred)."""
        for _ in range(3):
            p = (z & 1)
            s = self.syn_int(p)
            e = torch.stack([self.TAB.get(int(v), torch.zeros(16, dtype=torch.int64))
                             for v in s])
            z = z ^ e.long()
            sm = z.sum(-1) % 4
            j = (z % 4).argmin(-1)
            rows = torch.arange(z.shape[0], device=z.device)
            add = torch.where(sm == 2, torch.full_like(z[rows, j], 2), torch.zeros_like(z[rows, j]))
            z[rows, j] = (z[rows, j] + add) % 4
        return z


@torch.no_grad()
def quantize(x, bw, scale=1.2, P=None):
    """x (B,16) -> residues z (B,16) uint8, recon."""
    z = torch.clamp(torch.round(x / scale + 1.5), 0, 3).long()
    z = bw.correct(z)
    q = (z.float() - 1.5) * scale
    if P is not None:
        q = q @ P
    return z, q


@torch.no_grad()
def decode(z, bw, scale=1.2, P=None):
    z = bw.correct(z)
    q = (z.float() - 1.5) * scale
    return q @ P if P is not None else q


@torch.no_grad()
def gaussian_sqnr(bw, x, scale=1.2):
    z, q = quantize(x, bw, scale)
    q2 = decode(z, bw, scale)
    assert torch.allclose(q, q2, atol=1e-6)
    import math
    return -10 * math.log10(float((x - q).square().mean()))
