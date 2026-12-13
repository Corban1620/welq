"""Λ24 nearest-point decoder + 48-bit Voronoi-shaped lattice code.

Integer Leech cosets (LLVQ / Conway-Sloane):
  even: a_i = 0 mod 2, ((a/2) mod 2) in G24, sum a = 0 mod 8
  odd : a_i = 1 mod 2, (((a-1)/2) mod 2) in G24, sum a = 4 mod 8
Λ24 = {a/sqrt(8)}.  Minimal ||a||^2 = 32, so squared norms are 16*m.

Unique coset decomposition: a = m*1 + 2*c + 4*x, c in G24 (12 bits),
x in Z^24 with sum(x) = m mod 2. The sublattice A of x-coordinates of 4Λ24
has index 2^35; an HNF basis B gives 35 more bits. Total 1+12+35 = 48 bits.
"""
from __future__ import annotations
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form
import torch
from . import golay as G24

SQ8 = 8 ** 0.5

def _hnf_basis():
    gens = []
    # x-coordinates of 4*L_int: generators 4(e_i + e_23), 2*Golay, 1 + 4e_0
    for i in range(23):
        v = np.zeros(24, dtype=int); v[i] = 4; v[23] = 4; gens.append(v)
    for j in range(12):
        gens.append(2 * G24.G_NP[j])
    v = np.ones(24, dtype=int); v[0] += 4; gens.append(v)
    H = hermite_normal_form(sp.Matrix(np.array(gens).T))
    return np.array(H.tolist(), dtype=np.int64)

B_NP = _hnf_basis()
D_NP = np.diag(B_NP).copy()
assert int(np.prod(D_NP)) in (1 << 35, 1 << 36)


def prepare(device="cuda"):
    B = torch.from_numpy(B_NP).to(device=device, dtype=torch.float32)
    Bi = torch.linalg.inv(B)
    d = torch.from_numpy(D_NP).to(device=device, dtype=torch.int64)
    H = G24.H.to(device=device)
    Gm = G24.G.to(device=device)
    pow12 = G24.POW.to(device=device)
    leaders = []
    for lst in G24.LEADERS:
        maxlen = max(len(x) for x in G24.LEADERS)
        pad = torch.stack(lst + [torch.zeros(24, dtype=torch.int64)] * (maxlen - len(lst)))
        leaders.append(pad)
    leaders = torch.stack(leaders).to(device=device)   # (4096, L, 24)
    return dict(B=B, Bi=Bi, d=d, H=H, G=Gm, pow12=pow12, leaders=leaders)


def is_leech(a: torch.Tensor, ctx: dict) -> torch.Tensor:
    """Vectorised membership test; a: (...,24) integer."""
    a = a.long()
    m = (a[..., :1] % 2)
    ok_parity = (a % 2 == m).all(-1)
    c = (((a - m) // 2) % 2)
    ok_golay = ((c.float() @ ctx["H"].T.float()) % 2).sum(-1) == 0
    s = a.sum(-1) % 8
    ok_sum = (s == (4 * m.squeeze(-1)) % 8)
    ok_norm = (a.square().sum(-1) % 16) == 0
    return ok_parity & ok_golay & ok_sum & ok_norm


@torch.no_grad()
def nearest_point(x: torch.Tensor, ctx: dict) -> torch.Tensor:
    """Real (B,24) -> nearest Leech integer vectors (B,24) in a/sqrt(8) units."""
    x = x.float()
    y = torch.round(x * SQ8).long()                       # (B,24)
    Bn = x.shape[0]
    best = None
    best_d = None
    for m in (0, 1):
        ym = y - ((y - m) % 2) * torch.sign(x * SQ8 - y).long()  # fix parity toward x
        c = (((ym - m) // 2) % 2)
        syn = ((c.float() @ ctx["H"].T.float()) % 2).long()
        sidx = (syn * ctx["pow12"]).sum(-1).long()        # (B,)
        e = ctx["leaders"][sidx]                          # (B,6,24)
        for slot in range(e.shape[1]):
            yy = ym - 2 * e[:, slot, :]
            sm = yy.sum(-1) % 8
            delta = (4 * m - sm) % 8
            # A multiple of 4 is the only sum shift that preserves the Golay
            # congruence: +4/-4 on one coordinate. Deltas 2/6 are unreachable.
            valid = (delta == 0) | (delta == 4)
            base = ((yy.float() / SQ8 - x) ** 2)
            cp = ((yy.float() + 4) / SQ8 - x) ** 2 - base
            cm = ((yy.float() - 4) / SQ8 - x) ** 2 - base
            j = torch.where(cp < cm, 4, -4)
            adj = torch.zeros_like(yy)
            adj.scatter_(1, torch.argmin(torch.where(cp < cm, cp, cm), -1)[:, None],
                         j.gather(1, torch.argmin(torch.where(cp < cm, cp, cm), -1)[:, None]))
            cand = yy + torch.where(delta[:, None] == 4, adj, torch.zeros_like(adj))
            dist = ((cand.float() / SQ8 - x) ** 2).sum(-1)
            padded = (e[:, slot, :].abs().sum(-1) == 0) & (sidx != 0)
            dist = torch.where(valid & ~padded, dist, torch.full_like(dist, 1e9))
            if best_d is None:
                best_d, best = dist, cand
            else:
                upd = dist < best_d
                best_d = torch.where(upd, dist, best_d)
                best = torch.where(upd[:, None], cand, best)
    return best


@torch.no_grad()
def _reduce_x(xint: torch.Tensor, ctx: dict) -> torch.Tensor:
    """Reduce integer x modulo the HNF sublattice A into [0,d_i)."""
    k = torch.round(xint.float() @ ctx["Bi"].T).long()
    for i in range(23, -1, -1):
        di = int(ctx["d"][i].item())
        k[:, i] = k[:, i] % di
    return xint - k.float() @ ctx["B"].T .long() if False else xint - (k.to(ctx["B"].dtype) @ ctx["B"].T).long()


@torch.no_grad()
def voronoi_point(a: torch.Tensor, ctx: dict) -> torch.Tensor:
    """Greedy CVP in the triangular HNF basis: pick the shortest coset member."""
    m = (a[:, :1] % 2)
    c = (((a - m) // 2) % 2)
    x = ((a - m - 2 * c) // 4).long()
    for i in range(23, -1, -1):
        di = int(ctx["d"][i].item())
        bestx, bestn = None, None
        for t in (-2, -1, 0, 1, 2):
            cand = x.clone()
            cand[:, i] += t * di
            aa = m + 2 * c + 4 * cand
            n = aa.square().sum(-1)
            if bestn is None:
                bestn, bestx = n, cand
            else:
                upd = n < bestn
                bestn = torch.where(upd, n, bestn)
                bestx = torch.where(upd[:, None], cand, bestx)
        x = bestx
    out = m + 2 * c + 4 * x
    return out


@torch.no_grad()
def encode_index(a: torch.Tensor, ctx: dict) -> torch.Tensor:
    """48-bit index: m(1) | golay-info(12) | k-digits(35), for a canonical point."""
    m = (a[:, :1] % 2).squeeze(-1).long()
    c = (((a - m[:, None]) // 2) % 2).long()
    info = (c[:, :12] * ctx["pow12"][None, :]).sum(-1).long()
    x = ((a - m[:, None] - 2 * c) // 4).long()
    k = torch.round(x.float() @ ctx["Bi"].T).long() % ctx["d"][None, :]
    idx = m << 47
    idx = idx | (info << 35)
    shift = 35
    for i in range(24):
        di = int(ctx["d"][i].item())
        nb = int(np.log2(di))
        idx = idx | ((k[:, i] & ((1 << nb) - 1)) << shift)
        shift += nb
    return idx


_GOLAY_MAP = None

def _golay_info(cbits: torch.Tensor, ctx: dict) -> torch.Tensor:
    global _GOLAY_MAP
    if _GOLAY_MAP is None:
        g = G24.G_NP % 2
        H = G24.H_NP % 2
        # syndrome (12 bits) of c is H c^T; info bits are the syndrome coordinates (systematic form)
        _GOLAY_MAP = torch.from_numpy(g.T.astype(np.int64))  # placeholder, unused
    # G is systematic [I|P], so the first 12 bits of a codeword are its info bits.
    return (cbits[:, :12] * ctx["pow12"][None, :]).sum(-1).long()


@torch.no_grad()
def decode_index(idx: torch.Tensor, ctx: dict) -> torch.Tensor:
    m = ((idx >> 47) & 1)
    info = ((idx >> 35) & ((1 << 12) - 1))
    # Golay codeword from 12 info bits via the systematic generator
    bits = ((info[:, None] >> torch.arange(12, device=idx.device)[None, :]) & 1)
    c = (bits.to(ctx["G"].dtype) @ ctx["G"]) % 2
    k = torch.zeros((idx.shape[0], 24), dtype=torch.int64, device=idx.device)
    shift = 35
    for i in range(24):
        di = int(ctx["d"][i].item())
        nb = int(np.log2(di))
        k[:, i] = (idx >> shift) & ((1 << nb) - 1)
        shift += nb
    xr = (k.to(ctx["B"].dtype) @ ctx["B"].T).long()
    return m[:, None] + 2 * c + 4 * xr
