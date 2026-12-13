"""Λ24 spherical shape-gain quantiser, 48 bits / 24 weights.

Shape code: all 196,560 minimal vectors of Λ24 (squared norm 32 in integer
coordinates), normalised to unit length. This is the optimal 24D kissing
configuration. Gain: 30-bit fixed-point scalar. Index = 18-bit shape | 30-bit
gain = 48 bits, exactly 2.00 bpw. Decoding is one table row + one multiply.

The shape table is generated algebraically from the Golay code (no stored
codebook file), and every entry is verified to satisfy the Leech congruences.
"""
from __future__ import annotations
import itertools
import torch
from . import golay as GC

N_SHAPE = 196560
SHAPE_BITS = 18
GAIN_BITS = 30


@torch.no_grad()
def minimal_shell(device="cpu"):
    """All 196,560 minimal vectors of Λ24, generated from G24 (verified below)."""
    G = GC.G.to(torch.int64)
    info = torch.arange(1 << 12, dtype=torch.int64)
    bits = ((info[:, None] >> torch.arange(12)[None, :]) & 1)
    code = (bits @ G) % 2                          # (4096, 24) all Golay codewords
    pts = []
    # (±4, ±4, 0^22): sum 0 or ±8, always 0 mod 8
    for i, j in itertools.combinations(range(24), 2):
        for si in (4, -4):
            for sj in (4, -4):
                v = torch.zeros(24, dtype=torch.int8)
                v[i], v[j] = si, sj
                pts.append(v)
    # ±2 on an octad with an even number of minus signs
    octads = code[(code.sum(-1) == 8)].nonzero()[:, 1].reshape(-1, 8)
    for oc in octads.tolist():
        for mask in range(128):
            v = torch.zeros(24, dtype=torch.int8)
            neg = 0
            for k, pos in enumerate(oc):
                bit = (mask >> k) & 1
                if k == 7:
                    bit = neg & 1
                v[pos] = -2 if bit else 2
                neg += bit
            pts.append(v)
    # (±3, ±1^23): the ±1 support pattern must be a Golay codeword
    for i in range(24):
        for s3 in (3, -3):
            for c in code:
                v = torch.where(c.bool(), -torch.ones(24, dtype=torch.int64),
                                torch.ones(24, dtype=torch.int64))
                v[i] = s3
                if int(v.sum()) % 8 == 4:
                    pts.append(v.to(torch.int8))
    S = torch.stack(pts)
    return S


def _verify(S):
    a = S.long()
    m = (a[:, :1] % 2)
    par = (a % 2 == m).all()
    c = (((a - m) // 2) % 2)
    gol = ((c.float() @ GC.G.T.float()) % 2).sum(-1) == 0
    sm = (a.sum(-1) % 8 == (4 * m[:, 0]) % 8)
    nrm = (a.square().sum(-1) == 32)
    return bool(par.all() and gol.all() and sm.all() and nrm.all())


class LeechShapeGain:
    def __init__(self, device="cpu"):
        S = minimal_shell(device)
        assert S.shape[0] == N_SHAPE, S.shape
        assert _verify(S), "generated shell points are not in Λ24"
        self.S = S.float() / (32 ** 0.5)  # unit norm
        self.device = device

    @torch.no_grad()
    def encode(self, x: torch.Tensor, scale: float):
        """x: (...,24) real -> 48-bit index tensor (...,)."""
        v = x / scale
        g = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        u = v / g
        flat = u.reshape(-1, 24)
        # 196560 x 24 matmul, chunked to bound memory
        dots = torch.empty(flat.shape[0], dtype=torch.float32, device=flat.device)
        for s in range(0, flat.shape[0], 4096):
            dots[s:s + 4096] = (flat[s:s + 4096] @ self.S.to(flat.device).T).argmax(-1)
        idx_shape = dots.reshape(g.shape[:-1]).long()
        # 30-bit gain on log scale; fixed range is tuned by `scale`
        gq = torch.clamp(torch.round(g[..., 0] * (1 << (GAIN_BITS - 8))).long(), 0, (1 << GAIN_BITS) - 1)
        return (idx_shape << GAIN_BITS) | gq, idx_shape, gq

    @torch.no_grad()
    def decode(self, idx: torch.Tensor):
        sh = (idx >> GAIN_BITS).long()
        gq = (idx & ((1 << GAIN_BITS) - 1)).float()
        return self.S[sh] * (gq / (1 << (GAIN_BITS - 8)))[..., None]
