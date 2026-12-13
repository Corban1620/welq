"""Multilevel Polar-Coded Quantisation over an 8-level PAM constellation.

N weights -> 3N coded bits; store only K0+K1+K2 = 2N information bits.
Decode: insert zeros at frozen positions, c_m = u_m @ G_N (mod 2), x_hat = A[c0+2c1+4c2].
Encode: multistage LLR-domain SC-List over the three bit planes.
"""
from __future__ import annotations
import math
import torch
from .polar import gf2_matrix, mc_frozen
from .sc_list import sc_list_decode, gf2_encode


def lloyd_max8(iters=100):
    torch.manual_seed(0)
    x = torch.randn(400000)
    a = torch.tensor([-2.2, -1.4, -0.8, -0.3, 0.3, 0.8, 1.4, 2.2])
    for _ in range(iters):
        edges = (a[:-1] + a[1:]) / 2
        idx = torch.bucketize(x.contiguous(), edges)
        for k in range(8):
            v = x[idx == k]
            if v.numel():
                a[k] = v.mean()
    return a / a.square().mean().sqrt().clamp_min(1e-8)   # unit RMS


class MLPCQ:
    def __init__(self, N=128, Ks=(48, 104, 104), L=8, sigmas=(0.5, 0.35, 0.25),
                 A=None, frozen=None, device="cpu"):
        self.N, self.Ks, self.L = N, Ks, L
        self.G = gf2_matrix(int(math.log2(N))).to(device)
        self.A = (A if A is not None else lloyd_max8()).float().to(device)
        self.sigmas = sigmas
        self.device = device
        if frozen is None:
            torch.manual_seed(1)
            x = torch.randn(2000, N, device=device)
            self.frozen = []
            for m in range(3):
                llr = self.level_llr(x[:512], 0, None, None)
                self.frozen.append(mc_frozen(llr, Ks[m]))
        else:
            self.frozen = [f.to(device) for f in frozen]

    def _llr(self, x, m, c0=None, c1=None):
        A = self.A
        idx = torch.arange(8, device=A.device)
        shape = x.shape + (8,)
        mask = torch.ones(shape, dtype=torch.bool, device=A.device)
        if m >= 1:
            mask = mask & ((idx & 1) == c0[..., None])
        if m >= 2:
            mask = mask & (((idx >> 1) & 1) == c1[..., None])
        bit = (idx >> m) & 1
        d = (x[..., None] - A).square() / (2 * self.sigmas[m] ** 2)
        d = d.masked_fill(~mask, 1e9)
        d0 = d.masked_fill(bit == 1, 1e9).min(-1).values
        d1 = d.masked_fill(bit == 0, 1e9).min(-1).values
        return d1 - d0

    def level_llr(self, x, m, c0=None, c1=None):
        return self._llr(x, m, c0, c1)

    @torch.no_grad()
    def encode(self, x):
        B = x.shape[0]
        # level 0
        llr0 = self._llr(x, 0)
        u0, pm = sc_list_decode(llr0, self.frozen[0], self.L)     # (B,L,N)
        c0 = gf2_encode(u0, self.G)
        B, P, N = c0.shape
        # level 1 conditioned on c0
        xr = x[:, None, :].expand(B, P, N).reshape(-1, N)
        c0f = c0.reshape(-1, N)
        llr1 = self._llr(xr, 1, c0f, None).reshape(B, P, N)
        u1, pm1 = sc_list_decode(llr1.reshape(-1, N), self.frozen[1], self.L)
        u1 = u1.reshape(B, P, self.L, N)
        pm1 = pm1.reshape(B, P, self.L)
        c1 = gf2_encode(u1.reshape(-1, N), self.G).reshape(B, P, self.L, N)
        # expand level-0 paths to match level-1 list
        c0e = c0[:, :, None, :].expand(B, P, self.L, N)
        u0e = u0[:, :, None, :].expand(B, P, self.L, N)
        pme = pm[:, :, None].expand(B, P, self.L) + pm1
        flat = lambda t: t.reshape(B, -1, N)
        pflat = pme.reshape(B, -1)
        idx = torch.topk(pflat, self.L, dim=1, largest=False).indices
        take = lambda t: torch.gather(flat(t), 1, idx.unsqueeze(-1).expand(-1, -1, N))
        c0, c1, u0, u1 = take(c0e), take(c1), take(u0e), take(u1)
        pm = torch.gather(pflat, 1, idx)
        P = self.L
        # level 2 conditioned on c0,c1
        xr = x[:, None, :].expand(B, P, N).reshape(-1, N)
        llr2 = self._llr(xr, 2, c0.reshape(-1, N), c1.reshape(-1, N)).reshape(B, P, N)
        u2, pm2 = sc_list_decode(llr2.reshape(-1, N), self.frozen[2], self.L)
        u2 = u2.reshape(B, P, self.L, N); pm2 = pm2.reshape(B, P, self.L)
        c2 = gf2_encode(u2.reshape(-1, N), self.G).reshape(B, P, self.L, N)
        c0e = c0[:, :, None, :].expand(B, P, self.L, N)
        c1e = c1[:, :, None, :].expand(B, P, self.L, N)
        u0e = u0[:, :, None, :].expand(B, P, self.L, N)
        u1e = u1[:, :, None, :].expand(B, P, self.L, N)
        # choose by true Euclidean MSE
        ind = (c0e.long() + 2 * c1e.long() + 4 * c2.long())
        rec = self.A[ind]
        mse = (x[:, None, None, :] - rec).square().sum(-1)
        j = mse.reshape(B, -1).argmin(-1)
        sel = lambda t: flat(t)[torch.arange(B, device=x.device), j]
        u0b, u1b, u2b = sel(u0e), sel(u1e), sel(u2)
        c0b, c1b, c2b = sel(c0e), sel(c1e), sel(c2)
        info = lambda u, f: u[:, self.info_mask(f)]
        bits = torch.cat([info(u0b, self.frozen[0]), info(u1b, self.frozen[1]),
                          info(u2b, self.frozen[2])], -1).to(torch.uint8)
        return bits, (c0b, c1b, c2b)

    def info_mask(self, frozen_idx):
        m = torch.ones(self.N, dtype=torch.bool, device=frozen_idx.device)
        m[frozen_idx.long()] = False
        return m

    @torch.no_grad()
    def decode(self, bits):
        B = bits.shape[0]
        parts, off = [], 0
        for m in range(3):
            K = self.Ks[m]
            inf = bits[:, off:off + K].long()
            off += K
            u = torch.zeros((B, self.N), dtype=torch.int64, device=bits.device)
            u[:, self.info_mask(self.frozen[m])] = inf
            parts.append(gf2_encode(u, self.G))
        idx = (parts[0] + 2 * parts[1] + 4 * parts[2])
        return self.A[idx], idx
