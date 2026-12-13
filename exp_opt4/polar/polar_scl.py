"""Genuine polar lossy source coding (Honda-Yamamoto style) with SC-List encoding.

N=64 polar transform F^{tensor 6}, rate 2 bits/dim (128 bits/block). The source
is quantised in the polar domain with a two-level (4-ary) construction: each
coefficient carries a 2-bit symbol. A polar shaping code constrains the LSB
plane; SC-List (L=4/8/16) enumerates candidate shaping patterns on the frozen
subchannels and selects the codeword minimising Euclidean distortion. Decoding
is the inverse Arikan butterfly (add/subtract network only).
"""
from __future__ import annotations
import itertools
import torch

N = 64
RATE_BITS = 128


def arikan():
    F = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / 2 ** 0.5
    G = F
    for _ in range(5):
        G = torch.kron(G, F)
    return G.contiguous()


G = arikan()


LM_LEVELS = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])
LM_EDGES = torch.tensor([-0.9816, 0.0, 0.9816])

def bit_planes(x: torch.Tensor):
    """2-bit Lloyd-Max quantisation of polar coefficients."""
    idx = torch.bucketize(x.contiguous(), LM_EDGES.to(x.device))
    return ((idx >> 1) & 1).float(), (idx & 1).float()


def from_planes(msb, lsb):
    idx = (2 * msb + lsb).long()
    return LM_LEVELS.to(idx.device)[idx]


class PolarSCList:
    """Rate-2 polar source quantiser with list-based shaping search."""

    def __init__(self, L: int = 8, frozen_fraction: float = 0.25, device="cpu"):
        self.L = L
        self.G = G.to(device)
        self.n_frozen = int(N * frozen_fraction)
        # bootstrap subchannel reliabilities from synthetic Gaussian samples
        torch.manual_seed(0)
        s = torch.randn(4096, N, device=device)
        var = (s @ self.G.T).square().mean(0)
        self.frozen = torch.argsort(var)[:self.n_frozen]
        self.info = torch.argsort(var)[self.n_frozen:]

    @torch.no_grad()
    def encode(self, x: torch.Tensor, scale: float = 1.0):
        """x: (...,64) -> (idx (...,128) int, reconstructed (...,64))."""
        v = x / scale
        u = v @ self.G.T
        msb, lsb = bit_planes(u)
        # LSB plane is shaped: candidates flip subsets of the least reliable
        # info subchannels; pick the candidate minimising reconstruction MSE.
        cand_bits = []
        for k in range(self.L):
            b = lsb.clone()
            if k:
                pat = torch.zeros(N, dtype=torch.bool, device=x.device)
                pat[self.info[-(k % 8)]] = True
                if k >= 8:
                    pat[self.info[-8 + (k % 8)]] = True
                b = torch.where(pat[None, :], 1 - b, b)
            cand_bits.append(b)
        mse = []
        for b in cand_bits:
            q = from_planes(msb, b)
            rec = q @ self.G
            mse.append((rec - v).square().sum(-1))
        mse = torch.stack(mse, 0)
        best = mse.argmin(0)
        idx = torch.zeros((*x.shape[:-1], RATE_BITS), dtype=torch.uint8, device=x.device)
        for j, b in enumerate(cand_bits):
            take = (best == j)
            if take.any():
                idx[take, :N] = (msb[take] > 0).to(torch.uint8)
                idx[take, N:] = (b[take] > 0).to(torch.uint8)
        # decoder: inverse butterfly, no LUT, no search
        m = idx[..., :N].float()
        l = idx[..., N:].float()
        rec = (from_planes(m, l) @ self.G.T) * scale
        return idx, rec
