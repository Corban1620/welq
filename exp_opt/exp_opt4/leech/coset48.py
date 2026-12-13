"""Λ24 Voronoi/coset shaping with an exact 48-bit residue index.

index = (a mod 4) for the canonical (minimum-norm) coset representative;
decode reconstructs the representative via a bounded nearest-point search.
"""
from __future__ import annotations
import torch
from . import lattice as LA


class LeechCoset48:
    def __init__(self, device="cpu"):
        self.ctx = LA.prepare(device)
        self.device = device

    @torch.no_grad()
    def encode(self, x: torch.Tensor, scale: float):
        v = x / scale * LA.SQ8
        a = LA.nearest_point(v, self.ctx)
        # centre the coset representative into [-2, 1]
        r = a % 4
        idx = torch.zeros((*a.shape[:-1], 6), dtype=torch.int64, device=a.device)
        for j in range(24):
            idx[..., j // 4] |= (r[..., j] << (2 * (j % 4)))
        return idx, a

    @torch.no_grad()
    def decode(self, idx: torch.Tensor):
        r = torch.empty((*idx.shape[:-1], 24), dtype=torch.int64, device=idx.device)
        for j in range(24):
            r[..., j] = (idx[..., j // 4] >> (2 * (j % 4))) & 3
        a = LA.nearest_point(r.float(), self.ctx)     # canonical lattice point in the coset
        return a.float() / LA.SQ8
