"""Exact Gosset E8 lattice codebook generator (65536 lowest-norm vectors).

E8 = (Z^8 union (Z^8 + 1/2)) with even coordinate sum. Enumerate integer and
half-integer shells, sort by squared norm, take the lowest 2^16 vectors.
"""
from __future__ import annotations
import torch


def e8_codebook(n=65536, radius=3):
    chunks = []
    # integer coset: coords -radius..radius, sum even
    vals = torch.arange(-radius, radius + 1)
    grids = torch.meshgrid(*[vals] * 8, indexing="ij")
    x = torch.stack(grids, -1).reshape(-1, 8).float()
    x = x[x.sum(-1).remainder(2) == 0]
    chunks.append(x)
    # half-integer coset: coords n+0.5, n in -radius..radius-1; sum(x)=sum(n)+4 even iff sum(n) even
    hv = torch.arange(-radius, radius)
    grids = torch.meshgrid(*[hv] * 8, indexing="ij")
    y = torch.stack(grids, -1).reshape(-1, 8).float() + 0.5
    y = y[y.sum(-1).remainder(2) == 0]
    chunks.append(y)
    z = torch.cat(chunks)
    norm = z.square().sum(-1)
    order = torch.argsort(norm)[:n]
    return z[order], norm[order]


if __name__ == "__main__":
    C, nrm = e8_codebook()
    print(C.shape, "norm range", nrm[0].item(), nrm[-1].item(),
          "unique points", len(torch.unique(C, dim=0)))
