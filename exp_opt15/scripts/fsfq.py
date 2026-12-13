"""Fractal Space-Filling Curve Quantiser (FSFQ), 2.00 bpw.

A 16-bit 1-D curve coordinate is bit-interleaved (Morton/Peano) into 8 coordinates
of 2 bits = 4 levels per weight. Encode maps each weight to its nearest level;
decode is pure AND/XOR/shift de-interleaving plus a small level table. No codebook
search, no recurrent state.
"""
from __future__ import annotations
import math, torch

LV = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])
EDGE = torch.tensor([-0.9816, 0.0, 0.9816])


def morton_decode(idx: torch.Tensor, dims=8, bits=2) -> torch.Tensor:
    """(B,) 16-bit index -> (B,dims) integer coordinates (pure bitwise)."""
    out = torch.zeros((idx.shape[0], dims), dtype=torch.int64, device=idx.device)
    for j in range(dims):
        c = torch.zeros_like(idx)
        for b in range(bits):
            shift = j * bits + b
            c |= ((idx >> shift) & 1) << b
        out[:, j] = c
    return out


def morton_encode(coords: torch.Tensor, bits=2) -> torch.Tensor:
    idx = torch.zeros(coords.shape[0], dtype=torch.int64, device=coords.device)
    for j in range(coords.shape[1]):
        for b in range(bits):
            idx |= ((coords[:, j] >> b) & 1) << (j * bits + b)
    return idx


@torch.no_grad()
def encode(x: torch.Tensor, levels=None, edges=None) -> torch.Tensor:
    lv = levels if levels is not None else LV.to(x.device)
    ed = edges if edges is not None else EDGE.to(x.device)
    c = torch.bucketize(x.contiguous(), ed)
    return morton_encode(c)


@torch.no_grad()
def decode(idx: torch.Tensor, levels=None) -> torch.Tensor:
    lv = levels if levels is not None else LV.to(idx.device)
    c = morton_decode(idx)
    return lv[c]


@torch.no_grad()
def gaussian_sqnr(idx, x):
    return -10 * math.log10(float((x - decode(idx)).square().mean()))
