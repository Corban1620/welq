"""Arikan polar transform (GF2), min-sum boxplus and Monte-Carlo polarisation."""
from __future__ import annotations
import math
import torch


def gf2_matrix(n: int) -> torch.Tensor:
    F = torch.tensor([[1, 1], [0, 1]], dtype=torch.int64)
    G = F
    for _ in range(n - 1):
        G = torch.kron(G, F) % 2
    return G.contiguous()


def boxplus(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """min-sum approximation of LLR boxplus (a(+)b)."""
    return torch.sign(a) * torch.sign(b) * torch.minimum(a.abs(), b.abs())

def bec_reliability(llr: torch.Tensor) -> torch.Tensor:
    """Bhattacharyya/BEC polarisation ranking from the empirical LLR distribution."""
    p = torch.sigmoid(-llr.abs()).mean().clamp(1e-6, 1 - 1e-6)
    eps = float((2 * p * (1 - p)).item())
    arr = [eps]
    for _ in range(int(math.log2(llr.shape[-1]))):
        a = torch.tensor(arr, dtype=torch.float64)
        arr = torch.cat([2 * a - a ** 2, a ** 2]).clamp(1e-9, 1 - 1e-9).tolist()
    return torch.tensor(arr, dtype=torch.float64)


def mc_frozen(llr: torch.Tensor, K: int, iters: int = 2000) -> torch.Tensor:
    """Frozen = N-K subchannels with the largest BEC erasure probability."""
    z = bec_reliability(llr)
    order = torch.argsort(z, descending=True)
    return order[:llr.shape[-1] - K]
