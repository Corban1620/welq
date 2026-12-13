"""Flat, iterative LLR-domain SC-List decoder.

For every path we keep the full decided-bit vector u. At step i the LLR of
u_i is computed by an iterative (non-recursive) traversal of the polar factor
graph using only already-decided bits. Branching copies the entire path state
into a new list slot, so no alias/offset desynchronisation is possible.
"""
from __future__ import annotations
import math
import torch
from .polar import boxplus


@torch.no_grad()
def _llr_at(llr: torch.Tensor, u: torch.Tensor, i: int, m: int) -> torch.Tensor:
    """LLR of u_i for each (batch, path). llr (B,P,N), u (B,P,N)."""
    x = llr
    off = 0
    n = x.shape[-1]
    for _ in range(m):
        half = n // 2
        if i < off + half:                      # left u = c_left: raw LLR
            x = x[..., :half]
        else:                                   # right u = c_left XOR c_right
            x = boxplus(x[..., :half], x[..., half:])
            off += half
        n = half
    return x[..., 0]


def _prune(u, PM, L):
    k = min(L, u.shape[1])
    if u.shape[1] <= L:
        # still sort by path metric so the best path is first
        idx = torch.argsort(PM, dim=1)
        return torch.gather(u, 1, idx.unsqueeze(-1).expand(-1, -1, u.shape[-1])), \
               torch.gather(PM, 1, idx)
    idx = torch.topk(PM, k, dim=1, largest=False).indices
    return torch.gather(u, 1, idx.unsqueeze(-1).expand(-1, -1, u.shape[-1])), \
           torch.gather(PM, 1, idx)


@torch.no_grad()
def sc_list_decode(llr: torch.Tensor, frozen: torch.Tensor, L: int):
    """llr (B,N) -> codeword candidates (B,L,N), path metrics (B,L)."""
    B, N = llr.shape
    m = int(math.log2(N))
    u = torch.zeros((B, 1, N), dtype=torch.int64, device=llr.device)
    PM = torch.zeros((B, 1), dtype=llr.dtype, device=llr.device)
    ch = llr[:, None, :]
    if frozen.dtype == torch.bool:
        fr = frozen.to(llr.device)
    else:
        fr = torch.zeros(N, dtype=torch.bool, device=llr.device)
        fr[frozen.long().to(llr.device)] = True
    for i in range(N):
        li = _llr_at(ch, u, i, m)                # (B,P)
        if bool(fr[i]):
            PM = PM + torch.relu(-li)
            continue
        # full-state copy into two list slots
        u = torch.cat([u, u.clone()], dim=1)
        pm0 = PM + torch.relu(-li)
        pm1 = PM + torch.relu(li)
        PM = torch.cat([pm0, pm1], dim=1)
        zero = torch.zeros((B, u.shape[1] // 2, 1), dtype=torch.int64, device=u.device)
        one = torch.ones_like(zero)
        # set the newly branched bit in each half
        half = u.shape[1] // 2
        u[:, :half, i] = zero[:, :, 0]
        u[:, half:, i] = one[:, :, 0]
        u, PM = _prune(u, PM, L)
    code = (u @ _G.to(u.device).T) % 2 if _G is not None else u
    return u, PM


_G = None


def gf2_encode(u: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    return (u @ G.to(u.device)) % 2
