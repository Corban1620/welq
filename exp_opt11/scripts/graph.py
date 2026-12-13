"""Topological graph routing from the captured activation Hessian affinity."""
from __future__ import annotations
import torch


def affinity(H: torch.Tensor, mode="corr", power=1.0) -> torch.Tensor:
    H = H.float()
    if mode == "corr":
        d = H.diag().clamp_min(1e-12).sqrt()
        A = (H / d[:, None] / d[None, :]).abs()
    else:
        A = H.abs()
    A = A.fill_diagonal_(0.0)
    return A.pow(power)


def prim_mst_order(A: torch.Tensor, start: int = 0) -> torch.Tensor:
    n = A.shape[0]
    device = A.device
    visited = torch.zeros(n, dtype=torch.bool, device=device)
    visited[start] = True
    best = A[start].clone()
    order = [start]
    for _ in range(n - 1):
        cand = best.masked_fill(visited, -1)
        v = int(cand.argmax().item())
        visited[v] = True
        order.append(v)
        upd = A[v] > best
        best = torch.where(upd, A[v], best)
    return torch.tensor(order, dtype=torch.long, device=device)


def nn_path_order(A: torch.Tensor, start: int = 0) -> torch.Tensor:
    n = A.shape[0]
    visited = torch.zeros(n, dtype=torch.bool, device=A.device)
    visited[start] = True
    order = [start]
    cur = start
    for _ in range(n - 1):
        cand = A[cur].masked_fill(visited, -1)
        cur = int(cand.argmax().item())
        visited[cur] = True
        order.append(cur)
    return torch.tensor(order, dtype=torch.long, device=A.device)


def block_local_order(A: torch.Tensor, block: int = 128, method: str = "nn") -> torch.Tensor:
    """Route within each Hadamard block only, preserving the transform structure."""
    n = A.shape[0]
    perm = torch.empty(n, dtype=torch.long, device=A.device)
    fn = nn_path_order if method == "nn" else prim_mst_order
    for s in range(0, n, block):
        e = min(s + block, n)
        local = fn(A[s:e, s:e])
        perm[s:e] = s + local
    return perm
