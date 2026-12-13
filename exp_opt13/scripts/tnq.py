"""Tensor Network Quantiser (TNQ): finite MPS with physical 2-bit index.

Virtual bond chi=4/8; core tensors A[c] (chi x chi) are tied across the layer.
State h_{t+1} = A[c_t] h_t; output q_t = C h_t. Cores are optimised by ALS
sweeps: ridge least squares on contracted bond states, then re-quantise the
residual into 4-level symbols. Decode replays the same tensor recurrence.
"""
from __future__ import annotations
import math, torch

LM = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])
EDGE = torch.tensor([-0.9816, 0.0, 0.9816])


def quant4(v):
    return torch.bucketize(v.contiguous(), EDGE.to(v.device))


class TNQ:
    def __init__(self, chi=4, seed=0, period=16):
        g = torch.Generator().manual_seed(seed)
        self.chi = chi
        self.A = torch.randn(4, chi, chi, generator=g) * 0.2
        self.C = torch.randn(chi, generator=g) * 0.3
        self.h0 = torch.zeros(chi)
        self.period = period

    @torch.no_grad()
    def states(self, c):
        B, T = c.shape
        h = self.h0[None, :].expand(B, -1).clone()
        out = torch.empty((B, T, self.chi))
        for t in range(T):
            out[:, t] = h
            h = torch.einsum("bc,bij->bj", h, self.A[c[:, t]])
        return out

    @torch.no_grad()
    def output(self, c):
        H = self.states(c)
        return torch.einsum("bti,i->bt", H, self.C)

    @torch.no_grad()
    def fit(self, x, sweeps=8, ridge=1e-2):
        B, T = x.shape
        c = quant4(x)
        for _ in range(sweeps):
            H = self.states(c)
            # solve A[c] mapping h_t -> h_{t+1}
            for k in range(4):
                sel = (c[:, :-1] == k)
                X = H[:, :-1][sel]                 # (N,chi)
                Y = H[:, 1:][sel]
                if X.shape[0] < 4: continue
                M = X.T @ X + ridge * torch.eye(self.chi)
                rhs = X.T @ Y
                try: self.A[k] = torch.linalg.solve(M, rhs).T
                except torch._C._LinAlgError: self.A[k] = (torch.linalg.pinv(M) @ rhs).T
            # solve C mapping h_t -> x_t
            F = H.reshape(-1, self.chi)
            M = F.T @ F + ridge * torch.eye(self.chi)
            rhs = F.T @ x.reshape(-1)
            try: self.C = torch.linalg.solve(M, rhs)
            except torch._C._LinAlgError: self.C = torch.linalg.pinv(M) @ rhs
            p = self.output(c)
            c = quant4(x - p)
        return self

    @torch.no_grad()
    def encode(self, x):
        # sequential residual coding with tensor recurrence
        B, T = x.shape
        h = self.h0[None, :].expand(B, -1).clone()
        c = torch.empty((B, T), dtype=torch.int64)
        q = torch.empty_like(x)
        for t in range(T):
            pred = h @ self.C
            c[:, t] = quant4(x[:, t] - pred)
            q[:, t] = LM.to(x.device)[c[:, t]]
            h = torch.einsum("bc,bij->bj", h, self.A[c[:, t]])
        return c, q + self.output(c)


@torch.no_grad()
def gaussian_sqnr(m, x):
    _, y = m.encode(x)
    return -10 * math.log10(float((x - y).square().mean()))
