"""Geometric Recurrent Filter Quantiser (GRFQ), 2.00 bpw.

Two-element continuous register state per row. The 2-bit payload selects a
non-uniform scalar v from a trainable 4-level alphabet; h_next = tanh(A h + B v);
w_hat = C h_next + D v. No LUT, no Viterbi: encoding is a greedy STE-differentiable
sequential pass; decode replays the same algebraic recurrence.
"""
from __future__ import annotations
import math, torch
import torch.nn as nn


class GRFQ(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(torch.randn(2, 2, generator=g) * 0.1 + torch.eye(2) * 0.4)
        self.B = nn.Parameter(torch.randn(2, generator=g) * 0.2)
        self.C = nn.Parameter(torch.randn(2, generator=g) * 0.1 + 0.5)
        self.D = nn.Parameter(torch.tensor(1.0))
        self.lv = nn.Parameter(torch.tensor([-1.5, -0.45, 0.45, 1.5]) + torch.randn(4, generator=g) * 0.05)

    def forward(self, x, ste=True, tau=0.5):
        """x (B,T). Soft (temperature) symbol expectation for differentiable training."""
        B, T = x.shape
        h = torch.zeros(B, 2, device=x.device)
        preds, out = [], []
        lv = self.lv
        for t in range(T):
            base = h @ self.C
            cand = (self.D * lv)[None, :].expand(B, -1)   # (B,4)
            err = (x[:, t:t+1] - base[:, None] - cand).abs()
            idx = err.argmin(-1)
            if ste:
                v = torch.softmax(-err / max(tau, 1e-3), -1).mul(cand).sum(-1)
            else:
                v = cand.gather(1, idx[:, None]).squeeze(-1)
            h = torch.tanh(h @ self.A.T + v[:, None] * self.B[None, :])
            w = h @ self.C + self.D * v
            preds.append(w); out.append(idx)
        return torch.stack(out, 1), torch.stack(preds, 1)

    @torch.no_grad()
    def encode(self, x):
        B, T = x.shape
        h = torch.zeros(B, 2, device=x.device)
        idx = torch.empty(B, T, dtype=torch.int64, device=x.device)
        rec = torch.empty_like(x)
        for t in range(T):
            cand = (self.D * self.lv)[None, :].expand(B, -1)
            err = (x[:, t:t+1] - (h @ self.C)[:, None] - cand[None, :]).abs()
            idx[:, t] = err.argmin(-1)
            v = self.lv[idx[:, t]]
            h = torch.tanh(h @ self.A.T + v[:, None] * self.B[None, :])
            rec[:, t] = h @ self.C + self.D * v
        return idx, rec

    @torch.no_grad()
    def decode(self, idx):
        B, T = idx.shape
        h = torch.zeros(B, 2, device=idx.device)
        rec = torch.empty(B, T, device=idx.device)
        for t in range(T):
            v = self.lv[idx[:, t]]
            h = torch.tanh(h @ self.A.T + v[:, None] * self.B[None, :])
            rec[:, t] = h @ self.C + self.D * v
        return rec


def train(x, steps=300, lr=3e-3, seed=0):
    m = GRFQ(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for it in range(steps):
        tau = max(0.08, 1.0 * (1 - it / steps))
        _, y = m(x, tau=tau)
        loss = (x - y).square().mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            m.A.copy_(torch.tanh(m.A) * 0.95)
            m.lv.copy_(torch.sort(m.lv).values)
    return m


@torch.no_grad()
def gaussian_sqnr(m, x):
    idx, y = m.encode(x)
    y2 = m.decode(idx)
    assert torch.allclose(y, y2, atol=1e-5)
    return -10 * math.log10(float((x - y).square().mean()))
