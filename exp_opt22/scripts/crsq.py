"""Cellular Resonant Soliton Quantiser (CRSQ), 2.00 bpw.

Each row is a discrete nonlinear wave medium with a 2-element continuous
register h. A 2-bit payload injects a localised soliton impulse; the state
evolves by a Sine-Gordon-like update h += a*sin(b*h) + c*v, accumulating
phase context. Reconstruction is a linear readout of h and v. Training uses
a temperature-annealed soft impulse expectation; decode replays the same
nonlinear loop from stored impulses. No LUT, no Viterbi, no CUDA.
"""
from __future__ import annotations
import math, torch
import torch.nn as nn


class CRSQ(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.a = nn.Parameter(torch.tensor([0.25, -0.15]) + torch.randn(2, generator=g) * 0.02)
        self.b = nn.Parameter(torch.tensor([1.0, -1.0]) + torch.randn(2, generator=g) * 0.05)
        self.c = nn.Parameter(torch.tensor([0.35, 0.25]) + torch.randn(2, generator=g) * 0.02)
        self.d = nn.Parameter(torch.tensor([0.6, 0.4]))
        self.e = nn.Parameter(torch.tensor(1.0))
        self.lv = nn.Parameter(torch.tensor([-1.5, -0.45, 0.45, 1.5]))

    def forward(self, x, tau=0.5):
        B, T = x.shape
        h = torch.zeros(B, 2, device=x.device)
        out = []
        for t in range(T):
            cand = self.e * self.lv[None, :].expand(B, -1)
            err = (x[:, t:t + 1] - (h @ self.d)[:, None] - cand).abs()
            v = torch.softmax(-err / max(tau, 1e-3), -1).mul(cand).sum(-1)
            h = h + torch.sin(self.b[None, :] * h) * self.a[None, :] + v[:, None] * self.c[None, :]
            h = torch.tanh(h)
            out.append(h @ self.d + self.e * v)
        return torch.stack(out, 1)

    @torch.no_grad()
    def encode(self, x):
        B, T = x.shape
        h = torch.zeros(B, 2, device=x.device)
        idx = torch.empty(B, T, dtype=torch.int64, device=x.device)
        rec = torch.empty_like(x)
        cand = (self.e * self.lv).detach()
        for t in range(T):
            err = (x[:, t:t + 1] - (h @ self.d)[:, None] - cand[None, :]).abs()
            idx[:, t] = err.argmin(-1)
            v = cand[idx[:, t]]
            h = h + torch.sin(self.b.detach()[None, :] * h) * self.a.detach()[None, :] + v[:, None] * self.c.detach()[None, :]
            h = torch.tanh(h)
            rec[:, t] = h @ self.d.detach() + self.e.detach() * v
        return idx, rec

    @torch.no_grad()
    def decode(self, idx):
        B, T = idx.shape
        h = torch.zeros(B, 2, device=idx.device)
        rec = torch.empty(B, T, device=idx.device)
        a, b, c, d, e, lv = (p.detach() for p in (self.a, self.b, self.c, self.d, self.e, self.lv))
        for t in range(T):
            v = e * lv[idx[:, t]]
            h = h + torch.sin(b[None, :] * h) * a[None, :] + v[:, None] * c[None, :]
            h = torch.tanh(h)
            rec[:, t] = h @ d + e * v
        return rec


def train(x, steps=400, lr=2e-3, seed=0):
    m = CRSQ(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for it in range(steps):
        tau = max(0.1, 1.0 * (1 - it / steps))
        y = m(x, tau)
        loss = (x - y).square().mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            m.lv.copy_(torch.sort(m.lv).values)
    return m


@torch.no_grad()
def gaussian_sqnr(m, x):
    idx, y = m.encode(x)
    y2 = m.decode(idx)
    assert torch.allclose(y, y2, atol=1e-4)
    return -10 * math.log10(float((x - y).square().mean()))
