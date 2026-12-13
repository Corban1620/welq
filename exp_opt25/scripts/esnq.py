"""Event-Driven Spiking Neural Quantiser (ESNQ), exact 2.00 bpw.

A 2-element LIF membrane integrates a 2-bit spike train: s_t in {0,1,2,3}
(32 bits per 16 weights). v_next = decay*v + w_in*s_t, output = c*v_next + d*s_t.
Spikes are trained with a surrogate-gradient (soft threshold) pass; decode
replays the same event loop from stored spike amplitudes. No CUDA.
"""
from __future__ import annotations
import math, torch
import torch.nn as nn


class ESNQ(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.decay = nn.Parameter(torch.tensor([0.7, 0.5]))
        self.win = nn.Parameter(torch.randn(2, 4, generator=g) * 0.2)
        self.c = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.d = nn.Parameter(torch.tensor(1.0))
        self.amp = nn.Parameter(torch.tensor([-1.5, -0.45, 0.45, 1.5]))

    def forward(self, x, tau=0.5):
        B, T = x.shape
        v = torch.zeros(B, 2, device=x.device)
        out = []
        for t in range(T):
            base = (v * torch.sigmoid(self.decay * 5))[..., None]  # (B,2,1)
            cand = (self.d * self.amp)[None, None, :]              # (1,1,4)
            score = -(x[:, t:t+1, None] - (v * self.c).sum(-1)[:, None, None] - (self.win[None] * cand)).abs()
            soft = torch.softmax(score / max(tau, 1e-3), -1)       # (B,2,4)
            s = soft.sum(1)                                         # (B,4)
            current = s @ self.win.T
            v = v * torch.sigmoid(self.decay * 5) + current
            out.append((v * self.c).sum(-1) + self.d * (s * self.amp).sum(-1))
        return torch.stack(out, 1)

    @torch.no_grad()
    def encode(self, x):
        B, T = x.shape
        v = torch.zeros(B, 2, device=x.device)
        idx = torch.empty(B, T, dtype=torch.int64, device=x.device)
        rec = torch.empty_like(x)
        decay = torch.sigmoid(self.decay.detach() * 5)
        amp = (self.d.detach() * self.amp.detach())
        for t in range(T):
            base = (v * decay @ self.c.detach())
            err = (x[:, t:t+1] - base[:, None] - amp[None, :]).abs()
            idx[:, t] = err.argmin(-1)
            s = torch.nn.functional.one_hot(idx[:, t], 4).float()
            v = v * decay + s @ self.win.detach().T
            rec[:, t] = v @ self.c.detach() + (s * amp).sum(-1)
        return idx, rec

    @torch.no_grad()
    def decode(self, idx):
        B, T = idx.shape
        v = torch.zeros(B, 2, device=idx.device)
        rec = torch.empty(B, T, device=idx.device)
        decay = torch.sigmoid(self.decay.detach() * 5)
        amp = (self.d.detach() * self.amp.detach())
        for t in range(T):
            s = torch.nn.functional.one_hot(idx[:, t], 4).float()
            v = v * decay + s @ self.win.detach().T
            rec[:, t] = v @ self.c.detach() + (s * amp).sum(-1)
        return rec


def train(x, steps=400, lr=2e-3, seed=0):
    m = ESNQ(seed); opt = torch.optim.Adam(m.parameters(), lr=lr)
    for it in range(steps):
        tau = max(0.1, 1.0 * (1 - it / steps))
        y = m(x, tau)
        loss = (x - y).square().mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m


@torch.no_grad()
def gaussian_sqnr(m, x):
    idx, y = m.encode(x); y2 = m.decode(idx)
    assert torch.allclose(y, y2, atol=1e-4)
    return -10 * math.log10(float((x - y).square().mean()))
