"""State Space Model Quantiser (SSMQ), 2.00 bpw.

A linear SSM hidden state h_t = A h_{t-1} + B q_{t-1} (d_state=8) predicts the
current weight from past stored 2-bit symbols. Only the residual quantisation
index is stored. Decode replays the same recurrence from the stored symbols:
pure associative-scan / tensor arithmetic, no codebook or Viterbi.
"""
from __future__ import annotations
import math, torch


LM = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])
EDGE = torch.tensor([-0.9816, 0.0, 0.9816])


def quant4(v):
    idx = torch.bucketize(v.contiguous(), EDGE.to(v.device))
    return idx, LM.to(v.device)[idx]


@torch.no_grad()
def scan(A, b, h0=None):
    """Parallel Hillis-Steele associative scan for h_t = A h_{t-1} + b_t.
    A (d,d), b (B,T,d) -> h (B,T+1,d) inclusive of h0."""
    B, T, d = b.shape
    dev = b.device
    a = torch.linalg.matrix_power(A.to(dev), 0).expand(B, T, d, d).contiguous()
    # state element: (M, v) with h_t = M h_0 + v; initial pair per step: (A, b_t)
    M = a.clone(); v = b.clone()
    step = 1
    while step < T:
        M2 = torch.matmul(M[:, step:], M[:, :-step])
        v2 = v[:, step:] + torch.einsum("btde,bte->btd", M[:, step:], v[:, :-step])
        M = torch.cat([M[:, :step], M2], 1)
        v = torch.cat([v[:, :step], v2], 1)
        step *= 2
    h0 = torch.zeros(B, d, device=dev) if h0 is None else h0
    h = torch.cat([h0[:, None, :], v], 1)
    return h[:, :T]


class SSMQ:
    def __init__(self, d_state=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        A = torch.rand(d_state, d_state, generator=g) - 0.5
        A = 0.8 * A / d_state ** 0.5
        self.A = A
        self.B = torch.randn(d_state, generator=g) * 0.3
        self.C = torch.zeros(d_state)

    @torch.no_grad()
    def predict(self, q):
        h = scan(self.A, q[..., None].float() * self.B.to(q.device))
        return torch.einsum("btd,d->bt", h, self.C.to(q.device))

    @torch.no_grad()
    def fit(self, x, rounds=8, ridge=1e-2):
        """Alternating least squares: predictor C from residual, q from prediction."""
        B, T = x.shape
        q = quant4(x)[1]
        for _ in range(rounds):
            h = scan(self.A, q[..., None].float() * self.B)
            target = (x - q).float()
            F = h.reshape(-1, self.A.shape[0])
            M = F.T @ F + ridge * torch.eye(F.shape[1])
            rhs = F.T @ target.reshape(-1)
            try: self.C = torch.linalg.solve(M, rhs)
            except torch._C._LinAlgError: self.C = torch.linalg.pinv(M) @ rhs
            p = torch.einsum("btd,d->bt", h, self.C)
            q = quant4((x - p).float())[1]
        return self

    @torch.no_grad()
    def encode(self, x):
        p = torch.zeros_like(x)
        q = torch.empty_like(x)
        # sequential residual coding (parallel scan is used in fit/training)
        h = torch.zeros(x.shape[0], self.A.shape[0])
        for t in range(x.shape[1]):
            pred = h @ self.C
            idx, q[:, t] = quant4(x[:, t] - pred)
            h = h * 0 + (h @ self.A.T) + q[:, t:t+1] * self.B[None, :]
        return q, q + self.predict(q)


@torch.no_grad()
def gaussian_sqnr(model, x):
    _, y = model.encode(x)
    return -10 * math.log10(float((x - y).square().mean()))
