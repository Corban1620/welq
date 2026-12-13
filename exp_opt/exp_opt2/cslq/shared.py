"""
Cross-matrix sharing: one structure, learned once, used by every tensor.

The three pieces here are deliberately chosen so that inference is unchanged:

1. ``shrink_profiles`` -- per-channel scale/sensitivity profiles are estimated
   from a handful of calibration rows.  Pooling profiles of *the same channel
   layout across layers* (Qwen3-8B has 36 identical residual-stream layers)
   and shrinking each estimate toward the shared prior reduces estimator
   variance at no storage or runtime cost: the result is still one fp16 vector
   per channel, exactly what EXL3 already stores.

2. ``SharedRotation`` -- a single orthogonal basis R for all same-shape
   matrices, trained with Cayley SGD against our lattice fake-quantiser.  R is
   folded into the weights at conversion time (SpinQuant-style placement:
   fold RMSNorm gains into the following linear, rotate the residual stream by
   R, fold R^T into W_q/W_k/W_v, R into W_o and W_down).  No online kernel,
   no extra parameters at inference.

3. ``shared_low_rank`` -- analysis helper for the redundancy claim: fit one
   rank-r subspace to a set of layer/expert matrices and report how much of
   each matrix's energy it captures.  This is a *conversion-time diagnostic*;
   the learned subspace is used to initialise R, never stored at inference.

Everything fits in cache: R is 4096x4096 fp16 (32 MiB, shared once), the
scale prior is 4096 fp16 (8 KiB), the E8P table is 4 KiB.
"""

from __future__ import annotations

import torch

__all__ = ["shrink_profiles", "profile_correlation", "SharedRotation", "shared_low_rank"]


@torch.no_grad()
def shrink_profiles(profiles: torch.Tensor, strength: float = 0.5,
                    robust: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Shrink per-matrix channel profiles toward a shared cross-layer prior.

    profiles: (L, C) with rows indexed by layer (or expert).  Returns
    (shrunk (L,C), prior (C,)).  ``strength=1`` uses only the prior.
    """
    p = profiles.float()
    prior = p.median(dim=0).values if robust else p.mean(dim=0)
    prior = prior / prior.mean().clamp_min(1e-12)
    row = p.mean(dim=1, keepdim=True).clamp_min(1e-12)
    return (1 - strength) * (p / row) + strength * prior.unsqueeze(0), prior


@torch.no_grad()
def profile_correlation(profiles: torch.Tensor) -> float:
    """Mean off-diagonal correlation between layer profiles (evidence for sharing)."""
    p = profiles.float()
    p = p - p.mean(dim=1, keepdim=True)
    c = (p @ p.T) / (p.square().sum(dim=1, keepdim=True).clamp_min(1e-12))
    n = c.shape[0]
    if n < 2:
        return 0.0
    return float((c.sum() - c.diagonal().sum()) / (n * (n - 1)))


class SharedRotation:
    """One orthogonal d-by-d basis shared across all matrices of a shape class.

    Parameters are a skew-symmetric A; R = (I - A/2)^-1 (I + A/2) (Cayley
    transform), so R is exactly orthogonal for any A.  The objective is the
    lattice fake-quant distortion of the rotated weights with a
    straight-through estimator -- not a generic weight MSE.
    """

    def __init__(self, dim: int, init: str = "hadamard", seed: int = 0):
        if init != "hadamard":
            raise ValueError("only Hadamard initialisation is supported")
        d = dim
        # Sylvester Hadamard for powers of two; pad to a power of two otherwise.
        p = 1
        while p < d:
            p <<= 1
        h = torch.tensor([[1.0]])
        while h.shape[0] < p:
            h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
        g = torch.Generator().manual_seed(seed)
        signs = torch.where(torch.rand(d, d, generator=g) > 0.5, 1.0, -1.0)
        self.register_R(h[:d, :d] * signs / d ** 0.5)

    def register_R(self, R: torch.Tensor) -> None:
        self.dim = R.shape[0]
        # Solve A = 2 (R - I) (R + I)^-1 from the current R (skew part).
        q = (R - torch.eye(self.dim)) @ torch.linalg.inv(R + torch.eye(self.dim))
        self.A = (0.5 * (q - q.T)).clone().requires_grad_(True)

    def forward(self) -> torch.Tensor:
        I = torch.eye(self.dim, dtype=self.A.dtype)
        return torch.linalg.solve(I - 0.5 * self.A, I + 0.5 * self.A)

    def fit(self, weights: list[torch.Tensor], quant_fn, steps: int = 20,
            lr: float = 1.5, batch_per_step: int = 4, seed: int = 0) -> float:
        """Cayley SGD against fake-quant distortion.

        quant_fn(rotated_weights) -> reconstructed weights; the gradient flows
        through the reconstruction error with a straight-through estimator.
        """
        opt = torch.optim.SGD([self.A], lr=lr)
        g = torch.Generator().manual_seed(seed)
        loss_last = 0.0
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            R = self.forward()
            w = weights[torch.randint(len(weights), (batch_per_step,), generator=g)]
            wr = w @ R
            q = quant_fn(wr)
            # STE: gradient of quantisation w.r.t. its input is the identity.
            loss = (q - wr).square().mean()
            loss.backward()
            with torch.no_grad():
                self.A.copy_(0.5 * (self.A.grad - self.A.grad.T))  # project to skew
            opt.step()
            loss_last = float(loss.detach())
        return loss_last

    def fold_input(self, weight: torch.Tensor) -> torch.Tensor:
        """Change a linear's input basis to R^T x: W' = W R."""
        return weight @ self.forward()

    def fold_output(self, weight: torch.Tensor) -> torch.Tensor:
        """Change a linear's output basis to R y: W' = R^T W."""
        return self.forward().T @ weight


@torch.no_grad()
def shared_low_rank(weights: list[torch.Tensor], rank: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit one rank-r subspace to a set of same-shape matrices.

    Returns (basis (k, r), captured_energy_per_matrix (L,)).  Useful as a
    conversion-time diagnostic of cross-layer/expert redundancy and as an
    initialisation signal for ``SharedRotation``.
    """
    mats = torch.stack([w.reshape(w.shape[0], -1).float() for w in weights])
    k = mats.shape[1]
    # Whiten by mean matrix energy so layers with larger norms don't dominate.
    norm = mats.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    flat = (mats / norm).reshape(-1, k)
    _, s, vh = torch.linalg.svd(flat, full_matrices=False)
    basis = vh[:rank].T.contiguous()
    proj = (mats / norm) @ basis
    frac = (proj.square().sum(dim=(1, 2)) / (mats / norm).square().sum(dim=(1, 2)))
    return basis, frac
