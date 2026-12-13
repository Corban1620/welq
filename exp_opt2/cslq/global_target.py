"""
Global KL target: which output channels actually move the final answer.

EXL3's local Hessian answers "which perturbation of this layer's output is
large at this layer's input".  That is a proxy.  This module computes a cheap
*global* proxy instead: the second moment of the KL/CE score at the final
logits, projected through the model's linear maps only.  No autograd graph, no
backpropagation through nonlinearities, no activation replay -- just two
matrix products per tensor.

Construction
------------
For teacher logits z_t and target token y_t (both cached from a paired eval
pass), the CE/KL score is g_t = softmax(z_t) - onehot(y_t).  A rank-r random
projection P of the vocabulary gives z_t = P^T g_t (r ~ 8..16), so the score
second moment C = (1/T) sum_t z_t z_t^T is r x r instead of V x V.

For a linear tensor whose output feeds the residual stream (o_proj, down_proj,
and approximately q/k/v), the per-output-channel global sensitivity is

    s = diag(W_out^T C W_out) / mean,     W_out: lm_head weight (V, d)

which costs (V x r) @ (r x d), i.e. ~10 GMAC for Qwen3-8B at r=16, once for the
whole model.  For MLP gate/up outputs (intermediate width m), push s through
down_proj by an energy map s_mlp = (down_proj.square().T @ s_res), another
cheap (m x d) matvec.  Every resulting vector is consumed by EXL3's existing
``out_sensitivity`` / ``out_hessian_diag`` hooks in ``regularize``, which set
the per-channel fp16 scales so that quantization error is steered away from
globally important channels.

The approximation ignores attention/normalisation nonlinearities; it is a
sensitivity *prior*, not an exact gradient.  Its value is that it is global,
one-shot, and cheap enough to run before conversion without slowing LDLQ.
"""

from __future__ import annotations

from pathlib import Path

import torch

__all__ = [
    "logit_scores", "score_sketch", "residual_sensitivity",
    "propagate_mlp_sensitivity", "GlobalTarget", "normalise",
]


def normalise(s: torch.Tensor, floor: float = 1e-3) -> torch.Tensor:
    """Mean-one, floored sensitivity vector (EXL3 expects a positive vector)."""
    s = s.to(torch.float64).clamp_min_(0.0)
    m = s.mean()
    if not torch.isfinite(m) or m <= 0:
        return torch.ones_like(s, dtype=torch.float32)
    return ((s / m).clamp_min(floor)).to(torch.float32)


@torch.no_grad()
def logit_scores(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """d(CE)/d(logits) = softmax(logits) - onehot(target), shape (T, V).

    logits: (T, V) fp16/bf16/float; input_ids: (T+1,) token ids (the logits at
    position t predict token t+1, matching exp_opt1's paired evaluator).
    """
    p = logits.float().softmax(dim=-1)
    target = input_ids[1:1 + p.shape[0]].to(p.device)
    p.scatter_add_(1, target.unsqueeze(1), torch.full_like(p, -1.0))
    return p


@torch.no_grad()
def score_sketch(scores: torch.Tensor, rank: int = 16, seed: int = 0,
                 chunk: int = 8) -> torch.Tensor:
    """Rank-r second moment C = (1/T) sum_t (P^T g_t)(P^T g_t)^T, shape (r, r).

    scores: (T, V).  P is a fixed seeded Gaussian matrix, so C is deterministic
    and identical for every candidate model (paired evaluation contract).
    """
    T, V = scores.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    P = torch.randn(V, rank, generator=gen, dtype=torch.float32) / (rank ** 0.5)
    C = torch.zeros((rank, rank), dtype=torch.float64)
    for s in range(0, T, chunk):
        g = scores[s:s + chunk].float().to(P.device)
        z = g @ P.to(g.device)
        C += (z.double().T @ z.double())
    return (C / max(T, 1)).to(torch.float32)


@torch.no_grad()
def residual_sensitivity(head_weight: torch.Tensor, C: torch.Tensor,
                         rank: int = 16, seed: int = 0, chunk: int = 2048) -> torch.Tensor:
    """diag(W^T C W) for the lm_head, shape (d,).  W: (V, d), C: (r, r).

    C is the rank-r sketch of the logit score, built with the same seeded P;
    reconstructing P costs only V*r floats (~10 MB for a 152k vocab at r=16).
    The V-by-V covariance is never formed.
    """
    V, d = head_weight.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    P = (torch.randn(V, rank, generator=gen, dtype=torch.float32) / rank ** 0.5)
    P = P.to(head_weight.device)
    A = torch.zeros((rank, d), dtype=torch.float32, device=P.device)
    Wf = head_weight.float()
    for s in range(0, V, chunk):
        A += P[s:s + chunk].T @ Wf[s:s + chunk]
    Cf = C.float().to(A.device)
    Ch = torch.linalg.cholesky(Cf + torch.eye(rank, dtype=Cf.dtype, device=Cf.device) * 1e-6)
    B = Ch.T @ A
    return B.double().square().sum(dim=0)


@torch.no_grad()
def propagate_mlp_sensitivity(down_weight: torch.Tensor, s_res: torch.Tensor) -> torch.Tensor:
    """Push a residual-channel sensitivity through a down_proj (m -> d).

    s_mlp_j = sum_i W[i, j]^2 * s_res_i  (energy-preserving diagonal map).
    """
    return down_weight.float().square().T @ s_res.float()


class GlobalTarget:
    """One-shot, model-wide KL sensitivity table for a dense transformer.

    Call ``from_teacher`` once with cached logits and a weight accessor, then
    query ``sensitivity(key)`` for every tensor during conversion.  All results
    are mean-one vectors that can be handed straight to EXL3's
    ``quant_args["out_sensitivity"]``.
    """

    def __init__(self, s_res: torch.Tensor, mlp_down: dict[str, torch.Tensor] | None = None,
                 rank: int = 16, seed: int = 0):
        self.s_res = normalise(s_res)
        self.rank = rank
        self.seed = seed
        self.mlp_down = mlp_down or {}
        self._cache: dict[str, torch.Tensor] = {}

    @classmethod
    def from_teacher(cls, logits_dir: str | Path, head_weight: torch.Tensor,
                     rank: int = 16, seed: int = 0, max_windows: int | None = None,
                     mlp_down: dict[str, torch.Tensor] | None = None) -> "GlobalTarget":
        """Load exp_opt1-style teacher_*.pt windows and build the sketch."""
        paths = sorted(Path(logits_dir).glob("teacher_*.pt"))
        if not paths:
            raise FileNotFoundError(f"no teacher_*.pt in {logits_dir}")
        if max_windows is not None:
            paths = paths[:max_windows]
        g_chunks = []
        for p in paths:
            o = torch.load(p, map_location="cpu", weights_only=False)
            g_chunks.append(logit_scores(o["logits"], o["input_ids"]))
        scores = torch.cat(g_chunks, dim=0)
        C = score_sketch(scores, rank=rank, seed=seed)
        s = residual_sensitivity(head_weight, C, rank=rank, seed=seed)
        return cls(s, mlp_down=mlp_down, rank=rank, seed=seed)

    def register_down(self, key: str, weight: torch.Tensor) -> None:
        self.mlp_down[key] = weight
        self._cache.pop(key, None)

    def sensitivity(self, key: str, kind: str = "residual") -> torch.Tensor:
        """Sensitivity for a tensor key.

        kind: 'residual' (o/down/q/k/v), 'mlp' (gate/up, needs a registered
        down_proj for the same layer), or 'flat' (uniform).
        """
        if key in self._cache:
            return self._cache[key]
        if kind == "flat":
            s = torch.ones(1, dtype=torch.float32)
        elif kind == "residual":
            s = self.s_res
        elif kind == "mlp":
            import re
            m = re.search(r"layers\.(\d+)", key)
            layer = m.group(0) if m else ""
            dk = next((k for k in self.mlp_down if layer and layer in k), None)
            if dk is None:
                s = torch.ones(1, dtype=torch.float32)
            else:
                s = normalise(propagate_mlp_sensitivity(self.mlp_down[dk], self.s_res))
        else:
            raise ValueError(f"unknown kind {kind}")
        self._cache[key] = s
        return s
