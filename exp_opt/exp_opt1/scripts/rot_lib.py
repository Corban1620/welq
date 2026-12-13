"""Shared rotation-folding helpers for Stage 1.

All folds are lossless in the full-precision model:

  RMSNorm gain is absorbed into the following linear, making the norm gain-free.
  Since rms(Rx) = rms(x) for orthogonal R, gain-free RMSNorm commutes with R.

  R1 rotates the residual stream. R2_l is head-wise (num_key_value_heads) and is
  applied to the V -> O pair only.

No online rotation is added to the model at inference; this module only rewrites
weights. During optimisation the same maths is used functionally so autograd can
reach R1/R2.
"""
import math
import sys
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rotation construction / optimisation
# ---------------------------------------------------------------------------

def hadamard(n: int) -> torch.Tensor:
    """Sylvester Hadamard, flat n x n, for power-of-two n."""
    assert n > 0 and (n & (n - 1)) == 0, "hadamard size must be a power of two"
    h = torch.tensor([[1.0]])
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1),
                       torch.cat([h, -h], dim=1)], dim=0)
    # Sylvester Hadamard satisfies H H^T = n I; divide by sqrt(n) so R is orthogonal.
    return (h / (n ** 0.5)).contiguous()


def init_rotations(config, device="cpu", seed=0, dtype=torch.float32):
    """Random Hadamard x random sign vectors, one global R1 and per-layer R2."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    d = int(config.hidden_size)
    hd = getattr(config, "head_dim", None) or d // int(config.num_attention_heads)
    n_kv = int(config.num_key_value_heads)
    nl = int(config.num_hidden_layers)

    def random_had(n):
        h = hadamard(n)
        s_row = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
        s_col = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
        return (s_row[:, None] * h * s_col[None, :]).to(device=device, dtype=dtype)

    r1 = random_had(d)
    r2 = torch.stack([torch.stack([random_had(hd) for _ in range(n_kv)], dim=0)
                      for _ in range(nl)], dim=0)
    return {"R1": r1, "R2": r2, "head_dim": hd, "num_kv_heads": n_kv,
            "hidden_size": d, "num_layers": nl, "seed": int(seed)}


def ensure_rotation_metadata(R: dict, cfg):
    """Fill shape metadata if a checkpoint saved only the tensors."""
    d = int(cfg.hidden_size)
    hd = getattr(cfg, "head_dim", None) or d // int(cfg.num_attention_heads)
    R.setdefault("head_dim", int(hd))
    R.setdefault("num_kv_heads", int(cfg.num_key_value_heads))
    R.setdefault("hidden_size", d)
    R.setdefault("num_layers", int(cfg.num_hidden_layers))
    R.setdefault("seed", 0)
    return R


def cayley_step(R: torch.Tensor, grad: torch.Tensor, lr: float, iters: int = 8):
    """One Cayley-SGD retraction on the Stiefel manifold (SpinQuant eq. 3-4).

    R' = (I - aY/2)^-1 (I + aY/2) R,  Y = Ghat - Ghat.T,
    Ghat = G R^T - 1/2 R R^T G R^T. The inverse is applied by fixed point.
    """
    with torch.no_grad():
        Rt = R.T
        G = grad.to(R.dtype)
        Ghat = G @ Rt - 0.5 * R @ (Rt @ G @ Rt)
        Y = Ghat - Ghat.T
        a = float(lr)
        eye = torch.eye(R.shape[0], device=R.device, dtype=R.dtype)
        rhs = (eye + (a / 2.0) * Y) @ R
        M = eye - (a / 2.0) * Y
        try:
            X = torch.linalg.solve(M, rhs)
        except torch.linalg.LinAlgError:
            # Skew Y makes I - aY/2 nonsingular for finite a; fall back to a damped step.
            X = torch.linalg.solve(eye - (a / 4.0) * Y,
                                   (eye + (a / 4.0) * Y) @ R)
        if torch.isfinite(X).all():
            R.copy_(X)
        else:
            print("WARNING: Cayley step produced non-finite values; rotation left unchanged",
                  file=sys.stderr)


def fake_quant_ste(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Uniform rounding with a straight-through gradient (Stage 1 screening proxy)."""
    if bits >= 16:
        return w
    with torch.no_grad():
        amax = 0.0
        for a in range(0, w.shape[0], 4096):
            amax = max(amax, w[a:a + 4096].detach().abs().amax().item())
        scale = max(amax / (2 ** (bits - 1) - 1), 1e-8)
    chunks = []
    for a in range(0, w.shape[0], 4096):
        c = w[a:a + 4096]
        q = (c / scale).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * scale
        chunks.append(c + (q - c).detach())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Config / module discovery
# ---------------------------------------------------------------------------

def model_parts(model):
    """HF Qwen3ForCausalLM -> (base_model, layers, final_norm, lm_head, embedding)."""
    base = getattr(model, "model", model)
    return base, list(base.layers), base.norm, model.lm_head, base.embed_tokens


def ensure_untied(model):
    """Untie lm_head from embed_tokens before folding the final RMSNorm gain."""
    _, _, _, lm_head, embed = model_parts(model)
    tied = getattr(model.config, "tie_word_embeddings", False)
    same = (lm_head.weight.data_ptr() == embed.weight.data_ptr())
    if tied or same:
        lm_head.weight = torch.nn.Parameter(lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
        return True
    return False


# ---------------------------------------------------------------------------
# Functional folds (used by optimiser; gradients flow to R)
# ---------------------------------------------------------------------------

def _scale_rows(w: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return w * gain.to(w.dtype).unsqueeze(0)


def folded_weight(kind: str, base_w: torch.Tensor, R: dict, cfg,
                  norm_gain: torch.Tensor | None = None,
                  layer_idx: int | None = None,
                  fake_bits: int = 16) -> torch.Tensor:
    """Compute the effective linear weight for one fold kind.

    Shapes: base_w is (out_features, in_features). R['R1'] is (d,d);
    R['R2'] is (n_kv, head_dim, head_dim).
    """
    R1 = R["R1"].to(device=base_w.device, dtype=base_w.dtype)
    R2_all = R["R2"]
    # Per-layer R2_l: (num_layers, num_kv_heads, head_dim, head_dim).
    R2 = (R2_all[layer_idx] if R2_all.ndim == 4 else R2_all[0]).to(
        device=base_w.device, dtype=base_w.dtype)
    hd = int(R["head_dim"])
    n_kv = int(R["num_kv_heads"])
    n_q = int(cfg.num_attention_heads)
    groups = n_q // n_kv
    d = int(cfg.hidden_size)

    if kind == "q":
        w = _scale_rows(base_w, norm_gain) @ R1.T
    elif kind == "k":
        w = _scale_rows(base_w, norm_gain) @ R1.T
    elif kind == "v":
        # v_proj output: (n_kv * hd, d) -> rotate each KV head by R2_j.
        w = _scale_rows(base_w, norm_gain) @ R1.T
        w = w.view(n_kv, hd, d)
        w = torch.einsum("jab,jbd->jad", R2, w).reshape(n_kv * hd, d)
    elif kind == "o":
        # o_proj input: (d, n_q * hd). Query head h reads KV head h // groups.
        w = base_w.view(d, n_q, hd)
        slices = [R1 @ w[:, h, :] @ R2[h // groups].T for h in range(n_q)]
        w = torch.stack(slices, dim=1).reshape(d, n_q * hd)
    elif kind == "gate":
        w = _scale_rows(base_w, norm_gain) @ R1.T
    elif kind == "up":
        w = _scale_rows(base_w, norm_gain) @ R1.T
    elif kind == "down":
        w = R1 @ base_w
    elif kind == "lm_head":
        w = _scale_rows(base_w, norm_gain) @ R1.T
    elif kind == "embed":
        # Embedding rows E -> E R1^T so embedding output is R1 x.
        w = base_w @ R1.T
    else:
        raise ValueError(f"unknown fold kind {kind}")

    return fake_quant_ste(w, fake_bits)


def iter_linear_targets(model):
    """Yield (module, kind, layer_idx, norm_module) for every folded linear."""
    _, layers, final_norm, lm_head, embed = model_parts(model)
    yield embed, "embed", None, None
    for li, layer in enumerate(layers):
        norm1 = layer.input_layernorm
        norm2 = layer.post_attention_layernorm
        attn = layer.self_attn
        mlp = layer.mlp
        yield attn.q_proj, "q", li, norm1
        yield attn.k_proj, "k", li, norm1
        yield attn.v_proj, "v", li, norm1
        yield attn.o_proj, "o", li, None
        yield mlp.gate_proj, "gate", li, norm2
        yield mlp.up_proj, "up", li, norm2
        yield mlp.down_proj, "down", li, None
    yield lm_head, "lm_head", None, final_norm


def patch_for_optimisation(model, R: dict, cfg, fake_bits: int = 16):
    """Replace target linear forwards with functional rotated-weight forwards.

    Returns a restore() callable. Norm gains are set to 1 because they are
    absorbed into the following linear's weight.
    """
    ensure_untied(model)
    bases = {}
    norms = {}
    for mod, kind, li, norm in iter_linear_targets(model):
        bases[id(mod)] = mod.weight.detach().clone()
        if norm is not None and id(norm) not in norms:
            norms[id(norm)] = (norm, norm.weight.detach().clone())
    for norm, _ in norms.values():
        with torch.no_grad():
            norm.weight = torch.nn.Parameter(torch.ones_like(norm.weight))

    originals = {}

    def make_forward(mod, kind, li, norm):
        def forward(x, *args, **kwargs):
            gain = norm.weight if norm is not None else None
            w = folded_weight(kind, bases[id(mod)], R, cfg, gain, li, fake_bits)
            if kind == "embed":
                # Embedding is called with token IDs, not a one-hot dense input.
                return F.embedding(x, w)
            return F.linear(x, w, mod.bias)
        return forward

    for mod, kind, li, norm in iter_linear_targets(model):
        originals[id(mod)] = mod.forward
        mod.forward = make_forward(mod, kind, li, norm)

    def restore():
        for mod, kind, li, norm in iter_linear_targets(model):
            mod.forward = originals[id(mod)]
        for norm, w in norms.values():
            with torch.no_grad():
                norm.weight.copy_(w)

    return restore


def materialise(model, R: dict, cfg, device: str = "cpu"):
    """Permanently fold rotations into the HF checkpoint (no fake quant).

    device="cpu" for 8B (no room for a second full-size weight copy on the GPU);
    device="cuda" for small proxies where GPU matmuls are far faster.
    """
    ensure_untied(model)
    R_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in R.items()}
    for mod, kind, li, norm in iter_linear_targets(model):
        with torch.no_grad():
            base_w = mod.weight.detach().to(device).clone()
            gain = norm.weight.detach().to(device) if norm is not None else None
            w = folded_weight(kind, base_w, R_dev, cfg, gain, li, fake_bits=16)
            mod.weight.data = w.detach().to(device=mod.weight.device,
                                            dtype=mod.weight.dtype).contiguous()
            del base_w, w
    for mod, kind, li, norm in iter_linear_targets(model):
        if norm is not None:
            with torch.no_grad():
                norm.weight.data = torch.ones_like(norm.weight.detach())
