"""NemoChonk (Mistral 5) hybrid text model: exact pure-PyTorch reference + streaming store.

Reference semantics match the official HuggingFace ``modeling_nemochonk.py``
(NemoChonk-Nano-95B-A7B-Preview): 3-stream Wide Residual backbone, RMSNorm, Gated
DeltaProduct (GDP) linear attention, NoPE Sparse MQA with DSA top-k indexer, dense
Clamped-ReLU^2 FFN, Latent Shortcut MoE with packed MXFP4 routed experts, and a wide
residual readout followed by a BF16 lm_head with FP32 logits.

All computation is pure PyTorch; weights stream layer-by-layer from source safetensors
shards via ``safetensors.safe_open`` (no pickle loading, no full-model RAM/GPU residency).
"""
from __future__ import annotations

import dataclasses
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# MXFP4 (E2M1 nibbles + UE8M0 block-32 exponent scales), identical to official
# ---------------------------------------------------------------------------
_MXFP4_E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_EXPERT_PACKED_KEYS = (
    "ffn.experts_w1_weight",
    "ffn.experts_w1_scale",
    "ffn.experts_w2_weight",
    "ffn.experts_w2_scale",
)


def dequantize_mxfp4(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize OCP MXFP4 (E2M1 nibbles + UE8M0 block-32 scales).

    Args:
        weight: uint8 tensor [..., N, K // 2]; even index low nibble, odd index high nibble.
        weight_scale: uint8 tensor [..., N, K // 32]; UE8M0 exponent (2^(e - 127)).
        out_dtype: target floating dtype (e.g. torch.bfloat16).
    """
    lut = weight.new_tensor(_MXFP4_E2M1_LUT, dtype=torch.float32)
    lo = lut[(weight & 0x0F).long()]
    hi = lut[((weight >> 4) & 0x0F).long()]
    *prefix, n_out, k_half = weight.shape
    k_in = k_half * 2
    vals = torch.stack((lo, hi), dim=-1).reshape(*prefix, n_out, k_in // 32, 32)
    scale_f32 = torch.exp2(weight_scale.to(torch.float32) - 127.0).unsqueeze(-1)
    return (vals * scale_f32).reshape(*prefix, n_out, k_in).to(out_dtype)


def dequantize_experts_chunked(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    device: Optional[torch.device] = None,
    chunk: int = 8,
) -> torch.Tensor:
    """Dequantize a stacked expert tensor [E, N, K/2] -> [E, N, K] in chunks.

    Used only by the optional ``experts='bf16'`` layer-loading mode. The default
    ``experts='packed'`` mode keeps expert buffers packed in uint8 and dequantizes
    individual selected experts inside the MoE forward pass.
    """
    n_experts, n_out, k_half = weight.shape
    dev = device if device is not None else weight.device
    out = torch.empty((n_experts, n_out, k_half * 2), dtype=out_dtype, device=dev)
    for e0 in range(0, n_experts, chunk):
        e1 = min(n_experts, e0 + chunk)
        w = weight[e0:e1].to(dev)
        s = weight_scale[e0:e1].to(dev)
        out[e0:e1] = dequantize_mxfp4(w, s, out_dtype)
    return out


# ---------------------------------------------------------------------------
# Config + layer pattern parsing
# ---------------------------------------------------------------------------
def parse_hybrid_layer_pattern(pattern: str) -> List[Dict[str, Any]]:
    """Parse Mistral 5 ``hybrid_layer_pattern`` into decoder block specs.

    'M' = GDP linear-attention mixer, '*' = Sparse MQA mixer, '-' = dense FFN
    (attaches to preceding mixer), 'E' = Shortcut MoE FFN (attaches to preceding mixer).
    """
    blocks: List[Dict[str, Any]] = []
    for sublayer_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append(
                {
                    "block_idx": len(blocks),
                    "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                    "mixer_sublayer_idx": sublayer_idx,
                    "ffn_type": "none",
                    "ffn_sublayer_idx": None,
                }
            )
        elif ch in ("-", "E"):
            if not blocks:
                raise ValueError(f"FFN '{ch}' at sublayer {sublayer_idx} has no preceding mixer")
            if blocks[-1]["ffn_type"] != "none":
                raise ValueError(f"Back-to-back FFNs at sublayer {sublayer_idx} in pattern {pattern!r}")
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
        else:
            raise ValueError(f"Unknown character {ch!r} in hybrid_layer_pattern {pattern!r}")
    return blocks


@dataclass
class NemoChonkTextConfig:
    vocab_size: int = 262144
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    unemb_logits_in_fp32: bool = True
    hybrid_layer_pattern: str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    ffn_type: str = "squared_relu"
    squared_relu_tanh_clamp_scale: float = 16.0
    # GDP
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    gdp_decay_lower_bound: Optional[float] = None
    # DSA Sparse MQA indexer
    dsa_topk: int = 2048
    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_norm_eps: float = 1e-6
    # MoE
    moe_num_experts: int = 512
    moe_num_experts_per_tok: int = 10
    moe_routed_scale: float = 3.16
    moe_expert_hidden_dim: int = 4096
    moe_num_shared_experts: int = 1
    moe_expert_latent_dim: int = 768
    moe_expert_latent_rms_norm: bool = True
    moe_shortcut_pos1: bool = True
    moe_router_bias_space: str = "score"
    moe_packed_mxfp4: bool = True
    # Wide residual
    wide_residual_num_streams: int = 3
    wide_residual_max_forget: float = 0.1
    residual_in_fp32: bool = False
    pad_token_id: int = 11
    bos_token_id: int = 1
    eos_token_id: int = 2

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NemoChonkTextConfig":
        if isinstance(d.get("text_config"), dict):
            d = d["text_config"]
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_json(cls, path: Path | str) -> "NemoChonkTextConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @property
    def layer_specs(self) -> List[Dict[str, Any]]:
        return parse_hybrid_layer_pattern(self.hybrid_layer_pattern)

    def layer_counts(self) -> Dict[str, int]:
        specs = self.layer_specs
        return {
            "n_layers": len(specs),
            "n_gdp": sum(s["mixer_type"] == "gdp" for s in specs),
            "n_sparse_mqa": sum(s["mixer_type"] == "sparse_mqa" for s in specs),
            "n_dense": sum(s["ffn_type"] == "dense" for s in specs),
            "n_moe": sum(s["ffn_type"] == "moe" for s in specs),
            "n_no_ffn": sum(s["ffn_type"] == "none" for s in specs),
        }


# ---------------------------------------------------------------------------
# Primitive ops (exact port of official modeling_nemochonk.py)
# ---------------------------------------------------------------------------
def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Clamped ReLU^2 activation: relu(c * tanh(x / c))^2."""
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return F.relu(c).pow(2).to(x.dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """NemoChonkRMSNorm: FP32 normalize, FP32 weight multiply, cast to weight dtype."""
    x_f32 = x.to(weight.dtype).float()
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    out = x_f32 * torch.rsqrt(variance + eps) * weight.float()
    return out.to(weight.dtype)


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    """WideResidualReader: streams [B, T, S, D] -> [B, T, D]."""
    alpha = torch.sigmoid(read_logit.float()).to(streams.dtype)
    return (streams * alpha.view(1, 1, -1, 1)).sum(dim=2)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """WideResidualWriter: streams [B, T, S, D], update [B, T, D] -> [B, T, S, D]."""
    w = (2.0 * torch.sigmoid(write_logit.float())).view(1, 1, -1, 1)
    gamma = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, 1, -1, 1)
    out = gamma * streams.float() + w * update.float().unsqueeze(2)
    return out.to(streams.dtype)


# ---------------------------------------------------------------------------
# Optional hybrid KV / recurrent cache (mirrors official NemoChonkCache)
# ---------------------------------------------------------------------------
class NemoChonkKVCache:
    """Hybrid cache: GDP conv/recurrent states + Sparse MQA/indexer KV per layer."""

    def __init__(self, config: NemoChonkTextConfig):
        self.num_layers = config.num_hidden_layers
        self.conv_states: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.recur_states: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.key_cache: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.value_cache: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.indexer_k_cache: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._seen_tokens: int = 0

    @property
    def is_initialized(self) -> bool:
        return self._seen_tokens > 0

    def has_previous_state(self) -> bool:
        return self._seen_tokens > 0

    def reset(self) -> None:
        self.conv_states = [None] * self.num_layers
        self.recur_states = [None] * self.num_layers
        self.key_cache = [None] * self.num_layers
        self.value_cache = [None] * self.num_layers
        self.indexer_k_cache = [None] * self.num_layers
        self._seen_tokens = 0

    def update_kv(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        indexer_k: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
            self.indexer_k_cache[layer_idx] = indexer_k
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
            self.indexer_k_cache[layer_idx] = torch.cat([self.indexer_k_cache[layer_idx], indexer_k], dim=1)
        return self.key_cache[layer_idx], self.value_cache[layer_idx], self.indexer_k_cache[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        for k in self.key_cache:
            if k is not None:
                return int(k.shape[2])
        return self._seen_tokens


# ---------------------------------------------------------------------------
# Module forwards (weights passed as local state-dict keyed dicts)
# ---------------------------------------------------------------------------
def gdp_forward(
    hidden_states: torch.Tensor,
    w: Dict[str, torch.Tensor],
    cfg: NemoChonkTextConfig,
    cache: Optional[NemoChonkKVCache] = None,
    layer_idx: int = 0,
) -> torch.Tensor:
    """NemoChonkGDP: causal depthwise conv1d + P-step Householder recurrence."""
    bsz, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype

    q0 = F.linear(hidden_states, w["mixer.q_proj.weight"])
    k0 = F.linear(hidden_states, w["mixer.k_proj.weight"])
    v0 = F.linear(hidden_states, w["mixer.v_proj.weight"])
    z = F.linear(hidden_states, w["mixer.o_gate_proj.weight"])
    a = F.linear(hidden_states, w["mixer.decay_proj.weight"])
    b = F.linear(hidden_states, w["mixer.beta_proj.weight"])

    H = cfg.gdp_n_qk_heads
    P = cfg.gdp_num_householder
    Dk = cfg.gdp_qk_head_dim
    Dv = cfg.gdp_v_head_dim
    d_q = H * Dk
    d_k = H * P * Dk
    d_v = H * P * Dv
    d_o = H * Dv

    # Causal depthwise conv1d over concatenated q/k/v + SiLU
    qkv = torch.cat([q0, k0, v0], dim=-1)  # [B, T, d_tot]
    w_conv = torch.cat([w["mixer.q_conv1d"], w["mixer.k_conv1d"], w["mixer.v_conv1d"]], dim=0)
    d_tot = qkv.shape[-1]
    pad_len = cfg.gdp_conv_kernel_size - 1
    x_ch = qkv.transpose(1, 2)  # [B, d_tot, T]

    if cache is not None and cache.conv_states[layer_idx] is not None:
        conv_state = cache.conv_states[layer_idx]
        x_full = torch.cat([conv_state, x_ch], dim=-1)
    else:
        zeros = x_ch.new_zeros((bsz, d_tot, pad_len))
        x_full = torch.cat([zeros, x_ch], dim=-1)

    if cache is not None:
        if pad_len > 0:
            cache.conv_states[layer_idx] = x_full[:, :, -pad_len:].contiguous()
        else:
            cache.conv_states[layer_idx] = x_full[:, :, -1:].contiguous()

    if seq_len == 1:
        # Fast decode path (FP32 accumulation matches F.conv1d closely)
        conv_out = (x_full.float() * w_conv.float().unsqueeze(0)).sum(dim=-1, keepdim=True).to(x_full.dtype)
    else:
        conv_out = F.conv1d(x_full, w_conv.unsqueeze(1), bias=None, stride=1, padding=0, groups=d_tot)

    conv_out = F.silu(conv_out).transpose(1, 2)
    q_tilde, k_tilde, v_tilde = torch.split(conv_out, [d_q, d_k, d_v], dim=-1)

    # Head before Householder axis order
    q = q_tilde.view(bsz, seq_len, H, Dk).float()
    k = k_tilde.view(bsz, seq_len, H, P, Dk).float()
    v = v_tilde.view(bsz, seq_len, H, P, Dv).float()
    beta = torch.sigmoid(b.view(bsz, seq_len, H, P).float())

    # L2 normalize q and k in FP32 (eps = 1e-6) and scale q by Dk^-0.5
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (Dk ** -0.5)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    # Log decay in FP32
    g = -torch.exp(w["mixer.A_log"].float()).view(1, 1, H) * F.softplus(
        a.float() + w["mixer.dt_bias"].float().view(1, 1, H)
    )
    if cfg.gdp_decay_lower_bound is not None:
        g = torch.clamp(g, min=cfg.gdp_decay_lower_bound)
    decay = torch.exp(g)

    if cache is not None and cache.recur_states[layer_idx] is not None:
        state = cache.recur_states[layer_idx].float()
    else:
        state = hidden_states.new_zeros((bsz, H, Dv, Dk), dtype=torch.float32)

    outputs = []
    for t in range(seq_len):
        state = state * decay[:, t, :, None, None]
        for p in range(P):
            kt = k[:, t, :, p, :]  # [B, H, Dk]
            vt = v[:, t, :, p, :]  # [B, H, Dv]
            bt = beta[:, t, :, p, None]  # [B, H, 1]
            pred = torch.matmul(state, kt.unsqueeze(-1)).squeeze(-1)  # [B, H, Dv]
            delta = (vt - pred) * bt
            state = state + delta.unsqueeze(-1) * kt.unsqueeze(-2)
        o_t = torch.matmul(state, q[:, t, :, :].unsqueeze(-1)).squeeze(-1)
        outputs.append(o_t)

    if cache is not None:
        cache.recur_states[layer_idx] = state

    o = torch.stack(outputs, dim=1)  # [B, T, H, Dv]

    # Mamba2-style gated per-head RMSNorm (norm_before_gate = False)
    u = o * F.silu(z.float().view(bsz, seq_len, H, Dv))
    u = u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
    u = (u.reshape(bsz, seq_len, d_o) * w["mixer.o_norm"].float()).to(dtype)
    return F.linear(u, w["mixer.o_proj.weight"])


def sparse_mqa_forward(
    hidden_states: torch.Tensor,
    w: Dict[str, torch.Tensor],
    cfg: NemoChonkTextConfig,
    cache: Optional[NemoChonkKVCache] = None,
    layer_idx: int = 0,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """NemoChonkSparseMQA: NoPE attention with DSA Lightning Indexer top-k."""
    bsz, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    scale = head_dim ** -0.5
    dsa_topk = cfg.dsa_topk
    dsa_n_heads = cfg.dsa_n_heads
    dsa_head_dim = cfg.dsa_head_dim
    dsa_norm_eps = cfg.dsa_norm_eps
    dsa_weight_scale = (dsa_head_dim * dsa_n_heads) ** -0.5

    q = F.linear(hidden_states, w["mixer.q_proj.weight"]).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = F.linear(hidden_states, w["mixer.k_proj.weight"]).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(hidden_states, w["mixer.v_proj.weight"]).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    # DSA indexer key (FP32 LayerNorm, cast back to model dtype)
    k_idx = F.layer_norm(
        F.linear(hidden_states, w["mixer.indexer_wk.weight"]).float(),
        (dsa_head_dim,),
        w["mixer.indexer_k_norm.weight"].float(),
        w["mixer.indexer_k_norm.bias"].float(),
        dsa_norm_eps,
    ).to(dtype)  # [B, T, D_idx]

    past_len = 0
    if cache is not None:
        if cache.key_cache[layer_idx] is not None:
            past_len = int(cache.key_cache[layer_idx].shape[2])
        k_all, v_all, k_idx_all = cache.update_kv(k, v, k_idx, layer_idx)
    else:
        k_all, v_all, k_idx_all = k, v, k_idx

    kv_len = k_all.shape[2]

    # Causal mask [1, 1, T, kv_len] (True = allowed)
    q_pos = torch.arange(past_len, past_len + seq_len, device=hidden_states.device)[:, None]
    k_pos = torch.arange(kv_len, device=hidden_states.device)[None, :]
    causal_allowed = k_pos <= q_pos  # [T, kv_len]

    if attention_mask is not None:
        pad_allowed = attention_mask[:, None, :].bool()  # [B, 1, kv_len]
        allowed = causal_allowed.unsqueeze(0) & pad_allowed
    else:
        allowed = causal_allowed.unsqueeze(0).expand(bsz, -1, -1)

    # Apply DSA top-k selection whenever kv_len > dsa_topk
    if kv_len > dsa_topk:
        q_in = F.layer_norm(
            hidden_states.float(),
            (cfg.hidden_size,),
            w["mixer.indexer_q_input_norm.weight"].float(),
            w["mixer.indexer_q_input_norm.bias"].float(),
            dsa_norm_eps,
        ).to(dtype)
        q_idx = F.linear(q_in, w["mixer.indexer_wq_b.weight"]).view(
            bsz, seq_len, dsa_n_heads, dsa_head_dim
        ).float()
        w_idx = F.linear(hidden_states, w["mixer.indexer_weights_proj.weight"]).float() * dsa_weight_scale
        dot = torch.einsum("bthd,bsd->bths", q_idx, k_idx_all.float())
        idx_scores = (F.relu(dot) * w_idx.unsqueeze(-1)).sum(dim=2)  # [B, T, kv_len]
        idx_scores = idx_scores.masked_fill(~allowed, float("-inf"))
        topk_indices = torch.topk(idx_scores, k=dsa_topk, dim=-1).indices
        sparse_allowed = torch.zeros_like(allowed)
        sparse_allowed.scatter_(-1, topk_indices, True)
        allowed = allowed & sparse_allowed

    k_exp = k_all.expand(-1, num_heads, -1, -1)
    v_exp = v_all.expand(-1, num_heads, -1, -1)

    if kv_len <= dsa_topk and attention_mask is None and seq_len == kv_len:
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
    else:
        attn_bias = torch.zeros((bsz, 1, seq_len, kv_len), dtype=q.dtype, device=q.device)
        attn_bias.masked_fill_(~allowed.unsqueeze(1), torch.finfo(q.dtype).min)
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_bias, scale=scale)

    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
    return F.linear(attn_out, w["mixer.o_proj.weight"])


def dense_ffn_forward(x: torch.Tensor, w: Dict[str, torch.Tensor], cfg: NemoChonkTextConfig) -> torch.Tensor:
    return F.linear(clamped_relu2(F.linear(x, w["ffn.w1.weight"]), cfg.squared_relu_tanh_clamp_scale), w["ffn.w2.weight"])


def moe_router(
    streams_pre: torch.Tensor,
    w: Dict[str, torch.Tensor],
    cfg: NemoChonkTextConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ShortcutMoE pre-norm + router selection. Returns (x_sc, topk_idx, topk_w)."""
    x_sc = rms_norm(
        wide_read(streams_pre, w["ffn.shortcut_moe_reader.read_logit"]),
        w["ffn.shortcut_moe_pre_norm.weight"],
        cfg.rms_norm_eps,
    )
    router_logits = F.linear(x_sc.float(), w["ffn.gate.weight"].float())
    router_scores = torch.sigmoid(router_logits)

    if cfg.moe_router_bias_space == "score":
        sel_scores = router_scores + w["ffn.router_biases"].float()
    elif cfg.moe_router_bias_space == "logit":
        sel_scores = router_logits + w["ffn.router_biases"].float()
    else:
        raise ValueError(f"Unsupported router_bias_space: {cfg.moe_router_bias_space!r}")

    topk_idx = torch.topk(sel_scores, k=cfg.moe_num_experts_per_tok, dim=-1).indices  # [B, T, K]
    topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * cfg.moe_routed_scale
    return x_sc, topk_idx, topk_w


def shortcut_moe_forward(
    streams_pre: torch.Tensor,
    x_shared: torch.Tensor,
    w: Dict[str, torch.Tensor],
    cfg: NemoChonkTextConfig,
) -> torch.Tensor:
    """NemoChonkShortcutMoE: packed MXFP4 top-k routed experts + BF16 shared expert."""
    latent = cfg.moe_expert_latent_dim
    clamp_scale = cfg.squared_relu_tanh_clamp_scale

    x_sc, topk_idx, topk_w = moe_router(streams_pre, w, cfg)
    top_k = cfg.moe_num_experts_per_tok
    bsz, seq_len, _ = x_sc.shape
    dtype = x_sc.dtype

    z_in = F.linear(x_sc, w["ffn.routed_expert_down_proj.weight"]).reshape(-1, latent)
    flat_idx = topk_idx.reshape(-1, top_k)
    flat_w = topk_w.reshape(-1, top_k)

    pre_dequant = "ffn.experts_w1" in w
    selected_map = w.get("ffn.experts_map")
    z_out = torch.zeros_like(z_in, dtype=torch.float32)
    unique_experts = torch.unique(flat_idx)
    for eid in unique_experts.tolist():
        tok_pos, slot_pos = torch.where(flat_idx == eid)
        if pre_dequant:
            w1 = w["ffn.experts_w1"][eid]
            w2 = w["ffn.experts_w2"][eid]
        elif selected_map is not None:
            w1w, w1s, w2w, w2s = selected_map[eid]
            if w1w.device != z_in.device:
                w1w = w1w.to(z_in.device)
                w1s = w1s.to(z_in.device)
            if w2w.device != z_in.device:
                w2w = w2w.to(z_in.device)
                w2s = w2s.to(z_in.device)
            w1 = dequantize_mxfp4(w1w, w1s, dtype)
            w2 = dequantize_mxfp4(w2w, w2s, dtype)
        else:
            w1w = w["ffn.experts_w1_weight"][eid]
            w1s = w["ffn.experts_w1_scale"][eid]
            w2w = w["ffn.experts_w2_weight"][eid]
            w2s = w["ffn.experts_w2_scale"][eid]
            if w1w.device != z_in.device:
                w1w = w1w.to(z_in.device)
                w1s = w1s.to(z_in.device)
            if w2w.device != z_in.device:
                w2w = w2w.to(z_in.device)
                w2s = w2s.to(z_in.device)
            w1 = dequantize_mxfp4(w1w, w1s, dtype)
            w2 = dequantize_mxfp4(w2w, w2s, dtype)
        h = clamped_relu2(F.linear(z_in[tok_pos], w1), clamp_scale)
        out = F.linear(h, w2).float() * flat_w[tok_pos, slot_pos].unsqueeze(-1)
        z_out.index_add_(0, tok_pos, out)

    z_out = rms_norm(
        z_out.to(dtype).view(bsz, seq_len, latent),
        w["ffn.routed_expert_norm.weight"],
        cfg.rms_norm_eps,
    )
    u_routed = F.linear(z_out, w["ffn.routed_expert_up_proj.weight"])

    u_shared = F.linear(
        clamped_relu2(F.linear(x_shared, w["ffn.shared_w1.weight"]), clamp_scale),
        w["ffn.shared_w2.weight"],
    )
    return u_routed + u_shared


def decoder_layer_forward(
    streams: torch.Tensor,
    w: Dict[str, torch.Tensor],
    cfg: NemoChonkTextConfig,
    spec: Dict[str, Any],
    cache: Optional[NemoChonkKVCache] = None,
    layer_idx: int = 0,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """NemoChonkDecoderLayer forward on 3-stream hidden states [B, T, S, D]."""
    streams_pre = streams

    # 1. Mixer branch
    x_mix = rms_norm(
        wide_read(streams_pre, w["attention_connection.reader.read_logit"]),
        w["attention_norm.weight"],
        cfg.rms_norm_eps,
    )
    if spec["mixer_type"] == "gdp":
        u_mix = gdp_forward(x_mix, w, cfg, cache=cache, layer_idx=layer_idx)
    else:
        u_mix = sparse_mqa_forward(
            x_mix, w, cfg, cache=cache, layer_idx=layer_idx, attention_mask=attention_mask
        )
    streams_mid = wide_write(
        streams_pre,
        u_mix,
        w["attention_connection.writer.write_logit"],
        w["attention_connection.writer.retention_logit"],
        cfg.wide_residual_max_forget,
    )

    # 2. Optional FFN / Shortcut MoE branch
    if spec["ffn_type"] == "none":
        return streams_mid

    x_ffn = rms_norm(
        wide_read(streams_mid, w["ffn_connection.reader.read_logit"]),
        w["ffn_norm.weight"],
        cfg.rms_norm_eps,
    )
    if spec["ffn_type"] == "dense":
        u_ffn = dense_ffn_forward(x_ffn, w, cfg)
    else:
        u_ffn = shortcut_moe_forward(streams_pre, x_ffn, w, cfg)
    return wide_write(
        streams_mid,
        u_ffn,
        w["ffn_connection.writer.write_logit"],
        w["ffn_connection.writer.retention_logit"],
        cfg.wide_residual_max_forget,
    )


# ---------------------------------------------------------------------------
# Streaming weight store (safetensors.safe_open, one layer at a time)
# ---------------------------------------------------------------------------
class NemoChonkHFStore:
    """Streams BF16/F32/U8 tensors from sharded source safetensors (no pickle loading)."""

    def __init__(
        self,
        src_dir: Path | str,
        index_file: str = "model.safetensors.index.json",
        text_prefix: str = "model.language_model",
    ):
        self.src_dir = Path(src_dir)
        self.text_prefix = text_prefix
        idx = json.loads((self.src_dir / index_file).read_text())
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._files: Dict[str, Any] = {}
        self._layer_keys: Dict[int, List[str]] = {}
        lp = f"{text_prefix}.layers." if text_prefix else "layers."
        for name in self.weight_map:
            if name.startswith(lp):
                rest = name[len(lp):]
                idx_s, dot, local = rest.partition(".")
                if dot and idx_s.isdigit():
                    self._layer_keys.setdefault(int(idx_s), []).append(local)
        for L in self._layer_keys:
            self._layer_keys[L].sort()

    # -- file handling -----------------------------------------------------
    def _file(self, shard: str):
        if shard not in self._files:
            from safetensors import safe_open

            self._files[shard] = safe_open(str(self.src_dir / shard), framework="pt", device="cpu")
        return self._files[shard]

    def close_files(self) -> None:
        self._files.clear()
        gc.collect()

    # -- key / shard helpers ----------------------------------------------
    def _text_key(self, local: str) -> str:
        return f"{self.text_prefix}.{local}" if self.text_prefix else local

    def has_key(self, name: str) -> bool:
        return name in self.weight_map

    def layer_keys(self, L: int) -> List[str]:
        return list(self._layer_keys.get(L, []))

    def n_layers(self) -> int:
        return len(self._layer_keys)

    def all_shards(self) -> List[str]:
        return sorted(set(self.weight_map.values()))

    def shards_for_layers(self, layers: Iterable[int]) -> Set[str]:
        pfx = f"{self.text_prefix}.layers." if self.text_prefix else "layers."
        shards = set()
        for L in layers:
            for local in self.layer_keys(L):
                shards.add(self.weight_map[f"{pfx}{L}.{local}"])
        return shards

    def text_io_shards(self) -> Set[str]:
        keys = [
            self._text_key("embed_tokens.weight"),
            self._text_key("norm.weight"),
            self._text_key("wide_residual_readout.read_logit"),
            "lm_head.weight",
        ]
        return {self.weight_map[k] for k in keys if k in self.weight_map}

    def missing_shards(self, shards: Optional[Iterable[str]] = None) -> List[str]:
        if shards is None:
            shards = self.all_shards()
        return sorted(s for s in set(shards) if not (self.src_dir / s).exists())

    # -- tensor loading ----------------------------------------------------
    @staticmethod
    def _move(t: torch.Tensor, device: torch.device, dtype: Optional[torch.dtype]) -> torch.Tensor:
        if dtype is not None and t.is_floating_point():
            # Preserve float32 parameters (router_biases) when streaming BF16 weights.
            if not (dtype == torch.bfloat16 and t.dtype == torch.float32):
                t = t.to(dtype)
        return t.to(device=device).contiguous()

    def tensor(self, name: str, device: Path | str | torch.device = "cpu", dtype: Optional[torch.dtype] = None):
        shard = self.weight_map[name]
        t = self._file(shard).get_tensor(name)
        return self._move(t, torch.device(device), dtype)

    def text_tensor(self, local: str, device: Path | str | torch.device = "cpu", dtype: Optional[torch.dtype] = None):
        return self.tensor(self._text_key(local), device=device, dtype=dtype)

    def load_experts(
        self,
        L: int,
        expert_ids: Iterable[int],
        device: Path | str | torch.device = "cpu",
        expert_device: Optional[Path | str | torch.device] = None,
    ) -> Dict[str, Any]:
        """Load packed MXFP4 weights for selected routed-expert ids only.

        Uses ``safe_open(...).get_slice(key)[eid]`` so decode only reads the experts
        actually selected by the router. Returns ``{'ffn.experts_map': {eid: (w1, s1, w2, s2)}}``.
        """
        edev = torch.device(device if expert_device is None else expert_device)
        pfx = f"{self.text_prefix}.layers." if self.text_prefix else "layers."
        ids = sorted({int(e) for e in expert_ids})
        if not ids:
            return {"ffn.experts_map": {}}
        slices = {}
        for key in _EXPERT_PACKED_KEYS:
            full = f"{pfx}{L}.{key}"
            slices[key] = self._file(self.weight_map[full]).get_slice(full)
        emap = {}
        for eid in ids:
            emap[eid] = tuple(slices[k][eid].to(edev).contiguous() for k in _EXPERT_PACKED_KEYS)
        return {"ffn.experts_map": emap}

    def load_layer(
        self,
        L: int,
        device: Path | str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = torch.bfloat16,
        experts: str = "packed",
        expert_device: Optional[Path | str | torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Load one decoder layer's weights onto ``device``.

        experts:
          - ``'packed'`` (default): keep expert weights packed in uint8 (on
            ``expert_device`` or ``device``), dequantized per selected expert in forward.
          - ``'bf16'``: dequantize the full stacked expert tensors to ``dtype`` on ``device``
            (chunked) and expose them as ``ffn.experts_w1`` / ``ffn.experts_w2``.
          - ``'none'``: load only non-expert (dense/router) tensors; expert tensors are
            loaded separately with :meth:`load_experts`.
        """
        if experts not in ("packed", "bf16", "dequant", "none"):
            raise ValueError(f"unknown experts mode {experts!r}")
        dev = torch.device(device)
        edev = dev if expert_device is None else torch.device(expert_device)
        pfx = f"{self.text_prefix}.layers." if self.text_prefix else "layers."
        out: Dict[str, torch.Tensor] = {}
        raw_packed: Dict[str, torch.Tensor] = {}
        for local in self.layer_keys(L):
            full = f"{pfx}{L}.{local}"
            if local in _EXPERT_PACKED_KEYS:
                if experts == "none":
                    continue
                t = self._file(self.weight_map[full]).get_tensor(full)
                if experts == "packed":
                    out[local] = t.to(edev).contiguous()
                else:
                    raw_packed[local] = t
            else:
                t = self._file(self.weight_map[full]).get_tensor(full)
                out[local] = self._move(t, dev, dtype)
        if raw_packed:
            out["ffn.experts_w1"] = dequantize_experts_chunked(
                raw_packed["ffn.experts_w1_weight"],
                raw_packed["ffn.experts_w1_scale"],
                dtype if dtype is not None else torch.bfloat16,
                device=dev,
            )
            out["ffn.experts_w2"] = dequantize_experts_chunked(
                raw_packed["ffn.experts_w2_weight"],
                raw_packed["ffn.experts_w2_scale"],
                dtype if dtype is not None else torch.bfloat16,
                device=dev,
            )
        return out


# ---------------------------------------------------------------------------
# Streaming model API
# ---------------------------------------------------------------------------
@dataclass
class NemoChonkOutput:
    logits: Optional[torch.Tensor] = None
    last_hidden: Optional[torch.Tensor] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None
    cache: Optional[NemoChonkKVCache] = None

    @property
    def last_hidden_state(self) -> Optional[torch.Tensor]:
        return self.last_hidden


class NemoChonkModel:
    """Production streaming text reference model for NemoChonk-Nano-95B."""

    def __init__(self, store: NemoChonkHFStore, cfg: Optional[NemoChonkTextConfig] = None):
        self.store = store
        if cfg is None:
            cfg_path = store.src_dir / "config.json"
            if not cfg_path.exists():
                raise FileNotFoundError(f"config.json not found in {store.src_dir}; pass cfg explicitly")
            cfg = NemoChonkTextConfig.from_json(cfg_path)
        self.cfg = cfg
        self.layer_specs = cfg.layer_specs
        if len(self.layer_specs) != cfg.num_hidden_layers:
            raise ValueError(
                f"hybrid_layer_pattern gives {len(self.layer_specs)} layers, config says {cfg.num_hidden_layers}"
            )

    @staticmethod
    def _resolve_device(device: Optional[Path | str | torch.device], inputs_embeds: Optional[torch.Tensor]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if inputs_embeds is not None:
            return inputs_embeds.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def forward_streaming(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[NemoChonkKVCache] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: bool = False,
        device: Optional[Path | str | torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        experts: str = "packed",
        expert_device: Optional[Path | str | torch.device] = None,
        compute_logits: bool = True,
        layer_hook: Optional[Callable[[int, Dict[str, torch.Tensor], torch.Tensor], None]] = None,
        embed_weight: Optional[torch.Tensor] = None,
        head_weight: Optional[torch.Tensor] = None,
    ) -> NemoChonkOutput:
        """Run all layers by streaming weights one layer at a time.

        Supports batched [B, T, D] inputs and an optional hybrid KV/recurrent cache.
        Weights for each layer are loaded onto ``device``, used, deleted, and the CUDA
        allocator cache is released before the next layer; the full 40-layer model never
        resides in GPU VRAM or host RAM at once.

        ``layer_hook(layer_idx, weights, streams)`` is an optional instrumentation hook
        invoked after each layer (used by parity tests); it must not retain ``weights``.
        ``embed_weight`` / ``head_weight`` optionally supply already-resident tensors to
        avoid re-streaming the embedding/lm_head across repeated calls (e.g. greedy decode).
        ``experts='lazy'`` loads only dense/router layer weights plus MXFP4 slices for the
        experts selected by the router (safe_open get_slice), which keeps decode I/O low.
        """
        cfg = self.cfg
        if inputs_embeds is None and input_ids is None:
            raise ValueError("provide input_ids or inputs_embeds")
        dev = self._resolve_device(device, inputs_embeds)
        use_cuda = dev.type == "cuda"

        if use_cache is None:
            use_cache = cache is not None
        if use_cache and cache is None:
            cache = NemoChonkKVCache(cfg)
        # Mirror official behavior: a supplied cache is used regardless of use_cache,
        # which only controls auto-creating a cache when none was passed.

        if inputs_embeds is None:
            owned_emb = embed_weight is None
            emb = self.store.text_tensor("embed_tokens.weight", device=dev, dtype=dtype) if owned_emb else embed_weight
            ids = input_ids if input_ids.device == dev else input_ids.to(dev)
            inputs_embeds = F.embedding(ids, emb)
            if owned_emb:
                del emb
                self.store.close_files()
                if use_cuda:
                    torch.cuda.empty_cache()
        else:
            inputs_embeds = inputs_embeds.to(dev)

        bsz, seq_len, dim = inputs_embeds.shape
        stream_dtype = torch.float32 if cfg.residual_in_fp32 else inputs_embeds.dtype
        streams = inputs_embeds.to(stream_dtype).unsqueeze(2).expand(
            bsz, seq_len, cfg.wide_residual_num_streams, dim
        ).contiguous()
        del inputs_embeds

        all_hidden = [] if output_hidden_states else None
        if output_hidden_states:
            all_hidden.append(streams[:, :, 0, :])

        for L in range(cfg.num_hidden_layers):
            spec = self.layer_specs[L]
            if experts == "lazy":
                w = self.store.load_layer(
                    L, device=dev, dtype=dtype, experts="none", expert_device=expert_device
                )
                if spec["ffn_type"] == "moe":
                    _, topk_idx, _ = moe_router(streams, w, cfg)
                    eids = torch.unique(topk_idx).tolist()
                    w.update(self.store.load_experts(L, eids, device=dev, expert_device=expert_device))
            else:
                w = self.store.load_layer(
                    L, device=dev, dtype=dtype, experts=experts, expert_device=expert_device
                )
            streams = decoder_layer_forward(
                streams,
                w,
                cfg,
                spec,
                cache=cache,
                layer_idx=L,
                attention_mask=attention_mask,
            )
            if layer_hook is not None:
                layer_hook(L, w, streams)
            del w
            self.store.close_files()
            if use_cuda:
                torch.cuda.empty_cache()
            if output_hidden_states:
                all_hidden.append(streams[:, :, 0, :])

        readout = self.store.text_tensor("wide_residual_readout.read_logit", device=dev, dtype=dtype)
        norm_w = self.store.text_tensor("norm.weight", device=dev, dtype=dtype)
        self.store.close_files()
        hidden = rms_norm(wide_read(streams, readout), norm_w, cfg.rms_norm_eps)
        del streams, readout, norm_w
        if output_hidden_states:
            all_hidden.append(hidden)

        logits = None
        if compute_logits:
            owned_head = head_weight is None
            head_w = self.store.tensor("lm_head.weight", device=dev, dtype=dtype) if owned_head else head_weight
            self.store.close_files()
            if cfg.unemb_logits_in_fp32:
                logits = F.linear(hidden.float(), head_w.float())
            else:
                logits = F.linear(hidden, head_w)
            if owned_head:
                del head_w
                if use_cuda:
                    torch.cuda.empty_cache()

        if cache is not None:
            cache._seen_tokens += seq_len

        return NemoChonkOutput(
            logits=logits,
            last_hidden=hidden,
            hidden_states=tuple(all_hidden) if output_hidden_states else None,
            cache=cache,
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        device: Optional[Path | str | torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        embed_weight: Optional[torch.Tensor] = None,
        head_weight: Optional[torch.Tensor] = None,
        experts: str = "lazy",
    ) -> List[int]:
        """Greedy-decode ``max_new_tokens`` tokens with a hybrid cache.

        Uses ``experts='lazy'`` by default (dense weights + selected expert slices only).
        Returns the list of generated token ids (not including the prompt).
        """
        dev = self._resolve_device(device, None)
        ids = input_ids.to(dev)
        if ids.dim() != 2 or ids.shape[0] != 1:
            raise ValueError("generate_greedy supports a single [1, T] prompt")
        owned_embed = embed_weight is None
        if owned_embed:
            embed_weight = self.store.text_tensor("embed_tokens.weight", device=dev, dtype=dtype)
            self.store.close_files()
        owned_head = head_weight is None
        if owned_head:
            head_weight = self.store.tensor("lm_head.weight", device=dev, dtype=dtype)
            self.store.close_files()
        try:
            cache = NemoChonkKVCache(self.cfg)
            out = self.forward_streaming(
                input_ids=ids,
                cache=cache,
                use_cache=True,
                device=dev,
                dtype=dtype,
                experts=experts,
                embed_weight=embed_weight,
                head_weight=head_weight,
            )
            tokens = [int(out.logits[0, -1].argmax(dim=-1))]
            del out
            for _ in range(max_new_tokens - 1):
                step = torch.tensor([[tokens[-1]]], dtype=torch.long, device=dev)
                out = self.forward_streaming(
                    input_ids=step,
                    cache=cache,
                    use_cache=True,
                    device=dev,
                    dtype=dtype,
                    experts=experts,
                    embed_weight=embed_weight,
                    head_weight=head_weight,
                )
                tokens.append(int(out.logits[0, -1].argmax(dim=-1)))
                del out
            return tokens
        finally:
            if owned_embed:
                del embed_weight
            if owned_head:
                del head_weight
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    def forward(self, *args, **kwargs) -> NemoChonkOutput:
        return self.forward_streaming(*args, **kwargs)

    __call__ = forward
