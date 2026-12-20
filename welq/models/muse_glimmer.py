"""Muse-Glimmer-1.5-30B architecture, streaming BF16 loader and reference forward.

Text-first 52-layer dense decoder:
  * 39 local sliding-window-2048 RoPE layers (theta 500000) + 13 global NoPE layers
  * hidden 6656, intermediate 19968, 32 Q / 2 KV heads, head_dim 128
  * centered RMSNorm pre/post norms (eps 1e-5 / 1e-8), weightless embedding norm,
    weightless qk norm with qk_scale_factor 3.87, gated attention, SiLU SwiGLU,
    final output_multiplier 0.19611613513818404 and 20.0 tanh logit softcap.

This module contains no experiment-tree imports. It is used by the production
registry/CLI/server (muse_glimmer_dense family) and by exp138 reference scripts.
"""
from __future__ import annotations
import json, math, struct, time, gc
from pathlib import Path
from dataclasses import dataclass
import torch
import torch.nn.functional as F

TEXT_PREFIX = 'model.language_model.'
LAYER_PREFIX = TEXT_PREFIX + 'layers.'
EMBED_KEY = TEXT_PREFIX + 'embed_tokens.weight'
NORM_KEY = TEXT_PREFIX + 'norm.weight'
HEAD_KEY = 'lm_head.weight'
PROJ_KEYS = {
    'q': 'self_attn.q_proj.weight',
    'k': 'self_attn.k_proj.weight',
    'v': 'self_attn.v_proj.weight',
    'agate': 'self_attn.gate_proj.weight',
    'o': 'self_attn.o_proj.weight',
    'mgate': 'mlp.gate_proj.weight',
    'mup': 'mlp.up_proj.weight',
    'mdown': 'mlp.down_proj.weight',
}
NORM_KEYS = {
    'input_ln': 'input_layernorm.weight',
    'post_attn_ln': 'post_attention_layernorm.weight',
    'pre_ffn_ln': 'pre_feedforward_layernorm.weight',
    'post_ffn_ln': 'post_feedforward_layernorm.weight',
}


@dataclass
class MuseConfig:
    n_layers: int = 52
    hidden: int = 6656
    inter: int = 19968
    n_heads: int = 32
    n_kv: int = 2
    head_dim: int = 128
    vocab: int = 202048
    sliding_window: int = 2048
    layer_types: tuple = ()
    layer_rope_theta: tuple = ()
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    hidden_activation: str = 'silu'
    eos_token_ids: tuple = (200001, 200008)
    bos_token_id: int = 200000

    @classmethod
    def from_dict(cls, cfg: dict):
        t = cfg.get('text_config', cfg)
        return cls(
            n_layers=int(t['num_hidden_layers']), hidden=int(t['hidden_size']),
            inter=int(t['intermediate_size']), n_heads=int(t['num_attention_heads']),
            n_kv=int(t['num_key_value_heads']), head_dim=int(t['head_dim']),
            vocab=int(t['vocab_size']), sliding_window=int(t['sliding_window']),
            layer_types=tuple(t['layer_types']), layer_rope_theta=tuple(t['layer_rope_theta']),
            qk_scale_factor=float(t['qk_scale_factor']),
            output_multiplier=float(t['output_multiplier']),
            final_logit_softcapping=float(t['final_logit_softcapping']),
            rms_norm_eps=float(t['rms_norm_eps']), post_norm_eps=float(t['post_norm_eps']),
            hidden_activation=str(t.get('hidden_activation', 'silu')),
            eos_token_ids=tuple(int(x) for x in ([t.get('eos_token_id')] if isinstance(t.get('eos_token_id'), int) else t.get('eos_token_id', [200001, 200008]))),
            bos_token_id=int(t.get('bos_token_id', 200000)),
        )

    @classmethod
    def from_model_dir(cls, model_dir):
        return cls.from_dict(json.load(open(Path(model_dir) / 'config.json')))


def rms_norm_weightless(x, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm_weight(x, w, eps, x_dtype=None):
    dt = x.dtype if x_dtype is None else x_dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(dt)


def centered_rms_norm(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(x.dtype)


def build_rope_tables(positions, head_dim, theta, device, dtype):
    # HF MuseGlimmerTextRotaryEmbedding: inv_freq = 1/(theta^(arange(0,dim,2)/dim));
    # emb = cat(freqs,freqs); cos/sin [T,head_dim] in model dtype.
    # Match HF exactly: inv_freq is initialized on CPU float32, then moved to device.
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv = inv.to(device=device)
    freqs = positions.to(torch.float32)[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    # q [T,H,D], k [T,Hkv,D]; cos/sin [T,D]
    c = cos[:, None, :]
    s = sin[:, None, :]
    qe = q * c + rotate_half(q) * s
    ke = k * c + rotate_half(k) * s
    return qe, ke


def make_attention_mask(T, layer_type, sliding_window, device, dtype):
    idx = torch.arange(T, device=device)
    causal = idx[None, :] <= idx[:, None]
    if layer_type == 'sliding_attention':
        causal = causal & ((idx[None, :] > (idx[:, None] - sliding_window)))
    return causal


def attention_core(q, k, v, cfg, layer_type, positions, dtype):
    # q [T,32,128], k/v [T,2,128]; returns [T,4096]
    T = q.shape[0]
    qn = rms_norm_weightless(q.transpose(0, 1), cfg.rms_norm_eps).transpose(0, 1) * cfg.qk_scale_factor
    kn = rms_norm_weightless(k.transpose(0, 1), cfg.rms_norm_eps).transpose(0, 1)
    if layer_type == 'sliding_attention':
        cos, sin = build_rope_tables(positions, cfg.head_dim, 500000.0, q.device, q.dtype)
        qn, kn = apply_rope(qn, kn, cos, sin)
    # manual eager GQA attention
    rep = cfg.n_heads // cfg.n_kv
    kk = kn.transpose(0, 1)[:, None, :, :].expand(cfg.n_kv, rep, T, cfg.head_dim).reshape(cfg.n_heads, T, cfg.head_dim)
    vv = v.transpose(0, 1)[:, None, :, :].expand(cfg.n_kv, rep, T, cfg.head_dim).reshape(cfg.n_heads, T, cfg.head_dim)
    qh = qn.transpose(0, 1)  # [H,T,D]
    scores = torch.matmul(qh, kk.transpose(-1, -2)) * (cfg.head_dim ** -0.5)
    mask = make_attention_mask(T, layer_type, cfg.sliding_window, q.device, scores.dtype)
    scores = scores.masked_fill(~mask, float('-inf'))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, vv)  # [H,T,D]
    return out.transpose(0, 1).reshape(T, cfg.n_heads * cfg.head_dim)


def _acc_gram(accum, key, x):
    if accum is None or key not in accum or accum[key] is None:
        return
    xf = x.reshape(-1, x.shape[-1]).float()
    accum[key].addmm_(xf.t(), xf)


def layer_forward(x, w, cfg, layer_idx, positions, capture=None, dtype_policy='native', accum=None):
    """HF-faithful Muse decoder layer.

    w keys: q,k,v,agate,o,mgate,mup,mdown,input_ln,post_attn_ln,pre_ffn_ln,post_ffn_ln.
    capture: optional dict with lists; appends inputs needed for Hessian estimation.
    """
    layer_type = cfg.layer_types[layer_idx]
    residual = x
    h = centered_rms_norm(x, w['input_ln'], cfg.rms_norm_eps)
    if capture is not None:
        capture['x1'].append(h)
    _acc_gram(accum, 'x1', h)
    q = F.linear(h, w['q'])
    k = F.linear(h, w['k'])
    v = F.linear(h, w['v'])
    gate = F.linear(h, w['agate'])
    q = q.reshape(-1, cfg.n_heads, cfg.head_dim)
    k = k.reshape(-1, cfg.n_kv, cfg.head_dim)
    v = v.reshape(-1, cfg.n_kv, cfg.head_dim)
    attn = attention_core(q, k, v, cfg, layer_type, positions, x.dtype)
    attn = attn * torch.sigmoid(gate)
    if capture is not None:
        capture['o_in'].append(attn)
    _acc_gram(accum, 'o_in', attn)
    attn = F.linear(attn, w['o'])
    attn = centered_rms_norm(attn, w['post_attn_ln'], cfg.post_norm_eps)
    x = residual + attn
    residual = x
    h2 = centered_rms_norm(x, w['pre_ffn_ln'], cfg.rms_norm_eps)
    if capture is not None:
        capture['x2'].append(h2)
    _acc_gram(accum, 'x2', h2)
    mg = F.linear(h2, w['mgate'])
    mu = F.linear(h2, w['mup'])
    act = F.silu(mg) * mu
    if capture is not None:
        capture['d_in'].append(act)
    _acc_gram(accum, 'd_in', act)
    out = F.linear(act, w['mdown'])
    out = centered_rms_norm(out, w['post_ffn_ln'], cfg.post_norm_eps)
    return residual + out


def final_norm(x, w, cfg):
    return rms_norm_weight(x, w, cfg.rms_norm_eps)


def logits_from_hidden(h, lm_head_weight, cfg, out_dtype=None):
    lg = F.linear(h, lm_head_weight)
    lg = lg * cfg.output_multiplier
    lg = lg / cfg.final_logit_softcapping
    lg = torch.tanh(lg)
    lg = lg * cfg.final_logit_softcapping
    return lg.to(out_dtype) if out_dtype is not None else lg


class MuseHFStore:
    """Lazy safe Open checkpoint reader for the Muse BF16 HF snapshot."""

    def __init__(self, model_dir, device='cuda:0'):
        self.dir = Path(model_dir)
        self.device = torch.device(device)
        self.index = json.load(open(self.dir / 'model.safetensors.index.json'))
        self.wm = self.index['weight_map']

    def tensor(self, key, device=None, dtype=None):
        # Open/map one shard per call and close it immediately so 60 GB of mmap
        # page-cache RSS does not accumulate across the 12 shards.
        sh = self.wm.get(key)
        if sh is None:
            raise KeyError(key)
        from safetensors import safe_open
        with safe_open(str(self.dir / sh), framework='pt', device='cpu') as f:
            t = f.get_tensor(key).clone()
        if dtype is not None:
            t = t.to(dtype)
        return t.to(self.device if device is None else device)

    def close(self):
        pass


def load_bf16_layer(store, L, device=None, dtype=None):
    pfx = f'{LAYER_PREFIX}{L}.'
    w = {}
    for short, rel in PROJ_KEYS.items():
        w[short] = store.tensor(pfx + rel, device=device, dtype=dtype).contiguous()
    for short, rel in NORM_KEYS.items():
        w[short] = store.tensor(pfx + rel, device=device, dtype=torch.float32 if dtype is None else dtype).contiguous()
    return w


@torch.no_grad()
def bf16_forward_prompt(model_dir, ids, device='cuda:0', return_logits=True, cfg=None):
    """Single-prompt streaming BF16 forward (weights loaded layer-by-layer)."""
    cfg = cfg or MuseConfig.from_model_dir(model_dir)
    store = MuseHFStore(model_dir, device=device)
    dev = torch.device(device)
    ids_t = torch.tensor([int(x) for x in ids], dtype=torch.long, device=dev)
    emb = store.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    x = F.embedding(ids_t, emb)
    if x.ndim == 3:
        x = x[0]
    x = x.to(torch.bfloat16)
    x = rms_norm_weightless(x, cfg.rms_norm_eps)
    positions = torch.arange(len(ids), device=dev, dtype=torch.long)
    for L in range(cfg.n_layers):
        w = load_bf16_layer(store, L, device=dev, dtype=None)
        # norms are already bf16 from checkpoint; keep bf16 dtype for parity
        for k in NORM_KEYS.values():
            pass
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        x = layer_forward(x, w, cfg, L, positions)
        del w
        if L % 8 == 7:
            torch.cuda.empty_cache()
    fw = store.tensor(NORM_KEY, device=dev, dtype=torch.bfloat16)
    x = final_norm(x, fw, cfg)
    lg = None
    if return_logits:
        hw = store.tensor(HEAD_KEY, device=dev, dtype=torch.bfloat16)
        lg = logits_from_hidden(x, hw, cfg, out_dtype=torch.float32)
    del emb, store
    return lg, x


@torch.no_grad()
def bf16_forward_prompts_layer_major(model_dir, convs, device='cuda:0', cfg=None,
                                      return_logprobs_positions=False, verbose=False):
    """Layer-major streaming BF16 forward over multiple conversations (memory-efficient).

    convs: list of dict(ids=[...], tpos=[...]).
    Returns list of per-conv selected logits [len(tpos), vocab] fp32 or full logits.
    """
    cfg = cfg or MuseConfig.from_model_dir(model_dir)
    store = MuseHFStore(model_dir, device=device)
    dev = torch.device(device)
    # hidden states held per conversation on CPU bf16
    hidden = []
    pos_list = []
    emb = store.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    for c in convs:
        ids = torch.tensor([int(x) for x in c['ids']], dtype=torch.long, device=dev)
        x = F.embedding(ids, emb)
        if x.ndim == 3:
            x = x[0]
        x = x.to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps)
        hidden.append(x.cpu())
        pos_list.append(torch.arange(len(c['ids']), device=dev, dtype=torch.long))
    del emb
    t0 = time.time()
    for L in range(cfg.n_layers):
        w = load_bf16_layer(store, L, device=dev, dtype=None)
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        for i, c in enumerate(convs):
            x = hidden[i].to(dev)
            x = layer_forward(x, w, cfg, L, pos_list[i])
            hidden[i] = x.cpu()
            del x
        del w
        if verbose and (L + 1) % 4 == 0:
            print(f'[muse bf16] layer {L+1}/{cfg.n_layers} wall {time.time()-t0:.1f}s', flush=True)
        torch.cuda.empty_cache()
    fw = store.tensor(NORM_KEY, device=dev, dtype=torch.bfloat16)
    hw = store.tensor(HEAD_KEY, device=dev, dtype=torch.bfloat16)
    out = []
    for i, c in enumerate(convs):
        x = hidden[i].to(dev)
        x = final_norm(x, fw, cfg)
        if return_logprobs_positions:
            tpos = [int(p) for p in c['tpos']]
            # logits at p-1 predict token p
            idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
            xsel = x.index_select(0, idx)
            lg = logits_from_hidden(xsel, hw, cfg, out_dtype=torch.float32)
            out.append(torch.log_softmax(lg.float(), -1).cpu())
        else:
            lg = logits_from_hidden(x, hw, cfg, out_dtype=torch.float32)
            out.append(lg.cpu())
        del x
    del store
    return out


__all__ = [
    'MuseConfig', 'MuseHFStore', 'load_bf16_layer', 'layer_forward',
    'centered_rms_norm', 'rms_norm_weightless', 'rms_norm_weight', 'final_norm',
    'logits_from_hidden', 'bf16_forward_prompt', 'bf16_forward_prompts_layer_major',
    'PROJ_KEYS', 'NORM_KEYS', 'TEXT_PREFIX', 'LAYER_PREFIX', 'EMBED_KEY', 'NORM_KEY', 'HEAD_KEY',
]


# ---------------- per-row symmetric INT6 lm_head codec (4 vals -> 3 bytes) ----------------
def pack_int6_rows(W: torch.Tensor):
    """Pack [V,H] float/bf16 rows to symmetric INT6 (offset-binary 0..63) + fp16 scale."""
    Wf = W.float()
    V, H = Wf.shape
    assert H % 4 == 0
    maxabs = Wf.abs().amax(dim=-1, keepdim=True)
    scale16 = (maxabs / 31.0).to(torch.float16)
    sf = scale16.float().clamp_min(1e-30)
    q = torch.where(scale16.float() > 0, torch.round(Wf / sf), torch.zeros_like(Wf))
    q = q.clamp(-31, 31).to(torch.int16) + 32  # 1..63 offset binary (Qwen INT6 convention -32)
    g = q.to(torch.int32).reshape(V, H // 4, 4)
    b0 = g[..., 0] | ((g[..., 1] & 3) << 6)
    b1 = (g[..., 1] >> 2) | ((g[..., 2] & 15) << 4)
    b2 = (g[..., 2] >> 4) | ((g[..., 3]) << 2)
    payload = torch.stack((b0, b1, b2), dim=-1).to(torch.uint8).reshape(V, (H // 4) * 3).contiguous()
    s1 = scale16.reshape(V).contiguous()
    grid = (q.to(torch.float32) - 32.0) * s1.float().unsqueeze(-1)
    deq = unpack_int6_rows(payload, s1)
    bit_err = float((deq - grid).abs().max())
    return payload, s1, deq.to(torch.bfloat16), bit_err


def unpack_int6_rows(payload: torch.Tensor, scales: torch.Tensor):
    V, pb = payload.shape
    H = (pb // 3) * 4
    p = payload.reshape(V, pb // 3, 3).to(torch.int32)
    g0 = p[..., 0] & 63
    g1 = ((p[..., 0] >> 6) & 3) | ((p[..., 1] & 15) << 2)
    g2 = ((p[..., 1] >> 4) & 15) | ((p[..., 2] & 3) << 4)
    g3 = (p[..., 2] >> 2) & 63
    q = torch.stack((g0, g1, g2, g3), dim=-1).reshape(V, H).to(torch.float32)
    return (q - 32.0) * scales.reshape(V).float().unsqueeze(-1)
