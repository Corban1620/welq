"""NemotronH hybrid Mamba-2 + MoE + attention model utilities (zero-pickle streaming).

Pure-PyTorch reference/teacher implementation + BF16 safetensors streaming store for
nvidia/Nemotron-Labs-Cascade-3-30B-A3B (52 layers: 23 Mamba-2, 23 top-6 MoE, 6 GQA NoPE).
All computations follow the official modeling_nemotron_h.py semantics and dtypes.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
from dataclasses import dataclass
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
N_LAYERS = 52
HIDDEN = 2688
MOE_INTER = 1856
MOE_INTER_PAD = 1920
SHARED_INTER = 3712
VOCAB = 131072
N_EXPERTS = 128
TOP_K = 6
ROUTED_SCALE = 2.5
MAMBA_HEADS = 64
MAMBA_HEAD_DIM = 64
MAMBA_DIM = 4096
SSM_STATE = 128
N_GROUPS = 8
GROUP_SUM = 1024
CONV_DIM = 6144
CONV_K = 4
IN_PROJ_OUT = 10304
DT_ROWS = 64
ATTN_HEADS = 32
ATTN_KV_HEADS = 2
ATTN_HEAD_DIM = 128
PATTERN = 'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME'
LAYER_TYPES = ['mamba' if c == 'M' else 'moe' if c == 'E' else 'attention' if c == '*' else 'mlp'
               for c in PATTERN]
EPS = 1e-5
RESCALE_NONE = True


@dataclass
class NemotronConfig:
    n_layers: int = N_LAYERS
    hidden_size: int = HIDDEN
    moe_intermediate_size: int = MOE_INTER
    moe_intermediate_padded: int = MOE_INTER_PAD
    moe_shared_expert_intermediate_size: int = SHARED_INTER
    vocab_size: int = VOCAB
    n_routed_experts: int = N_EXPERTS
    num_experts_per_tok: int = TOP_K
    routed_scaling_factor: float = ROUTED_SCALE
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    mamba_num_heads: int = MAMBA_HEADS
    mamba_head_dim: int = MAMBA_HEAD_DIM
    ssm_state_size: int = SSM_STATE
    n_groups: int = N_GROUPS
    conv_kernel: int = CONV_K
    chunk_size: int = 128
    mamba_hidden_act: str = 'silu'
    mlp_hidden_act: str = 'relu2'
    num_attention_heads: int = ATTN_HEADS
    num_key_value_heads: int = ATTN_KV_HEADS
    head_dim: int = ATTN_HEAD_DIM
    rope_theta: float = 10000.0
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = EPS
    layer_norm_epsilon: float = EPS
    pattern: str = PATTERN
    layer_types: list | None = None
    time_step_limit: tuple = (0.0, math.inf)
    time_step_min: float = 0.001
    time_step_max: float = 0.1

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = ['mamba' if c == 'M' else 'moe' if c == 'E' else 'attention'
                                for c in self.pattern]

    @classmethod
    def from_json(cls, p):
        d = json.load(open(p))
        pat = d['hybrid_override_pattern']
        lt = ['mamba' if c == 'M' else 'moe' if c == 'E' else 'attention' for c in pat]
        return cls(n_layers=d['num_hidden_layers'], hidden_size=d['hidden_size'],
                   moe_intermediate_size=d['moe_intermediate_size'],
                   moe_shared_expert_intermediate_size=d['moe_shared_expert_intermediate_size'],
                   vocab_size=d['vocab_size'], n_routed_experts=d['n_routed_experts'],
                   num_experts_per_tok=d['num_experts_per_tok'],
                   routed_scaling_factor=d['routed_scaling_factor'],
                   norm_topk_prob=d['norm_topk_prob'], n_group=d['n_group'],
                   topk_group=d['topk_group'], mamba_num_heads=d['mamba_num_heads'],
                   mamba_head_dim=d['mamba_head_dim'], ssm_state_size=d['ssm_state_size'],
                   n_groups=d['n_groups'], conv_kernel=d['conv_kernel'],
                   chunk_size=d['chunk_size'], mamba_hidden_act=d['mamba_hidden_act'],
                   mlp_hidden_act=d['mlp_hidden_act'],
                   num_attention_heads=d['num_attention_heads'],
                   num_key_value_heads=d['num_key_value_heads'], head_dim=d['head_dim'],
                   rope_theta=d.get('rope_theta', 10000.0),
                   max_position_embeddings=d.get('max_position_embeddings', 1048576),
                   rms_norm_eps=d.get('layer_norm_epsilon', 1e-5),
                   layer_norm_epsilon=d.get('layer_norm_epsilon', 1e-5),
                   pattern=pat, layer_types=lt,
                   time_step_limit=tuple(d.get('time_step_limit', (0.0, math.inf))),
                   time_step_min=d.get('time_step_min', 0.001),
                   time_step_max=d.get('time_step_max', 0.1))


# ------------------------------------------------------------------ norms
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS):
    """NemotronHRMSNorm: FP32 normalize, weight FP32, cast back to x.dtype."""
    dt = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * weight.float()
    return y.to(dt)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
                   eps: float = EPS, group_size: int = 512):
    """MambaRMSNormGated(norm_before_gate=False, group_size) matching mamba_ssm rms_norm_ref."""
    dt = x.dtype
    xf = x.float()
    zf = gate.float()
    xf = xf * F.silu(zf)                       # gate BEFORE norm
    B, S, D = xf.shape if xf.dim() == 3 else (1, xf.shape[0], xf.shape[-1])
    xg = xf.reshape(*xf.shape[:-1], D // group_size, group_size)
    rstd = torch.rsqrt(xg.square().mean(-1, keepdim=True) + eps)
    y = (xg * rstd).reshape(*xf.shape[:-1], D) * weight.float()
    return y.to(dt)


# ------------------------------------------------------------------ BF16 streaming store
class NemotronHFStore:
    """Streams BF16 tensors from sharded safetensors with zero pickle/legacy-loader."""
    MAX_CACHE_BYTES = 4 * 2**30

    def __init__(self, snap: Path):
        self.snap = Path(snap)
        idx = json.load(open(self.snap / 'model.safetensors.index.json'))
        self.wm = idx['weight_map']
        self._files = {}
        self._cache = {}
        self._cache_bytes = 0
        self._last_shard = None

    def _file(self, shard):
        if shard not in self._files:
            from safetensors import safe_open
            self._files[shard] = safe_open(str(self.snap / shard), framework='pt', device='cpu')
        return self._files[shard]

    def tensor(self, name, device='cuda:0', dtype=None):
        key = (name, str(device), str(dtype))
        if key in self._cache:
            return self._cache[key]
        shard = self.wm[name]
        f = self._file(shard)
        t = f.get_tensor(name)
        if dtype is not None:
            t = t.to(dtype)
        t = t.to(device).contiguous()
        # cache only small tensors (norms/router biases); never cache expert matrices
        nb = t.numel() * t.element_size()
        if nb <= 2 * 2**20 and self._cache_bytes + nb <= self.MAX_CACHE_BYTES:
            self._cache[key] = t
            self._cache_bytes += nb
        return t

    def close_files(self):
        self._files.clear()
        import gc
        gc.collect()

    def has(self, name):
        return name in self.wm

    def load_layer(self, L, device='cuda:0', dtype=None, prefix='backbone.layers'):
        p = f'{prefix}.{L}.'
        out = {}
        for name in self._layer_names(L, prefix):
            out[name[len(p):]] = self.tensor(name, device=device, dtype=None if dtype is None else dtype)
        return out

    def _layer_names(self, L, prefix='backbone.layers'):
        p = f'{prefix}.{L}.'
        return [n for n in self.wm if n.startswith(p)]


def _linear_fp32_w(x, w_bf16):
    return F.linear(x, w_bf16)


# ------------------------------------------------------------------ Mamba-2 chunked SSD
@torch.no_grad()
def mamba_ssd_scan(x, w, cfg: NemotronConfig, chunk: int = 64, return_state: bool = False,
                   init_state=None, init_conv_tail=None):
    """Mamba-2 prefill on x [S,H] matching official torch_forward SSD semantics.

    w keys: in_proj (may be split in_proj_q [10240,2688] + in_proj_dt [64,2688]),
            conv1d.weight [6144,1,4], conv1d.bias [6144], dt_bias [64], A_log [64],
            D [64], norm.weight [4096], out_proj [2688,4096].
    """
    S = x.shape[0]
    dev = x.device
    if 'in_proj' in w:
        proj = F.linear(x, w['in_proj'])
    else:
        proj_q = F.linear(x, w['in_proj_q'])
        proj_dt = F.linear(x, w['in_proj_dt'])
        proj = torch.cat([proj_q, proj_dt], dim=-1)
    gate = proj[:, :MAMBA_DIM]
    bc = proj[:, MAMBA_DIM:MAMBA_DIM + CONV_DIM]
    dt = proj[:, MAMBA_DIM + CONV_DIM:]
    # causal depthwise conv1d (k=4, pad=3) + SiLU in bf16 like HF
    bc_t = bc.transpose(0, 1).unsqueeze(0)
    if init_conv_tail is None:
        conv = F.conv1d(bc_t, w['conv1d_w'], w.get('conv1d_b'), padding=CONV_K - 1, groups=CONV_DIM)[..., :S]
    else:
        ct = init_conv_tail.to(bc.dtype).unsqueeze(0).contiguous()
        conv_in = torch.cat([ct, bc_t], dim=2)
        conv = F.conv1d(conv_in, w['conv1d_w'], w.get('conv1d_b'), padding=0, groups=CONV_DIM)[..., :S]
    conv = F.silu(conv[0].transpose(0, 1))            # [S,6144] bf16
    u = conv[:, :MAMBA_DIM]
    Bv = conv[:, MAMBA_DIM:MAMBA_DIM + GROUP_SUM].reshape(S, N_GROUPS, SSM_STATE)
    Cv = conv[:, MAMBA_DIM + GROUP_SUM:].reshape(S, N_GROUPS, SSM_STATE)

    # dtype stream matching HF naive SSD
    dt_p = F.softplus(dt + w['dt_bias'])
    lo, hi = cfg.time_step_limit
    if lo != 0.0 or hi != math.inf:
        dt_p = torch.clamp(dt_p, lo, hi)
    dtf = dt_p.float()                                # [S,64]
    uf = u.float().reshape(S, MAMBA_HEADS, MAMBA_HEAD_DIM)  # [S,64,64]
    Bf = Bv.float()
    Cf = Cv.float()
    A = -torch.exp(w['A_log'].float())               # [64]
    D = w['D'].float()                               # [64]

    y = torch.zeros(S, MAMBA_HEADS, MAMBA_HEAD_DIM, dtype=torch.float32, device=dev)
    if init_state is None:
        state = torch.zeros(MAMBA_HEADS, MAMBA_HEAD_DIM, SSM_STATE, dtype=torch.float32, device=dev)
    else:
        state = init_state.to(device=dev, dtype=torch.float32).clone()
    # head -> group mapping
    rep = MAMBA_HEADS // N_GROUPS
    for c0 in range(0, S, chunk):
        c1 = min(S, c0 + chunk)
        Lc = c1 - c0
        uc = uf[c0:c1]                                # [L,64,64]
        Bc = Bf[c0:c1]                                # [L,8,128]
        Cc = Cf[c0:c1]                                # [L,8,128]
        dtc = dtf[c0:c1]                              # [L,64]
        # cumulative log decay per head (A_h * dt)
        la = dtc * A.unsqueeze(0)                     # [L,64] <=0
        clog = torch.cumsum(la, dim=0)                # [L,64]
        exp_t = torch.exp(clog)                       # [L,64]
        # C_t . B_s per group [8,L,L]
        cb = torch.einsum('lgn,sgn->gls', Cc, Bc)
        # per-head K[t,s] = cb[g,t,s] * dtc[s,h] * exp(clog[t,h]-clog[s,h]) for s<=t
        # compute per head in vectorized manner: expand cb to heads by repeat group
        # [L,64,128] views via gather on g
        gidx = torch.arange(MAMBA_HEADS, device=dev) // rep
        cb_h = cb.index_select(0, gidx)                # [64,L,L]
        # decay difference [L,64,L] too large? L=64 => 262k*64=16M floats 64MB; avoid by head loop
        y_intra = torch.zeros(Lc, MAMBA_HEADS, MAMBA_HEAD_DIM, dtype=torch.float32, device=dev)
        tri = torch.tril(torch.ones(Lc, Lc, dtype=torch.bool, device=dev))
        # chunk over heads in groups of 16 for memory/speed
        for h0 in range(0, MAMBA_HEADS, 16):
            h1 = min(MAMBA_HEADS, h0 + 16)
            cl = clog[:, h0:h1].transpose(0, 1)        # [Hc,L]
            diff = cl[:, :, None] - cl[:, None, :]     # [Hc,L,L]
            diff = diff.masked_fill(~tri.unsqueeze(0), float('-inf'))
            dec = torch.exp(diff)
            kh = dec * dtc[:, h0:h1].transpose(0, 1)[:, None, :] * cb_h[h0:h1]
            # y_intra[:,h,d] = sum_s kh[h,t,s] * uc[s,h,d]
            uh = uc[:, h0:h1, :].permute(1, 0, 2)      # [Hc,L,64]
            y_intra[:, h0:h1, :] = torch.einsum('hts,hsd->thd', kh, uh)
        # inter-chunk: state at chunk start
        # Che [L,64,128] grouped from Cc
        Che = Cc.repeat_interleave(rep, dim=1)         # [L,64,128]
        inter = torch.einsum('hdn,lhn->lhd', state, Che) * exp_t[:, :, None]
        y[c0:c1] = y_intra + inter + D[None, :, None] * uc
        # update state: state_next = exp(clog[-1]) * state + sum_s exp(clog[-1]-clog[s])*dtc[s]*u_s (x) B_s
        ws = torch.exp(clog[-1:, :] - clog) * dtc      # [L,64]
        u_dec = uc * ws[:, :, None]                    # [L,64,64]
        Be = Bc.repeat_interleave(rep, dim=1)          # [L,64,128]
        state = state * torch.exp(clog[-1])[:, None, None] + torch.einsum('lhd,lhn->hdn', u_dec, Be)
    # gated grouped RMSNorm (float32 y, bf16 gate) then out_proj cast to bf16
    scan = rms_norm_gated(y.reshape(S, MAMBA_DIM), gate, w['mixer_norm'],
                          eps=cfg.rms_norm_eps, group_size=MAMBA_DIM // N_GROUPS).float()
    scan = scan.to(x.dtype)
    if return_state:
        if S >= 4:
            tail = bc[-4:].transpose(0, 1).contiguous()
        else:
            tail = torch.zeros(CONV_DIM, 4, dtype=bc.dtype, device=dev)
            if init_conv_tail is not None:
                prev = init_conv_tail.to(bc.dtype).transpose(0, 1)  # [S_prev?, C]? expect [C,3]
                # init_conv_tail [C,3]; prepend
                seq = torch.cat([init_conv_tail.to(bc.dtype).transpose(0, 1), bc], dim=0)
            else:
                seq = bc
            if seq.shape[0] >= 4:
                tail = seq[-4:].transpose(0, 1).contiguous()
            else:
                tail[:, 4 - seq.shape[0]:] = seq.transpose(0, 1)
        return scan, state.contiguous(), tail.contiguous()
    return scan


def mamba_prefill(x, w, cfg: NemotronConfig, chunk: int = 64):
    if x.shape[0] <= 128:
        scan = mamba_hf_exact_scan(x, w, cfg)
    else:
        scan = mamba_ssd_scan(x, w, cfg, chunk=chunk)
    return F.linear(scan, w['out_proj'])


def _pad_seq(t, pad):
    if t.dim() == 4:
        return F.pad(t, (0, 0, 0, 0, 0, pad, 0, 0), mode="constant", value=0)
    return F.pad(t, (0, 0, 0, pad, 0, 0), mode="constant", value=0)


def _chunks(t, pad, chunk):
    t = _pad_seq(t, pad)
    if t.dim() == 3:
        return t.reshape(t.shape[0], -1, chunk, t.shape[2])
    return t.reshape(t.shape[0], -1, chunk, t.shape[2], t.shape[3])


def _segment_sum(x):
    n = x.size(-1)
    x = x[..., None].expand(*x.size(), n)
    mask = torch.tril(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    out = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=0)
    return out.masked_fill(~mask, -torch.inf)


@torch.no_grad()
def mamba_hf_exact_scan(x, w, cfg: NemotronConfig):
    """HF torch_forward SSD chunk math (patched repeat_interleave), exact for S<=128."""
    hidden = x.unsqueeze(0)
    S = x.shape[0]
    proj = F.linear(hidden, w['in_proj']) if 'in_proj' in w else torch.cat(
        [F.linear(hidden, w['in_proj_q']), F.linear(hidden, w['in_proj_dt'])], dim=-1)
    gate = proj[:, :, :MAMBA_DIM]
    hbc = proj[:, :, MAMBA_DIM:MAMBA_DIM + CONV_DIM]
    dt = proj[:, :, MAMBA_DIM + CONV_DIM:]
    hbc = F.silu(F.conv1d(hbc.transpose(1, 2), w['conv1d_w'], w.get('conv1d_b'),
                          padding=CONV_K - 1, groups=CONV_DIM)[..., :S]).transpose(1, 2)
    hs, B, Cc = torch.split(hbc, [MAMBA_DIM, GROUP_SUM, GROUP_SUM], dim=-1)
    dtp = F.softplus(dt + w['dt_bias'])
    dtp = torch.clamp(dtp, cfg.time_step_limit[0], cfg.time_step_limit[1])
    A = -torch.exp(w['A_log'].float())
    hs = hs.reshape(1, S, -1, MAMBA_HEAD_DIM).float()
    B = B.reshape(1, S, -1, SSM_STATE).float()
    Cc = Cc.reshape(1, S, -1, SSM_STATE).float()
    rep = MAMBA_HEADS // N_GROUPS
    B = B.repeat_interleave(rep, dim=2)
    Cc = Cc.repeat_interleave(rep, dim=2)
    chunk = 128
    pad = (chunk - S % chunk) % chunk
    D_res = w['D'][..., None].float() * _pad_seq(hs, pad)
    hs_dt = hs * dtp[..., None]
    A_t = A.to(hs_dt.dtype) * dtp
    hs_c, A_c, B_c, C_c = [_chunks(t, pad, chunk) for t in (hs_dt, A_t, B, Cc)]
    A_c = A_c.permute(0, 3, 1, 2)
    Acs = torch.cumsum(A_c, dim=-1)
    L = torch.exp(_segment_sum(A_c))
    G = (C_c[:, :, :, None, :, :] * B_c[:, :, None, :, :, :]).sum(dim=-1)
    M = (G[..., None] * L.permute(0, 2, 3, 4, 1)[..., None]).sum(dim=-1)
    Y_diag = (M[..., None] * hs_c[:, :, None]).sum(dim=3)
    decay_states = torch.exp(Acs[:, :, :, -1:] - Acs)
    B_decay = B_c * decay_states.permute(0, -2, -1, 1)[..., None]
    states = (B_decay[..., None, :] * hs_c[..., None]).sum(dim=2)
    prev = torch.zeros_like(states[:, :1])
    states = torch.cat([prev, states], dim=1)
    decay_chunk = torch.exp(_segment_sum(F.pad(Acs[:, :, :, -1], (1, 0)))).transpose(1, 3)
    new_states = (decay_chunk[..., None, None] * states[:, :, None, ...]).sum(dim=1)
    states = new_states[:, :-1]
    state_decay_out = torch.exp(Acs)
    C_times = (C_c[..., None, :] * states[:, :, None, ...])
    Y_off = (C_times.sum(-1) * state_decay_out.permute(0, 2, 3, 1)[..., None])
    y = (Y_diag + Y_off).reshape(1, -1, MAMBA_HEADS, MAMBA_HEAD_DIM) + D_res
    y = y[:, :S].reshape(1, S, MAMBA_DIM)
    scan = rms_norm_gated(y, gate, w['mixer_norm'], eps=cfg.rms_norm_eps,
                          group_size=MAMBA_DIM // N_GROUPS)
    return scan.to(x.dtype)[0]


# ------------------------------------------------------------------ attention (NoPE GQA)
@torch.no_grad()
def attention_o_input(x, w, cfg: NemotronConfig):
    S = x.shape[0]
    q = F.linear(x, w['q_proj']).reshape(S, ATTN_HEADS, ATTN_HEAD_DIM).transpose(0, 1)
    k = F.linear(x, w['k_proj']).reshape(S, ATTN_KV_HEADS, ATTN_HEAD_DIM).transpose(0, 1)
    v = F.linear(x, w['v_proj']).reshape(S, ATTN_KV_HEADS, ATTN_HEAD_DIM).transpose(0, 1)
    rep = ATTN_HEADS // ATTN_KV_HEADS
    k = k[:, None].expand(ATTN_KV_HEADS, rep, S, ATTN_HEAD_DIM).reshape(ATTN_HEADS, S, ATTN_HEAD_DIM)
    v = v[:, None].expand(ATTN_KV_HEADS, rep, S, ATTN_HEAD_DIM).reshape(ATTN_HEADS, S, ATTN_HEAD_DIM)
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    o = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                                       is_causal=S > 1, dropout_p=0.0)
    return o[0].transpose(0, 1).contiguous().reshape(S, ATTN_HEADS * ATTN_HEAD_DIM)


@torch.no_grad()
def attention_prefill(x, w, cfg: NemotronConfig):
    return F.linear(attention_o_input(x, w, cfg), w['o_proj'])


# ------------------------------------------------------------------ MoE (top-6, relu^2)
@torch.no_grad()
def router_topk(hidden_states, gate_w, gate_bias, cfg: NemotronConfig):
    """FP32 router matching HF: sigmoid scores + correction bias, group mask, top-k norm*scale."""
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = F.linear(flat.float(), gate_w.float())
    scores = logits.sigmoid()
    scores_choice = scores + gate_bias.float().unsqueeze(0)
    if cfg.n_group > 1:
        gs = scores_choice.view(-1, cfg.n_group, cfg.n_routed_experts // cfg.n_group)
        gscore = gs.topk(2, dim=-1)[0].sum(dim=-1)
        gidx = torch.topk(gscore, k=cfg.topk_group, dim=-1, sorted=False)[1]
        mask = torch.zeros_like(gscore)
        mask.scatter_(1, gidx, 1)
        smask = mask.unsqueeze(-1).expand(-1, cfg.n_group, cfg.n_routed_experts // cfg.n_group).reshape(-1, cfg.n_routed_experts)
        scores_choice = scores_choice.masked_fill(~smask.bool(), 0.0)
    topk_idx = torch.topk(scores_choice, k=cfg.num_experts_per_tok, dim=-1, sorted=False)[1]
    topk_w = scores.gather(1, topk_idx)
    if cfg.norm_topk_prob:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    topk_w = topk_w * cfg.routed_scaling_factor
    return topk_idx, topk_w


@torch.no_grad()
def moe_prefill(x, w, cfg: NemotronConfig):
    """Top-6 routed experts + shared expert. w has gate.weight/bias, up/down arrays or stacked."""
    S = x.shape[0]
    topk_idx, topk_w = router_topk(x, w['gate_w'], w['gate_b'], cfg)
    final = torch.zeros(S, cfg.hidden_size, dtype=torch.float32, device=x.device)
    # routed experts: w['expert_up'] [E,1920,2688] padded or [E,1856,2688]; w['expert_down'] [E,2688,1920]
    up_all = w.get('expert_up'); down_all = w.get('expert_down')
    for e in range(cfg.n_routed_experts):
        tok, rank = torch.where(topk_idx == e)
        if tok.numel() == 0:
            continue
        xe = x.index_select(0, tok)
        if up_all is not None:
            upe = up_all[e]
            h = F.linear(xe, upe)
        else:
            h = F.linear(xe, w['expert_up'][e])
        h = h[:, :cfg.moe_intermediate_size]
        h = F.relu(h).square()
        if down_all is not None:
            dwe = down_all[e]
            if h.shape[-1] < dwe.shape[-1]:
                h = F.pad(h, (0, dwe.shape[-1] - h.shape[-1]))
            ye = F.linear(h, dwe)
        else:
            ye = F.linear(h, w['expert_down'][e])
        ew = topk_w[tok, rank].unsqueeze(-1)
        final.index_add_(0, tok, ye.float() * ew)
    # shared expert
    if 'shared_up' in w:
        hs = F.linear(x, w['shared_up']).relu().square()
        ys = F.linear(hs, w['shared_down'])
    else:
        hs = F.linear(x, w['shared_up']).relu().square()
        ys = F.linear(hs, w['shared_down'])
    out = final.to(x.dtype) + ys
    return out


def canonical_from_raw(raw, L: int):
    """Map HF raw layer state dict (prefix-stripped) to canonical model weights."""
    typ = LAYER_TYPES[L]
    w = {'block_norm': raw['norm.weight']}
    if typ == 'mamba':
        w['in_proj'] = raw['mixer.in_proj.weight']
        w['conv1d_w'] = raw['mixer.conv1d.weight']
        w['conv1d_b'] = raw['mixer.conv1d.bias']
        w['dt_bias'] = raw['mixer.dt_bias']
        w['A_log'] = raw['mixer.A_log']
        w['D'] = raw['mixer.D']
        w['mixer_norm'] = raw['mixer.norm.weight']
        w['out_proj'] = raw['mixer.out_proj.weight']
    elif typ == 'attention':
        for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            w[k] = raw[f'mixer.{k}.weight']
    elif typ == 'moe':
        w['gate_w'] = raw['mixer.gate.weight']
        w['gate_b'] = raw['mixer.gate.e_score_correction_bias']
        w['shared_up'] = raw['mixer.shared_experts.up_proj.weight']
        w['shared_down'] = raw['mixer.shared_experts.down_proj.weight']
        up = [None] * N_EXPERTS
        dn = [None] * N_EXPERTS
        for k, v in raw.items():
            if k.startswith('mixer.experts.'):
                parts = k.split('.')
                e = int(parts[2])
                if parts[3] == 'up_proj':
                    up[e] = v
                elif parts[3] == 'down_proj':
                    dn[e] = v
        assert all(x is not None for x in up) and all(x is not None for x in dn)
        w['expert_up'] = up
        w['expert_down'] = dn
    return w


def load_canonical_layer(store, L: int, device='cuda:0', dtype=None):
    raw = store.load_layer(L, device=device, dtype=dtype)
    return canonical_from_raw(raw, L)


# ------------------------------------------------------------------ layer forward
@torch.no_grad()
def layer_forward(x, w, cfg: NemotronConfig, L: int):
    typ = cfg.layer_types[L]
    residual = x
    h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
    if typ == 'mamba':
        y = mamba_prefill(h, w, cfg)
    elif typ == 'moe':
        y = moe_prefill(h, w, cfg)
    elif typ == 'attention':
        y = attention_prefill(h, w, cfg)
    else:
        raise ValueError(typ)
    return residual + y


@torch.no_grad()
def final_norm(x, w_final, cfg):
    return rms_norm(x, w_final, cfg.rms_norm_eps)


@torch.no_grad()
def logits_from_hidden(x, head_w, dtype=torch.float32):
    # HF: lm_head(hidden.to(bf16)).float()
    xb = x.to(head_w.dtype)
    return F.linear(xb, head_w).to(dtype)
