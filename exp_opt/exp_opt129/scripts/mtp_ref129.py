"""BF16-weight Qwen4 MTP reference implementation for exp129 calibration and parity.

Implements the 31-tensor mtp.* draft head: input combine over the trunk pre-collapse
hyper-connection stream stack (pre_fc_norm_hidden grouped RMSNorm over 4x2048 streams,
pre_fc_norm_embedding RMSNorm, fc_hidden per stream + fc_embedding broadcast), one
Qwen4 QSA decoder block (attn/mlp hyper-connections, gated QSA attention, shared+top8
routed MoE), and the combine-less final hyper_connection_mixer.  Dense causal attention
is exact for contexts <= 2050 positions; this covers the 32-step parity test and all
calibration windows (truncated <= 2048 tokens).
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
BASE = ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8'
HIDDEN = 2048
HC = 4
EPS = 1e-6

KEYMAP = {
    'pre_fc_norm_embedding': 'mtp.pre_fc_norm_embedding.weight',
    'pre_fc_norm_hidden': 'mtp.pre_fc_norm_hidden.weight',
    'fc_embedding': 'mtp.fc_embedding.weight',
    'fc_hidden': 'mtp.fc_hidden.weight',
    'attn_hc_norm': 'mtp.layers.0.attn_hyper_connection.hc_norm.weight',
    'attn_down': 'mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight',
    'attn_up': 'mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight',
    'attn_inject': 'mtp.layers.0.attn_hyper_connection.block_inject_weight.weight',
    'mlp_hc_norm': 'mtp.layers.0.mlp_hyper_connection.hc_norm.weight',
    'mlp_down': 'mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight',
    'mlp_up': 'mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight',
    'mlp_inject': 'mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight',
    'mixer_hc_norm': 'mtp.hyper_connection_mixer.hc_norm.weight',
    'mixer_down': 'mtp.hyper_connection_mixer.input_mix_weight_down.weight',
    'mixer_up': 'mtp.hyper_connection_mixer.input_mix_weight_up.weight',
    'q_proj': 'mtp.layers.0.self_attn.q_proj.weight',
    'k_proj': 'mtp.layers.0.self_attn.k_proj.weight',
    'v_proj': 'mtp.layers.0.self_attn.v_proj.weight',
    'o_proj': 'mtp.layers.0.self_attn.o_proj.weight',
    'q_norm': 'mtp.layers.0.self_attn.q_norm.weight',
    'k_norm': 'mtp.layers.0.self_attn.k_norm.weight',
    'idx_w': 'mtp.layers.0.self_attn.indexer.index_qk_proj.weight',
    'idx_qln': 'mtp.layers.0.self_attn.indexer.q_layernorm.weight',
    'idx_kln': 'mtp.layers.0.self_attn.indexer.k_layernorm.weight',
    'router_w': 'mtp.layers.0.mlp.gate.weight',
    'shared_gate_w': 'mtp.layers.0.mlp.shared_expert.gate_proj.weight',
    'shared_up_w': 'mtp.layers.0.mlp.shared_expert.up_proj.weight',
    'shared_down_w': 'mtp.layers.0.mlp.shared_expert.down_proj.weight',
    'shared_expert_gate_w': 'mtp.layers.0.mlp.shared_expert_gate.weight',
    'exp_gu': 'mtp.layers.0.mlp.experts.gate_up_proj',
    'exp_down': 'mtp.layers.0.mlp.experts.down_proj',
}


def load_mtp_state(dtype=torch.float32, device='cpu', with_embed=False, with_lm_head=False):
    from safetensors import safe_open
    base = BASE
    wm = json.load(open(base / 'model.safetensors.index.json'))['weight_map']
    state = {}
    by_shard = {}
    for short, full in KEYMAP.items():
        by_shard.setdefault(wm[full], []).append((short, full))
    extra = {}
    if with_embed:
        k = 'model.language_model.embed_tokens.weight'
        by_shard.setdefault(wm[k], []).append(('__embed__', k))
    if with_lm_head:
        k = 'lm_head.weight'
        by_shard.setdefault(wm[k], []).append(('__lm_head__', k))
    for sh, items in by_shard.items():
        with safe_open(str(base / sh), framework='pt', device='cpu') as f:
            for short, full in items:
                if short.startswith('__'):
                    extra[short] = f.get_tensor(full).to(device=device, dtype=dtype).contiguous()
                else:
                    state[short] = f.get_tensor(full).to(device=device, dtype=dtype).contiguous()
    return state, extra


def make_rope(max_ctx, device='cpu', dtype=torch.float32):
    cfg = json.load(open(BASE / 'config.json'))['text_config']
    theta = cfg['rope_parameters']['rope_theta']
    partial = cfg['rope_parameters'].get('partial_rotary_factor', 1.0)
    head_dim = cfg['head_dim']
    dim = int(head_dim * partial)  # 64
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    pos = torch.arange(max_ctx + 8, dtype=torch.float32)[:, None]
    freqs = pos * inv[None, :]
    cos32 = freqs.cos().to(device=device, dtype=dtype)
    sin32 = freqs.sin().to(device=device, dtype=dtype)
    return cos32, sin32


def rope_partial(x, cos32, sin32):
    # x [..., L, H, D]: rotate first 64 dims in rotate_half style; cos32/sin32 [L,32]
    D = x.shape[-1]
    xr = x[..., :64]
    x1 = xr[..., :32]
    x2 = xr[..., 32:64]
    c = cos32
    s = sin32
    # align trailing dims: x [..., L, H, D] vs c [L,32]
    while c.ndim < x.ndim:
        c = c.unsqueeze(0)
    while c.shape[-2] != x.shape[-2]:
        c = c.unsqueeze(-2)
    s = s.reshape(c.shape)
    # simpler explicit broadcast for [B,L,H,D] -> use c shape [1,L,1,32] caller
    pass


def _rope_last64(x, c, s):
    # x [..., D], c/s broadcastable to x[..., :32]
    o1 = x[..., :32] * c - x[..., 32:64] * s
    o2 = x[..., 32:64] * c + x[..., :32] * s
    return torch.cat((o1, o2, x[..., 64:]), dim=-1)


def rmsnorm(x, w, eps=EPS, group_size=None):
    xf = x.float()
    if group_size and x.shape[-1] != group_size:
        shp = x.shape
        y = xf.reshape(*shp[:-1], shp[-1] // group_size, group_size)
        r = torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        y = y * r * (1.0 + w.float().reshape(shp[-1] // group_size, group_size))
        return y.reshape(shp).to(x.dtype)
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    wf = 1.0 + w.float()
    if wf.numel() == xf.shape[-1]:
        wf = wf.reshape(xf.shape[-1])
    elif xf.ndim >= 2 and wf.numel() == xf.shape[-2] * xf.shape[-1]:
        wf = wf.reshape(xf.shape[-2], xf.shape[-1])
    else:
        wf = wf.reshape(*([1] * (xf.ndim - wf.ndim)), *wf.shape)
    return (xf * r * wf).to(x.dtype)


class MTPRef:
    def __init__(self, dtype=torch.float32, device='cpu', with_embed=False, with_lm_head=False):
        self.dtype = dtype
        self.device = torch.device(device)
        self.w, self.extra = load_mtp_state(dtype=dtype, device=device,
                                            with_embed=with_embed, with_lm_head=with_lm_head)
        self.cos32, self.sin32 = make_rope(4096, device=device, dtype=dtype)

    def _linear(self, x, key):
        return F.linear(x, self.w[key])

    def hc_prep(self, streams, hc_norm, down, up, inject=None):
        # streams [L,4,2048]; grouped RMSNorm then flatten for low-rank projections
        L = streams.shape[0]
        normed = rmsnorm(streams, self.w[hc_norm], group_size=HIDDEN)  # [L,4,2048]
        nf = normed.reshape(L, HC * HIDDEN)
        dn = self._linear(nf, down)
        wmix = torch.sigmoid(self._linear(F.silu(dn * 0.25), up))
        wmix = wmix.view(L, HC, HIDDEN)
        mixed = (wmix * normed).mean(dim=1)
        inj = None
        if inject is not None:
            inj = 2.0 * torch.sigmoid(self._linear(nf, inject) * 0.25)
        return mixed, normed, inj

    def forward(self, target_hidden, input_ids=None, input_emb=None, pos_start=0,
                past_kv=None, capture=None, valid=None):
        """Run the MTP block on L rows.

        target_hidden: [L,8192] or [L,4,2048]
        input_ids: [L] next-token ids (needs extra['__embed__']) or input_emb [L,2048]
        pos_start: first absolute position of these rows (past_kv holds <=pos_start rows)
        past_kv: optional dict(k [P,2,256], v [P,2,256]) already rotated/normed
        capture: optional Hessian accumulator dict
        Returns dict(mixed [L,2048], pre_mixer_streams [L,4,2048], logits? none,
                     kv=(k_new_headcache, v_new_headcache) if past_kv not None or always)
        """
        dev = self.device; dt = self.dtype; L = target_hidden.shape[0]
        th = target_hidden.to(device=dev, dtype=torch.float32).reshape(L, HC, HIDDEN)
        # hidden branch grouped RMSNorm over each 2048 stream
        hs = th * torch.rsqrt(th.pow(2).mean(-1, keepdim=True) + EPS)
        hs = hs * (1.0 + self.w['pre_fc_norm_hidden'].float().reshape(HC, HIDDEN))
        hs = hs.to(dt).reshape(L, HC, HIDDEN)
        # fc_hidden per stream
        h2 = torch.matmul(hs, self.w['fc_hidden'].t())  # [L,4,2048]
        if input_emb is None:
            assert input_ids is not None and '__embed__' in self.extra
            emb = self.extra['__embed__'][input_ids.to(dev)].to(dt)
        else:
            emb = input_emb.to(device=dev, dtype=dt)
        en = rmsnorm(emb, self.w['pre_fc_norm_embedding'])
        e2 = self._linear(en, 'fc_embedding')
        streams = (h2.float() + e2.float().unsqueeze(1)).to(dt)  # [L,4,2048]

        # ---- attention hyper-connection ----
        attn_mixed, attn_normed, attn_inj = self.hc_prep(
            streams, 'attn_hc_norm', 'attn_down', 'attn_up', 'attn_inject')
        if capture is not None:
            xf = attn_mixed.float()
            if valid is not None: xf = xf[valid]
            capture['attn_mixed'].addmm_(xf.t(), xf)
        # ---- QSA dense causal attention ----
        qfull = self._linear(attn_mixed, 'q_proj').view(L, 16, 512)
        qraw = qfull[:, :, :256]
        gate = qfull[:, :, 256:]
        kraw = self._linear(attn_mixed, 'k_proj').view(L, 2, 256)
        vraw = self._linear(attn_mixed, 'v_proj').view(L, 2, 256)
        qn = rmsnorm(qraw, self.w['q_norm'], group_size=256)
        kn = rmsnorm(kraw, self.w['k_norm'], group_size=256)
        pos = torch.arange(pos_start, pos_start + L, device=dev)
        c = self.cos32[pos].unsqueeze(1)  # [L,1,32]
        s = self.sin32[pos].unsqueeze(1)
        qrot = _rope_last64(qn, c, s)
        krot = _rope_last64(kn, c, s)
        # past_kv holds [P,2,256] already rotated
        if past_kv is not None and past_kv.get('k') is not None:
            kk = torch.cat((past_kv['k'].to(device=dev, dtype=dt), krot), dim=0)
            vv = torch.cat((past_kv['v'].to(device=dev, dtype=dt), vraw), dim=0)
        else:
            kk, vv = krot, vraw
        total = kk.shape[0]
        # GQA: 8 query heads per kv head (16 q heads, 2 kv heads)
        # query [16,L,256] ; key repeat [16,total,256]
        qh = qrot.permute(1, 0, 2)  # [16,L,256]
        kh = kk.permute(1, 0, 2).unsqueeze(1).repeat(1, 8, 1, 1).reshape(16, total, 256)
        vh = vv.permute(1, 0, 2).unsqueeze(1).repeat(1, 8, 1, 1).reshape(16, total, 256)
        scores = torch.matmul(qh.float(), kh.float().transpose(1, 2)) * (256.0 ** -0.5)
        qpos = torch.arange(pos_start, pos_start + L, device=dev)
        kpos = torch.arange(total, device=dev)
        mask = kpos[None, :] <= qpos[:, None]
        scores = scores.masked_fill(~mask[None, :, :], float('-inf'))
        p = torch.softmax(scores, dim=-1).to(qh.dtype)
        ao = torch.matmul(p, vh).permute(1, 0, 2)  # [L,16,256]
        attn_g = (ao.reshape(L, 4096).float() * torch.sigmoid(gate.reshape(L, 4096).float())).to(dt)
        if capture is not None:
            xf = attn_g.float()
            if valid is not None: xf = xf[valid]
            capture['attn_o'].addmm_(xf.t(), xf)
        aout = self._linear(attn_g, 'o_proj')
        # stream injection after attention
        streams = (streams.float() + aout.float().unsqueeze(1) * attn_inj.float().unsqueeze(-1)).to(dt)
        # ---- MLP hyper-connection ----
        mlp_mixed, mlp_normed, mlp_inj = self.hc_prep(
            streams, 'mlp_hc_norm', 'mlp_down', 'mlp_up', 'mlp_inject')
        if capture is not None:
            xf = mlp_mixed.float()
            if valid is not None: xf = xf[valid]
            capture['mlp_mixed'].addmm_(xf.t(), xf)
        # shared expert
        sg = F.silu(self._linear(mlp_mixed, 'shared_gate_w'))
        su = self._linear(mlp_mixed, 'shared_up_w')
        sact = sg * su
        if capture is not None:
            xf = sact.float()
            if valid is not None: xf = xf[valid]
            capture['shared_down'].addmm_(xf.t(), xf)
        shared = self._linear(sact, 'shared_down_w')
        shared_logit = self._linear(mlp_mixed, 'shared_expert_gate_w')
        shared = shared * torch.sigmoid(shared_logit)
        # router top-8 normalized probs (fp32 softmax, cast back to dtype as HF)
        rlog = F.linear(mlp_mixed, self.w['router_w']).float()
        probs = torch.softmax(rlog, dim=-1)
        topv, topi = torch.topk(probs, 8, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True)
        topv = topv.to(dt)
        routed = torch.zeros((L, HIDDEN), dtype=dt, device=dev)
        # expert loop (same order as HF experts.forward: expert then token)
        if capture is not None:
            flat = topi.reshape(-1)
            cnt = torch.bincount(flat, minlength=256).detach().cpu().numpy()
            capture['counts'][:] += cnt
        for e in torch.unique(topi).tolist():
            pos_e, tok_e = torch.where((topi == e).T)
            cur = mlp_mixed[tok_e]
            gu = F.linear(cur, self.w['exp_gu'][e])
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            if capture is not None:
                sel = torch.ones_like(tok_e, dtype=torch.bool) if valid is None else valid[tok_e]
                if bool(sel.any()):
                    cv = cur[sel].float(); av = act[sel].float()
                    capture['H_ex'][e].addmm_(cv.t(), cv)
                    capture['H_exd'][e].addmm_(av.t(), av)
                    del cv, av
            y = F.linear(act, self.w['exp_down'][e]) * topv[tok_e, pos_e, None]
            routed.index_add_(0, tok_e, y.to(dt))
        mlp_out = routed + shared
        streams = (streams.float() + mlp_out.float().unsqueeze(1) * mlp_inj.float().unsqueeze(-1)).to(dt)
        # ---- combine-less final mixer ----
        mixer_mixed, _, _ = self.hc_prep(streams, 'mixer_hc_norm', 'mixer_down', 'mixer_up', None)
        return dict(mixed=mixer_mixed, pre_mixer_streams=streams,
                    kv=dict(k=kk, v=vv))

    def forward_step(self, target_hidden, token_id_or_emb=None, input_ids=None, pos=0,
                     cache=None, capture=None):
        """Single-step convenience with an owned KV cache dict(k,v)."""
        emb = None; ids = input_ids
        if input_ids is None:
            if isinstance(token_id_or_emb, torch.Tensor) and token_id_or_emb.dim() >= 1 and token_id_or_emb.shape[-1] == 2048:
                emb = token_id_or_emb.reshape(1, 2048)
            else:
                ids = torch.tensor([int(token_id_or_emb)], dtype=torch.long, device=self.device)
        out = self.forward(target_hidden.reshape(1, -1), input_ids=ids, input_emb=emb,
                           pos_start=pos, past_kv=cache, capture=capture)
        if cache is not None:
            cache['k'] = out['kv']['k']; cache['v'] = out['kv']['v']
        return out
