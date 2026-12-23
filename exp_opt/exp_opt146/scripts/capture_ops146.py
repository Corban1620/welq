"""Layer-forward capture helpers for NemoChonk calibration/Hessian collection.

Functions mirror welq.models.nemochonk forwards exactly, adding optional input-Hessian
accumulation hooks. Pure PyTorch, no exp_opt imports outside scripts.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from welq.models.nemochonk import (dequantize_mxfp4, clamped_relu2, rms_norm, wide_read, wide_write)


class Capture:
    """GPU Hessian accumulator for one layer pass."""
    def __init__(self, cfg, spec, device='cuda:0', expert_h2_sample_every=100):
        self.cfg = cfg; self.spec = spec; self.dev = torch.device(device)
        self.H = {}
        self.sample_every = int(expert_h2_sample_every)
        self.chunk_idx = 0
        self.sampled_total = 0.0
        self.is_moe = (spec['ffn_type'] == 'moe')
        self.is_dense = (spec['ffn_type'] == 'dense')
        self.mixer_type = spec['mixer_type']
        self.d_o = cfg.gdp_v_head_dim * cfg.gdp_n_qk_heads if self.mixer_type == 'gdp' else cfg.num_attention_heads * cfg.head_dim
        # lazy expert arrays
        self.H1 = None; self.H2mean = None; self.H2diag = None; self.counts = None

    def _ensure(self, name, n):
        if name not in self.H:
            self.H[name] = torch.zeros((n, n), dtype=torch.float32, device=self.dev)
        return self.H[name]

    @torch.no_grad()
    def add(self, name, x):
        """Accumulate sum_i x_i^T x_i into H[name] (x [..., N] any leading dims)."""
        N = x.shape[-1]
        H = self._ensure(name, N)
        xf = x.detach().reshape(-1, N).float()
        H.addmm_(xf.T, xf)
        del xf

    def expert_init(self):
        if self.H1 is None:
            cfg = self.cfg; E = cfg.moe_num_experts; lat = cfg.moe_expert_latent_dim; hid = cfg.moe_expert_hidden_dim
            self.H1 = torch.zeros((E, lat, lat), dtype=torch.float32, device=self.dev)
            self.H2mean = torch.zeros((hid, hid), dtype=torch.float32, device=self.dev)
            self.H2diag = torch.zeros((E, hid), dtype=torch.float32, device=self.dev)
            self.counts = torch.zeros((E,), dtype=torch.float32, device=self.dev)

    @torch.no_grad()
    def add_expert(self, e, x1, a2):
        """Accumulate H1[e] from w1 inputs x1 [n,768]; H2diag[e] from w2 inputs a2 [n,4096]; H2mean sampled."""
        xf = x1.float(); self.H1[e].addmm_(xf.T, xf); del xf
        self.H2diag[e].add_(a2.float().square().sum(0))
        n = int(x1.shape[0])
        if self.chunk_idx % self.sample_every == 0:
            af = a2.float(); self.H2mean.addmm_(af.T, af); del af
            self.sampled_total += float(n)
        self.counts[e] += float(n)


@torch.no_grad()
def gdp_forward_capture(x, w, cfg, hook, cache=None, layer_idx=0):
    bsz, seq_len, _ = x.shape; dtype = x.dtype
    q0 = F.linear(x, w['mixer.q_proj.weight']); k0 = F.linear(x, w['mixer.k_proj.weight'])
    v0 = F.linear(x, w['mixer.v_proj.weight']); z = F.linear(x, w['mixer.o_gate_proj.weight'])
    a = F.linear(x, w['mixer.decay_proj.weight']); b = F.linear(x, w['mixer.beta_proj.weight'])
    H = cfg.gdp_n_qk_heads; P = cfg.gdp_num_householder; Dk = cfg.gdp_qk_head_dim; Dv = cfg.gdp_v_head_dim
    d_q = H * Dk; d_k = H * P * Dk; d_v = H * P * Dv; d_o = H * Dv
    qkv = torch.cat([q0, k0, v0], dim=-1)
    w_conv = torch.cat([w['mixer.q_conv1d'], w['mixer.k_conv1d'], w['mixer.v_conv1d']], dim=0)
    d_tot = qkv.shape[-1]; pad_len = cfg.gdp_conv_kernel_size - 1
    x_ch = qkv.transpose(1, 2)
    if cache is not None and cache.conv_states[layer_idx] is not None:
        x_full = torch.cat([cache.conv_states[layer_idx], x_ch], dim=-1)
    else:
        x_full = torch.cat([x_ch.new_zeros((bsz, d_tot, pad_len)), x_ch], dim=-1)
    if cache is not None:
        cache.conv_states[layer_idx] = x_full[:, :, -pad_len:].contiguous()
    if seq_len == 1:
        conv_out = (x_full.float() * w_conv.float().unsqueeze(0)).sum(dim=-1, keepdim=True).to(x_full.dtype)
    else:
        conv_out = F.conv1d(x_full, w_conv.unsqueeze(1), bias=None, stride=1, padding=0, groups=d_tot)
    conv_out = F.silu(conv_out).transpose(1, 2)
    q_tilde, k_tilde, v_tilde = torch.split(conv_out, [d_q, d_k, d_v], dim=-1)
    q = q_tilde.view(bsz, seq_len, H, Dk).float()
    k = k_tilde.view(bsz, seq_len, H, P, Dk).float()
    v = v_tilde.view(bsz, seq_len, H, P, Dv).float()
    beta = torch.sigmoid(b.view(bsz, seq_len, H, P).float())
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (Dk ** -0.5)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    g = -torch.exp(w['mixer.A_log'].float()).view(1, 1, H) * F.softplus(
        a.float() + w['mixer.dt_bias'].float().view(1, 1, H))
    if cfg.gdp_decay_lower_bound is not None:
        g = torch.clamp(g, min=cfg.gdp_decay_lower_bound)
    decay = torch.exp(g)
    if cache is not None and cache.recur_states[layer_idx] is not None:
        state = cache.recur_states[layer_idx].float()
    else:
        state = x.new_zeros((bsz, H, Dv, Dk), dtype=torch.float32)
    outputs = []
    for t in range(seq_len):
        state = state * decay[:, t, :, None, None]
        for p in range(P):
            kt = k[:, t, :, p, :]; vt = v[:, t, :, p, :]; bt = beta[:, t, :, p, None]
            pred = torch.matmul(state, kt.unsqueeze(-1)).squeeze(-1)
            delta = (vt - pred) * bt
            state = state + delta.unsqueeze(-1) * kt.unsqueeze(-2)
        o_t = torch.matmul(state, q[:, t, :, :].unsqueeze(-1)).squeeze(-1)
        outputs.append(o_t)
    if cache is not None:
        cache.recur_states[layer_idx] = state
    o = torch.stack(outputs, dim=1)
    u = o * F.silu(z.float().view(bsz, seq_len, H, Dv))
    u = u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
    u = (u.reshape(bsz, seq_len, d_o) * w['mixer.o_norm'].float()).to(dtype)
    if hook is not None:
        hook.add('o', u)
    return F.linear(u, w['mixer.o_proj.weight'])


@torch.no_grad()
def sparse_mqa_forward_capture(x, w, cfg, hook, cache=None, layer_idx=0, attention_mask=None):
    bsz, seq_len, _ = x.shape; dtype = x.dtype
    num_heads = cfg.num_attention_heads; num_kv_heads = cfg.num_key_value_heads; head_dim = cfg.head_dim
    scale = head_dim ** -0.5; dsa_topk = cfg.dsa_topk; dsa_n_heads = cfg.dsa_n_heads
    dsa_head_dim = cfg.dsa_head_dim; dsa_norm_eps = cfg.dsa_norm_eps
    dsa_weight_scale = (dsa_head_dim * dsa_n_heads) ** -0.5
    q = F.linear(x, w['mixer.q_proj.weight']).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = F.linear(x, w['mixer.k_proj.weight']).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(x, w['mixer.v_proj.weight']).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    k_idx = F.layer_norm(F.linear(x, w['mixer.indexer_wk.weight']).float(), (dsa_head_dim,),
                         w['mixer.indexer_k_norm.weight'].float(), w['mixer.indexer_k_norm.bias'].float(),
                         dsa_norm_eps).to(dtype)
    past_len = 0
    if cache is not None:
        if cache.key_cache[layer_idx] is not None:
            past_len = int(cache.key_cache[layer_idx].shape[2])
        k_all, v_all, k_idx_all = cache.update_kv(k, v, k_idx, layer_idx)
    else:
        k_all, v_all, k_idx_all = k, v, k_idx
    kv_len = k_all.shape[2]
    q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]
    k_pos = torch.arange(kv_len, device=x.device)[None, :]
    allowed = (k_pos <= q_pos)
    if attention_mask is not None:
        allowed = allowed.unsqueeze(0) & attention_mask[:, None, :].bool()
    else:
        allowed = allowed.unsqueeze(0).expand(bsz, -1, -1)
    if kv_len > dsa_topk:
        q_in = F.layer_norm(x.float(), (cfg.hidden_size,), w['mixer.indexer_q_input_norm.weight'].float(),
                            w['mixer.indexer_q_input_norm.bias'].float(), dsa_norm_eps).to(dtype)
        q_idx = F.linear(q_in, w['mixer.indexer_wq_b.weight']).view(bsz, seq_len, dsa_n_heads, dsa_head_dim).float()
        w_idx = F.linear(x, w['mixer.indexer_weights_proj.weight']).float() * dsa_weight_scale
        dot = torch.einsum('bthd,bsd->bths', q_idx, k_idx_all.float())
        idx_scores = (F.relu(dot) * w_idx.unsqueeze(-1)).sum(dim=2)
        idx_scores = idx_scores.masked_fill(~allowed, float('-inf'))
        topk_indices = torch.topk(idx_scores, k=dsa_topk, dim=-1).indices
        sparse_allowed = torch.zeros_like(allowed); sparse_allowed.scatter_(-1, topk_indices, True)
        allowed = allowed & sparse_allowed
    k_exp = k_all.expand(-1, num_heads, -1, -1); v_exp = v_all.expand(-1, num_heads, -1, -1)
    if kv_len <= dsa_topk and attention_mask is None and seq_len == kv_len:
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
    else:
        attn_bias = torch.zeros((bsz, 1, seq_len, kv_len), dtype=q.dtype, device=q.device)
        attn_bias.masked_fill_(~allowed.unsqueeze(1), torch.finfo(q.dtype).min)
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_bias, scale=scale)
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
    if hook is not None:
        hook.add('o', attn_out)
    return F.linear(attn_out, w['mixer.o_proj.weight'])


@torch.no_grad()
def dense_ffn_forward_capture(x, w, cfg, hook):
    h = clamped_relu2(F.linear(x, w['ffn.w1.weight']), cfg.squared_relu_tanh_clamp_scale)
    if hook is not None:
        hook.add('ffn_h', h)
    return F.linear(h, w['ffn.w2.weight'])


@torch.no_grad()
def shortcut_moe_forward_capture(streams_pre, x_shared, w, cfg, hook):
    latent = cfg.moe_expert_latent_dim; top_k = cfg.moe_num_experts_per_tok
    clamp_scale = cfg.squared_relu_tanh_clamp_scale
    x_sc = rms_norm(wide_read(streams_pre, w['ffn.shortcut_moe_reader.read_logit']),
                    w['ffn.shortcut_moe_pre_norm.weight'], cfg.rms_norm_eps)
    bsz, seq_len, _ = x_sc.shape; dtype = x_sc.dtype
    if hook is not None:
        hook.add('xsc', x_sc)
    router_logits = F.linear(x_sc.float(), w['ffn.gate.weight'].float())
    router_scores = torch.sigmoid(router_logits)
    if cfg.moe_router_bias_space == 'score':
        sel_scores = router_scores + w['ffn.router_biases'].float()
    elif cfg.moe_router_bias_space == 'logit':
        sel_scores = router_logits + w['ffn.router_biases'].float()
    else:
        raise ValueError(cfg.moe_router_bias_space)
    topk_idx = torch.topk(sel_scores, k=top_k, dim=-1).indices
    topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * cfg.moe_routed_scale
    z_in = F.linear(x_sc, w['ffn.routed_expert_down_proj.weight']).reshape(-1, latent)
    flat_idx = topk_idx.reshape(-1, top_k); flat_w = topk_w.reshape(-1, top_k)
    pre_dequant = 'ffn.experts_w1' in w
    z_out = torch.zeros_like(z_in, dtype=torch.float32)
    for eid in torch.unique(flat_idx).tolist():
        tok_pos, slot_pos = torch.where(flat_idx == eid)
        if pre_dequant:
            w1 = w['ffn.experts_w1'][eid]; w2 = w['ffn.experts_w2'][eid]
        else:
            w1 = dequantize_mxfp4(w['ffn.experts_w1_weight'][eid], w['ffn.experts_w1_scale'][eid], dtype)
            w2 = dequantize_mxfp4(w['ffn.experts_w2_weight'][eid], w['ffn.experts_w2_scale'][eid], dtype)
        x1 = z_in[tok_pos]
        hpre = F.linear(x1, w1)
        h = clamped_relu2(hpre, clamp_scale)
        if hook is not None:
            hook.add_expert(eid, x1, h)
        out = F.linear(h, w2).float() * flat_w[tok_pos, slot_pos].unsqueeze(-1)
        z_out.index_add_(0, tok_pos, out)
    z_out = rms_norm(z_out.to(dtype).view(bsz, seq_len, latent), w['ffn.routed_expert_norm.weight'], cfg.rms_norm_eps)
    if hook is not None:
        hook.add('zup', z_out)
    u_routed = F.linear(z_out, w['ffn.routed_expert_up_proj.weight'])
    hs = clamped_relu2(F.linear(x_shared, w['ffn.shared_w1.weight']), clamp_scale)
    if hook is not None:
        hook.add('shared_h', hs)
    u_shared = F.linear(hs, w['ffn.shared_w2.weight'])
    return u_routed + u_shared


@torch.no_grad()
def decoder_layer_forward_capture(streams, w, cfg, spec, hook=None, cache=None, layer_idx=0, attention_mask=None):
    streams_pre = streams
    x_mix = rms_norm(wide_read(streams_pre, w['attention_connection.reader.read_logit']),
                     w['attention_norm.weight'], cfg.rms_norm_eps)
    if hook is not None:
        hook.add('xmix', x_mix)
    if spec['mixer_type'] == 'gdp':
        u_mix = gdp_forward_capture(x_mix, w, cfg, hook, cache=cache, layer_idx=layer_idx)
    else:
        u_mix = sparse_mqa_forward_capture(x_mix, w, cfg, hook, cache=cache, layer_idx=layer_idx,
                                           attention_mask=attention_mask)
    streams_mid = wide_write(streams_pre, u_mix, w['attention_connection.writer.write_logit'],
                             w['attention_connection.writer.retention_logit'], cfg.wide_residual_max_forget)
    if spec['ffn_type'] == 'none':
        return streams_mid
    x_ffn = rms_norm(wide_read(streams_mid, w['ffn_connection.reader.read_logit']),
                     w['ffn_norm.weight'], cfg.rms_norm_eps)
    if hook is not None:
        hook.add('xffn', x_ffn)
    if spec['ffn_type'] == 'dense':
        u_ffn = dense_ffn_forward_capture(x_ffn, w, cfg, hook)
    else:
        u_ffn = shortcut_moe_forward_capture(streams_pre, x_ffn, w, cfg, hook)
    return wide_write(streams_mid, u_ffn, w['ffn_connection.writer.write_logit'],
                      w['ffn_connection.writer.retention_logit'], cfg.wide_residual_max_forget)
