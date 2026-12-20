"""Layer-major BF16-dequant prompt prefill for the Muse-Glimmer WELQ engine.

WELQ MR GEMV chunks (M=2/4/8) reread all 8.9 GB of packed weights per chunk, which
makes even a 155-token Muse chat prompt ~20 chunks = ~180 GB of weight traffic. This
module instead dequantizes one layer at a time to BF16, runs a torch BF16 layer forward
for the prompt sequence (causal local-window/global attention), populates the engine's
BF16 KV caches (local ring + global append), optionally captures the 5 DFlash target
taps, and evaluates the exact INT6 head on the final position for the pending token.
Requires kv_mode=0 (bf16) and T <= 1024 (scores memory).
"""
from __future__ import annotations
import gc
import torch
import torch.nn.functional as F

from welq.io.checkpoint import load_struct_safetensors
from welq.models.muse_glimmer import (centered_rms_norm, rms_norm_weightless, build_rope_tables,
                                      apply_rope, make_attention_mask, PROJ_KEYS, NORM_KEYS)
from welq.quant.moe_quant import deterministic_signs, had_cols_block, had_rows_block, choose_blk
from welq.codebooks.col256 import build_lut



_LUTS_F32 = {}


def _lut_f32(n_lut, dev):
    key = (int(n_lut), str(dev))
    t = _LUTS_F32.get(key)
    if t is None:
        t = torch.from_numpy(build_lut(int(n_lut)).astype('float32').copy()).to(dev).contiguous()
        _LUTS_F32[key] = t
    return t


@torch.no_grad()
def _fast_dequant_matrix(mat, dev, extg, scratch):
    """Exact WELQ -> BF16 matrix dequant via gemv_col256 dequant_col256_fp16 (fp16-exact
    codebook values) + float32 Hadamard/scales transforms (matches decode_U_batch)."""
    M = int(mat['M']); N = int(mat['N']); k = int(mat['k'])
    k2 = int(mat.get('k_alt', 0) or 0); L = int(mat['L']); nl = int(mat['n_lut'])
    tb = int(mat.get('tb_mode', 2))
    logn = 7 if nl == 128 else 10
    packed = mat['packed'].to(dev).contiguous()
    outT = scratch[:N * M].view(N, M)
    extg.dequant_col256_fp16(packed, outT, M, N, k, L, logn, _lut_f32(nl, dev), 0, tb, k2)
    W = outT.t().float().contiguous()  # [M,N] contiguous float32
    dl = mat['Delta']
    delta = float((dl.float().reshape(-1)[0] if torch.is_tensor(dl) else dl))
    su = mat['su'].float().reshape(-1).to(dev) * delta
    sv = mat['sv'].float().reshape(-1).to(dev)
    din = deterministic_signs(N, 42, dev).float()
    dout = deterministic_signs(M, 42, dev).float()
    blk = choose_blk(N)
    W.mul_(su[:, None])
    W = had_rows_block(W.unsqueeze(0), 128)[0]
    W.mul_(sv[None, :]).mul_(dout[:, None])
    W = had_cols_block(W.unsqueeze(0), blk)[0]
    W.mul_(din[None, :])
    return W.to(torch.bfloat16).contiguous()


@torch.no_grad()
def _prefill_layer(x, w, cfg, L, positions):
    layer_type = cfg.layer_types[L]
    residual = x
    h = centered_rms_norm(x, w['input_ln'], cfg.rms_norm_eps)
    q = F.linear(h, w['q']).reshape(-1, cfg.n_heads, cfg.head_dim)
    k = F.linear(h, w['k']).reshape(-1, cfg.n_kv, cfg.head_dim)
    v = F.linear(h, w['v']).reshape(-1, cfg.n_kv, cfg.head_dim)
    gate = F.linear(h, w['agate'])
    qn = rms_norm_weightless(q.transpose(0, 1), cfg.rms_norm_eps).transpose(0, 1) * cfg.qk_scale_factor
    kn = rms_norm_weightless(k.transpose(0, 1), cfg.rms_norm_eps).transpose(0, 1)
    if layer_type == 'sliding_attention':
        cos, sin = build_rope_tables(positions, cfg.head_dim, 500000.0, q.device, q.dtype)
        qn, kn = apply_rope(qn, kn, cos, sin)
    T = qn.shape[0]
    rep = cfg.n_heads // cfg.n_kv
    kk = kn.transpose(0, 1)[:, None, :, :].expand(cfg.n_kv, rep, T, cfg.head_dim).reshape(
        cfg.n_heads, T, cfg.head_dim)
    vv = v.transpose(0, 1)[:, None, :, :].expand(cfg.n_kv, rep, T, cfg.head_dim).reshape(
        cfg.n_heads, T, cfg.head_dim)
    qh = qn.transpose(0, 1)
    scores = torch.matmul(qh, kk.transpose(-1, -2)) * (cfg.head_dim ** -0.5)
    mask = make_attention_mask(T, layer_type, cfg.sliding_window, q.device, scores.dtype)
    scores = scores.masked_fill(~mask, float('-inf'))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    attn = torch.matmul(probs, vv).transpose(0, 1).reshape(T, cfg.n_heads * cfg.head_dim)
    attn = attn * torch.sigmoid(gate)
    attn = F.linear(attn, w['o'])
    attn = centered_rms_norm(attn, w['post_attn_ln'], cfg.post_norm_eps)
    x = residual + attn
    residual = x
    h2 = centered_rms_norm(x, w['pre_ffn_ln'], cfg.rms_norm_eps)
    mg = F.linear(h2, w['mgate'])
    mu = F.linear(h2, w['mup'])
    act = F.silu(mg) * mu
    out2 = F.linear(act, w['mdown'])
    out2 = centered_rms_norm(out2, w['post_ffn_ln'], cfg.post_norm_eps)
    y = residual + out2
    return y, kn, v


@torch.no_grad()
def layer_major_prefill(engine, ids, capture_taps=False, max_tokens=None):
    """Populate engine BF16 KV caches for ids[0..T-1] and return (last logits, taps or None).

    exp138b: fast FP16 dequant+matmul layer-major path with chunked attention.
    """
    return fast_layer_major_prefill(engine, ids, capture_taps=capture_taps, max_tokens=max_tokens)


@torch.no_grad()
def layer_major_prefill_old(engine, ids, capture_taps=False, max_tokens=1024):
    T = len(ids)
    assert 1 <= T <= max_tokens, f'layer_major_prefill T={T} outside [1,{max_tokens}]'
    assert engine.kv_mode == 0, 'layer_major_prefill supports bf16 KV only'
    assert T <= engine.max_ctx, (T, engine.max_ctx)
    dev = engine.dev; cfg = engine.cfg; H = cfg.hidden; bf = torch.bfloat16
    if engine.embed_cpu is not None:
        idx = torch.tensor([int(x) for x in ids], dtype=torch.long)
        x = engine.embed_cpu[idx].to(dev, dtype=bf)
    else:
        idx = torch.tensor([int(x) for x in ids], dtype=torch.long, device=dev)
        x = engine.embed.view(torch.bfloat16)[idx].to(bf)
    x = rms_norm_weightless(x, cfg.rms_norm_eps).contiguous()
    positions = torch.arange(T, dtype=torch.long, device=dev)
    taps = torch.empty((T, 5, H), dtype=bf, device=dev) if capture_taps else None
    extg = engine.gemv[10]
    scratch = torch.empty(19968 * 6656, dtype=torch.float16, device=dev)
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(engine.ckpt / f'layer_{L:02d}.safetensors')
        w = {k: ld['norms'][k].to(dev, dtype=bf).contiguous() for k in NORM_KEYS}
        for name in PROJ_KEYS:
            w[name] = _fast_dequant_matrix(ld['matrices'][name], dev, extg, scratch)
            del ld['matrices'][name]
        del ld
        y, kn, v = _prefill_layer(x, w, cfg, L, positions)
        lay = engine.layers[L]
        if lay['local']:
            take = min(T, 2048)
            slots = positions[-take:] % 2048
            lay['kc'].view(torch.bfloat16)[slots] = kn[-take:].to(bf)
            lay['vc'].view(torch.bfloat16)[slots] = v[-take:].to(bf)
        else:
            slots = positions
            lay['kc'].view(torch.bfloat16)[slots] = kn.to(bf)
            lay['vc'].view(torch.bfloat16)[slots] = v.to(bf)
        x = y.contiguous()
        if taps is not None and L in engine._tap_index:
            taps[:, engine._tap_index[L], :] = x
        del w, y, kn, v
        if (L + 1) % 4 == 0:
            gc.collect(); torch.cuda.empty_cache()
    del scratch
    fw = engine.final_norm
    xf = x[-1:].float()
    h = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * fw).contiguous()
    logits = torch.empty((engine.V,), dtype=torch.float32, device=dev)
    engine.ext.muse_lmhead_int6(engine.lm_payload, engine.lm_scales, h, logits, engine.V, 1)
    logits.mul_(cfg.output_multiplier).div_(cfg.final_logit_softcapping).tanh_().mul_(
        cfg.final_logit_softcapping)
    engine.pos.fill_(T)
    return logits.clone(), taps


__all__ = ['layer_major_prefill', 'fast_layer_major_prefill', 'layer_major_prefill_old']


# ======================= exp138b: fast FP16 layer-major prefill =======================
@torch.no_grad()
def _crms_f16(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))
    return (y * (1.0 + w.float())).to(x.dtype)


@torch.no_grad()
def _rms_f16(x, w, eps, centered=False):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))
    if centered:
        return (y * (1.0 + w.float())).to(x.dtype)
    return (y * w.float()).to(x.dtype)


@torch.no_grad()
def fast_layer_major_prefill(engine, ids, capture_taps=False, max_tokens=None):
    T = len(ids)
    assert T >= 1 and T <= engine.max_ctx, f'T={T} > max_ctx={engine.max_ctx}'
    assert engine.kv_mode == 0, 'fast prefill supports bf16 KV only'
    dev = engine.dev; cfg = engine.cfg; H = cfg.hidden; bf = torch.bfloat16
    f16 = torch.float16
    if engine.embed_cpu is not None:
        idx = torch.tensor([int(x) for x in ids], dtype=torch.long)
        x = engine.embed_cpu[idx].to(dev, dtype=f16)
    else:
        idx = torch.tensor([int(x) for x in ids], dtype=torch.long, device=dev)
        x = engine.embed.view(torch.bfloat16)[idx].to(f16)
    xf0 = x.float()
    x = (xf0 * torch.rsqrt(xf0.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)).to(f16).contiguous()
    positions = torch.arange(T, dtype=torch.long, device=dev)
    cos_all, sin_all = build_rope_tables(positions, cfg.head_dim, 500000.0, dev, f16)
    taps = torch.empty((T, 5, H), dtype=bf, device=dev) if capture_taps else None
    Wsc = torch.empty(19968 * 6656, dtype=f16, device=dev)
    xrot_cache = {}
    def get_xrot(n):
        t = xrot_cache.get(n)
        if t is None:
            t = torch.empty((T, n), dtype=f16, device=dev)
            xrot_cache[n] = t
        return t
    ext = engine.ext
    def prewht(xh, N):
        out = get_xrot(N)
        B = 2048 if (N % 2048 == 0) else 512
        ext.muse_prewht_f16(xh.contiguous(), engine.signs[N], out, T, N, B)
        return out
    def deq_lin(dm, xrot):
        M, N = dm['M'], dm['N']
        W = Wsc[:N * M].view(N, M)
        engine.gemv[dm['logn']].launch_dequant_prefill(
            dm['packed'], dm['su'], dm['dout'], dm['sv'], W,
            dm['k'], dm['k_alt'], dm['L'], dm['logn'], M, N, dm['lut'], dm['tab'])
        return torch.matmul(xrot, W)
    def attn_chunk(qn, kn, vraw, L, layer_type):
        out = torch.empty((T, cfg.n_heads * cfg.head_dim), dtype=f16, device=dev)
        qg = qn.transpose(0, 1).contiguous().view(cfg.n_kv, cfg.n_heads // cfg.n_kv, T, cfg.head_dim)
        kg = kn.transpose(0, 1).contiguous().view(cfg.n_kv, T, cfg.head_dim)
        vg = vraw.transpose(0, 1).contiguous().view(cfg.n_kv, T, cfg.head_dim)
        sliding = (layer_type == 'sliding_attention')
        scale = cfg.head_dim ** -0.5
        chunk = 256
        for q0 in range(0, T, chunk):
            q1 = min(T, q0 + chunk)
            k0 = max(0, q0 - cfg.sliding_window + 1) if sliding else 0
            k1 = q1
            kk = kg[:, k0:k1, :]
            vv = vg[:, k0:k1, :]
            scores = torch.matmul(qg[:, :, q0:q1, :], kk.transpose(-1, -2).unsqueeze(1))
            scores = scores * scale
            qpos = torch.arange(q0, q1, device=dev, dtype=torch.long)[:, None]
            kpos = torch.arange(k0, k1, device=dev, dtype=torch.long)[None, :]
            mask = kpos <= qpos
            if sliding:
                mask = mask & (kpos > (qpos - cfg.sliding_window))
            scores = scores.masked_fill(~mask[None, None, :, :], float('-inf'))
            probs = torch.softmax(scores.float(), dim=-1).to(f16)
            att = torch.matmul(probs, vv.unsqueeze(1))
            out[q0:q1] = att.reshape(cfg.n_heads, q1 - q0, cfg.head_dim).transpose(0, 1).reshape(q1 - q0, cfg.n_heads * cfg.head_dim)
        return out
    for L in range(cfg.n_layers):
        lay = engine.layers[L]
        m = lay['mat']; nrm = lay['norms']
        layer_type = cfg.layer_types[L]
        residual = x
        h = _crms_f16(x, nrm['input_ln'], cfg.rms_norm_eps)
        xr = prewht(h, H)
        q = deq_lin(m['q'], xr).view(T, cfg.n_heads, cfg.head_dim)
        k = deq_lin(m['k'], xr).view(T, cfg.n_kv, cfg.head_dim)
        vraw = deq_lin(m['v'], xr).view(T, cfg.n_kv, cfg.head_dim)
        gate = deq_lin(m['agate'], xr)
        del xr, h
        qn = _rms_f16(q.transpose(0, 1), None, cfg.rms_norm_eps).transpose(0, 1) if False else None
        # weightless rms norm
        def _wl_rms(t):
            tf = t.float()
            return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)).to(f16)
        qn = _wl_rms(q.transpose(0, 1)).transpose(0, 1) * cfg.qk_scale_factor
        kn = _wl_rms(k.transpose(0, 1)).transpose(0, 1)
        if layer_type == 'sliding_attention':
            qn, kn = apply_rope(qn, kn, cos_all, sin_all)
        attn = attn_chunk(qn, kn, vraw, L, layer_type)
        attn = attn * torch.sigmoid(gate)
        # write KV caches
        if lay['local']:
            take = min(T, 2048)
            slots = positions[-take:] % 2048
            lay['kc'].view(torch.bfloat16)[slots] = kn[-take:].to(bf).contiguous()
            lay['vc'].view(torch.bfloat16)[slots] = vraw[-take:].to(bf).contiguous()
        else:
            lay['kc'].view(torch.bfloat16)[positions] = kn.to(bf).contiguous()
            lay['vc'].view(torch.bfloat16)[positions] = vraw.to(bf).contiguous()
        del q, k, vraw, qn, kn, gate
        xo = prewht(attn.contiguous(), 4096)
        del attn
        o = deq_lin(m['o'], xo)
        del xo
        o = _crms_f16(o, nrm['post_attn_ln'], cfg.post_norm_eps)
        x = residual + o
        del o, residual
        residual = x
        h2 = _crms_f16(x, nrm['pre_ffn_ln'], cfg.rms_norm_eps)
        xh2 = prewht(h2, H)
        del h2
        mg = deq_lin(m['mgate'], xh2)
        mu = deq_lin(m['mup'], xh2)
        del xh2
        act = torch.nn.functional.silu(mg) * mu
        del mg, mu
        xm = prewht(act.contiguous(), cfg.inter)
        del act
        md = deq_lin(m['mdown'], xm)
        del xm
        md = _crms_f16(md, nrm['post_ffn_ln'], cfg.post_norm_eps)
        y = residual + md
        x = y.contiguous()
        del y, md, residual
        if taps is not None and L in engine._tap_index:
            taps[:, engine._tap_index[L], :] = x.to(bf)
        if (L + 1) % 8 == 0:
            xrot_cache.clear()
            gc.collect(); torch.cuda.empty_cache()
    del Wsc, xrot_cache
    xf = x[-1:].float()
    hlast = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * engine.final_norm.float()).contiguous()
    logits = torch.empty((engine.V,), dtype=torch.float32, device=dev)
    ext.muse_lmhead_int6_v2(engine.lm_payload, engine.lm_scales, hlast, logits, engine.V, 1)
    logits.mul_(cfg.output_multiplier).div_(cfg.final_logit_softcapping).tanh_().mul_(cfg.final_logit_softcapping)
    engine.pos.fill_(T)
    return logits.clone(), taps
