"""Pure-BF16 layer-major prefill for the Nemotron-Cascade-3 native engine.

Dequantizes INT8 spine/shared weights to BF16 and WELQ Col128 experts on the fly per
expert via HIP dequant_col128_wprime; runs BF16 matmuls/SDPA/MoE with token-wise
grouping, and optionally writes final Mamba conv/SSM states + attention KV cache so the
single-graph decode engine can continue generation.
"""
from __future__ import annotations
import math, time, gc
import torch
import torch.nn.functional as F
from welq.models.nemotron_h import (HIDDEN, MAMBA_DIM, SHARED_INTER, MOE_INTER, VOCAB, N_EXPERTS,
                                    N_GROUPS, MAMBA_HEADS, MAMBA_HEAD_DIM, CONV_DIM, router_topk,
                                    rms_norm)
from welq.engine.nemotron_engine import NemotronEngine


def had_lastdim(x: torch.Tensor, blk: int = 128):
    """Normalized Sylvester Hadamard on last dim in blocks of blk (float32)."""
    orig = x.shape
    y = x.reshape(-1, orig[-1] // blk, blk)
    h = 1
    while h < blk:
        y = y.reshape(y.shape[0], y.shape[1], blk // (2 * h), 2, h)
        a = y[:, :, :, 0]
        b = y[:, :, :, 1]
        y = torch.stack((a + b, a - b), dim=3).reshape(y.shape[0], y.shape[1], blk)
        h *= 2
    return (y * (blk ** -0.5)).reshape(orig)


def dequant_int8_bf16(q, scale_u16, dev):
    sc = scale_u16.view(torch.float16).float()
    return (q.to(dev).float() * sc[:, None]).to(torch.bfloat16).contiguous()


def dequant_int6_bf16(ext, payload, scale_u16, dev, M, N):
    p = payload.to(dev, dtype=torch.uint8).contiguous()
    s = scale_u16.to(dev, dtype=torch.uint16).contiguous()
    out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    ext.dequant_int6_rows(p, s, out.view(torch.uint16), M, N)
    return out


def linear_spine_bf16(ext, d, name, x, eng, T, W=None):
    """Linear for one spine/shared matrix; Col128 W' needs block-128 input Hadamard * din."""
    owned = W is None
    if owned:
        W = dequant_spine_w(ext, d, name, x.device, eng)
    fmt = d['spine_fmt'][name]
    if fmt == 'col128':
        N = int(d[name + '_N'])
        xr = torch.empty((T, N), dtype=torch.bfloat16, device=x.device)
        if int(d.get(name + '_blk', 128)) == 64:
            ext.prefill_had_in_b64(x.contiguous(), d[name + '_din'], xr, T, N)
        else:
            ext.prefill_had_in(x.contiguous(), d[name + '_din'], xr, T, N)
        y = F.linear(xr, W)
        del xr
    else:
        y = F.linear(x, W)
    if owned:
        del W
    return y


def dequant_spine_w(ext, d, name, dev, eng=None):
    """Dequantize any supported spine/shared matrix format to BF16 [M,N] weight."""
    fmt = d['spine_fmt'][name]
    if fmt == 'int8':
        return dequant_int8_bf16(d[name + '_q'], d[name + '_s'], dev)
    if fmt == 'int6':
        return dequant_int6_bf16(ext, d[name + '_q'], d[name + '_s'], dev, d[name + '_M'], d[name + '_N'])
    # Col128 spine/shared (N divisible by 128, block128 input rotation)
    M, N = d[name + '_M'], d[name + '_N']
    outT = torch.empty((N, M), dtype=torch.bfloat16, device=dev)
    if int(d.get(name + '_blk_out', 128)) == 64:
        ext.dequant_col128_wprime_b64(d[name + '_pk'], d[name + '_su'], d[name + '_dout'],
                                      d[name + '_sv'], outT, M, N, d[name + '_k'], d[name + '_k2'],
                                      8, d[name + '_delta'], eng.tab)
    else:
        ext.dequant_col128_wprime(d[name + '_pk'], d[name + '_su'], d[name + '_dout'],
                                  d[name + '_sv'], outT, M, N, d[name + '_k'], d[name + '_k2'],
                                  8, d[name + '_delta'], eng.tab)
    return outT.t().contiguous()


@torch.no_grad()
def prefill_forward(eng: NemotronEngine, ids, write_state=True, return_logits=False,
                    chunk_attn=True, verbose=False):
    dev = eng.dev
    ext = eng.ext
    cfg = eng.cfg
    t0 = time.time()
    T = len(ids)
    if getattr(eng, 'offload', None) is not None:
        # offload engines run sequential decode steps (staged experts, no GPU-resident flat buffers)
        if hasattr(eng, 'reset_state'):
            eng.reset_state()
        eng._in_prefill = True
        eng.offload.cache.set_decode(False)
        try:
            for tid in ids:
                eng.step(int(tid), use_graph=True)
        finally:
            eng._in_prefill = False
            eng.offload.cache.set_decode(True)
        logits = eng.logits.clone() if return_logits else None
        return logits, eng.hidden.unsqueeze(0), time.time() - t0
    ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
    hidden = F.embedding(ids_t, eng.embed_u16.view(torch.bfloat16)).to(torch.bfloat16)
    # reusable expert dequant buffers
    tmp_up = torch.empty(HIDDEN, 1920, dtype=torch.bfloat16, device=dev)
    tmp_dn = torch.empty(1920, HIDDEN, dtype=torch.bfloat16, device=dev)
    for L, d in enumerate(eng.layers):
        tl = time.time()
        typ = d['type']
        x = hidden
        if typ == 'mamba':
            W_in_q = dequant_spine_w(ext, d, 'in_proj_q', dev, eng)
            W_out = dequant_spine_w(ext, d, 'out_proj', dev, eng)
            W_in = torch.cat([W_in_q, d['in_proj_dt'].view(torch.bfloat16)], dim=0)
            w = dict(block_norm=d['norm'].to(torch.bfloat16),
                     in_proj=W_in,
                     conv1d_w=d['conv_w'].reshape(6144,1,4).to(torch.bfloat16),
                     conv1d_b=d['conv_b'].to(torch.bfloat16),
                     dt_bias=d['dt_bias'].to(torch.bfloat16),
                     A_log=d['A_log'].to(torch.bfloat16),
                     D=d['D'].to(torch.bfloat16),
                     mixer_norm=d['mixer_norm'].to(torch.bfloat16),
                     out_proj=W_out)
            h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
            from welq.models.nemotron_h import mamba_ssd_scan
            if write_state:
                scan, ssm_state, conv_tail = mamba_ssd_scan(h, w, cfg, chunk=64, return_state=True)
                d['ssm_state'].copy_(ssm_state)
                d['conv_state'].copy_(conv_tail)
            else:
                scan = mamba_ssd_scan(h, w, cfg, chunk=64)
            y = F.linear(scan, w['out_proj'])
            hidden = x + y
            del W_in_q, W_in, w, h, scan, y
        elif typ == 'attention':
            Wq = dequant_spine_w(ext, d, 'q_proj', dev, eng)
            Wk = dequant_spine_w(ext, d, 'k_proj', dev, eng)
            Wv = dequant_spine_w(ext, d, 'v_proj', dev, eng)
            Wo = dequant_spine_w(ext, d, 'o_proj', dev, eng)
            h = rms_norm(x, d['norm'].to(torch.bfloat16), cfg.rms_norm_eps)
            q = F.linear(h, Wq).reshape(T, 32, 128).transpose(0, 1).unsqueeze(0).contiguous()
            k = F.linear(h, Wk).reshape(T, 2, 128).transpose(0, 1).unsqueeze(0).contiguous()
            v = F.linear(h, Wv).reshape(T, 2, 128).transpose(0, 1).unsqueeze(0).contiguous()
            if write_state:
                assert T <= eng.max_ctx, (T, eng.max_ctx)
                d['kc'][:, :T].copy_(k[0].float())
                d['vc'][:, :T].copy_(v[0].float())
            if T <= 16384:
                # repeat KV for SDPA compatibility
                kk = k[:, :, None].expand(1, 2, 16, T, 128).reshape(1, 32, T, 128).contiguous()
                vv = v[:, :, None].expand(1, 2, 16, T, 128).reshape(1, 32, T, 128).contiguous()
                o = F.scaled_dot_product_attention(q, kk, vv, is_causal=T > 1, dropout_p=0.0)
                del kk, vv
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, dropout_p=0.0, enable_gqa=True)
            o = o[0].transpose(0, 1).contiguous().reshape(T, 4096)
            y = F.linear(o, Wo)
            hidden = x + y
            del Wq, Wk, Wv, Wo, h, q, k, v, o, y
        else:
            norm_bf = d['norm'].to(torch.bfloat16)
            hnorm = rms_norm(x, norm_bf, cfg.rms_norm_eps)
            ti, tw = router_topk(hnorm, d['gate_w'].to(torch.bfloat16), d['gate_b'], cfg)
            a_s = F.relu(linear_spine_bf16(ext, d, 'shared_up', hnorm, eng, T)).square()
            ys = linear_spine_bf16(ext, d, 'shared_down', a_s, eng, T)
            del a_s
            xrot_up = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
            ext.prefill_had_in(hnorm, eng.din_up, xrot_up, T, HIDDEN)
            # expert grouping without per-expert GPU sync
            flat_ti = ti.reshape(-1)
            order = torch.argsort(flat_ti, stable=True)
            counts = torch.bincount(flat_ti, minlength=N_EXPERTS).cpu().tolist()
            sorted_tok = torch.div(order, 6, rounding_mode='floor')
            slot_out = torch.empty((T * 6, HIDDEN), dtype=torch.bfloat16, device=dev)
            din_down = eng.din_down
            off_u = 0; off_d = 0; start = 0
            for e in range(N_EXPERTS):
                ku = d['up_k_list'][e]; k2u = d['up_k2_list'][e]; kd = d['down_k_list'][e]; k2d = d['down_k2_list'][e]
                n_el_u = (1920 * HIDDEN * (ku + k2u)) // 64 if k2u else (1920 * HIDDEN * ku) // 32
                n_el_d = (1920 * HIDDEN * (kd + k2d)) // 64 if k2d else (1920 * HIDDEN * kd) // 32
                pk_u = d['up_packed'][off_u:off_u + n_el_u]; off_u += n_el_u
                pk_d = d['down_packed'][off_d:off_d + n_el_d]; off_d += n_el_d
                n = counts[e]
                if n == 0:
                    continue
                end = start + n
                rows = sorted_tok[start:end]
                slot_idx = order[start:end]
                start = end
                if int(d.get('up_blk_out', 128)) == 64:
                    ext.dequant_col128_wprime_b64(pk_u, d['up_su'][e], eng.dout_up, d['up_sv'][e], tmp_up,
                                                  1920, HIDDEN, ku, k2u, d['up_l_list'][e],
                                                  d['up_delta_list'][e], eng.tab)
                else:
                    ext.dequant_col128_wprime(pk_u, d['up_su'][e], eng.dout_up, d['up_sv'][e], tmp_up,
                                              1920, HIDDEN, ku, k2u, d['up_l_list'][e],
                                              d['up_delta_list'][e], eng.tab)
                y = torch.matmul(xrot_up.index_select(0, rows), tmp_up)  # [n,1920] bf16
                xrot_dn = torch.empty((n, 1920), dtype=torch.bfloat16, device=dev)
                if int(d.get('down_blk', 128)) == 64:
                    ext.prefill_moe_down_had_b64(y, din_down, xrot_dn, n, 1920, MOE_INTER)
                else:
                    ext.prefill_moe_down_had(y, din_down, xrot_dn, n, 1920, MOE_INTER)
                if int(d.get('down_blk_out', 128)) == 64:
                    ext.dequant_col128_wprime_b64(pk_d, d['down_su'][e], eng.dout_down, d['down_sv'][e], tmp_dn,
                                                  HIDDEN, 1920, kd, k2d, d['down_l_list'][e],
                                                  d['down_delta_list'][e], eng.tab)
                else:
                    ext.dequant_col128_wprime(pk_d, d['down_su'][e], eng.dout_down, d['down_sv'][e], tmp_dn,
                                              HIDDEN, 1920, kd, k2d, d['down_l_list'][e],
                                              d['down_delta_list'][e], eng.tab)
                yd = torch.matmul(xrot_dn, tmp_dn)  # [n,2688] bf16
                slot_out.index_copy_(0, slot_idx, yd)
                del pk_u, pk_d, y, xrot_dn, yd
            out_flat = torch.zeros((T, HIDDEN), dtype=torch.float32, device=dev)
            sv = slot_out.view(T, 6, HIDDEN)
            for k in range(6):
                out_flat.addcmul_(sv[:, k, :].float(), tw[:, k:k + 1])
            out = out_flat.to(torch.bfloat16) + ys
            hidden = x + out
            del norm_bf, hnorm, ti, tw, ys, xrot_up, out_flat, out, slot_out, sv, order, sorted_tok, flat_ti, counts
        if verbose:
            print(f'[prefill] L{L:02d} {typ:9s} wall {time.time()-tl:.2f}s total {time.time()-t0:.1f}s', flush=True)
    del tmp_up, tmp_dn
    if write_state:
        eng.pos = T
        eng.pos_buf[0] = T
    logits = None
    if return_logits:
        last = hidden[-1].float()
        eng.ext.rmsnorm(last, eng.final_norm, eng.hnorm, HIDDEN, cfg.rms_norm_eps)
        fmt = getattr(eng, 'lm_format', 'int5_row_symmetric')
        if fmt == 'col128_trellis':
            eng.ext.col128_prep_x(eng.hnorm, eng.din_lm, eng.lm_sv_u16, eng.lm_idx, eng.xrot_up, HIDDEN, 0)
            eng.ext.col128_dense_dot_k(eng.lm_packed, eng.xrot_up, eng.lm_part, eng.lm_ntr, eng.lm_ncg, HIDDEN, eng.lut, getattr(eng, 'lm_k', 8))
            eng.ext.col128_dense_row_transform(eng.lm_part, eng.lm_su_u16, eng.dout_lm, eng.logits, eng.lm_ntr, eng.lm_delta)
            if getattr(eng, 'lm_has_res', False):
                eng.ext.col128_residual_sign(eng.lm_signs, eng.lm_rscale, eng.hnorm, eng.logits, VOCAB, eng.lm_res_cols)
        elif fmt == 'int6_row_symmetric':
            eng.ext.int6_gemv(eng.lm_payload, eng.lm_scales_u16, eng.hnorm, eng.logits, VOCAB, HIDDEN)
        else:
            eng.ext.int5_gemv(eng.lm_payload, eng.lm_scales_u16, eng.hnorm, eng.logits, VOCAB, HIDDEN)
        torch.cuda.synchronize()
        logits = eng.logits.clone()
    return logits, hidden, time.time() - t0


def kv_int4_quant(k):
    kf = k.float()
    scale = (kf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-12)
    q = torch.round(kf / scale).clamp(-7, 7).to(torch.int16) & 0xF
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    return packed, scale.squeeze(-1)


def kv_int4_unpack(packed, scale):
    lo = (packed & 0xF).to(torch.int16)
    hi = ((packed >> 4) & 0xF).to(torch.int16)
    q = torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], packed.shape[1], 128)
    q = torch.where(q >= 8, q - 16, q).float()
    return q * scale.unsqueeze(-1)


@torch.no_grad()
def prefill_chunked_long(eng: NemotronEngine, ids, chunk=2048, write_state=True,
                         return_logits=True, verbose=False, offload_embed=False):
    """Memory-bounded chunked prefill for long contexts (up to 128K).

    Hidden states stay on CPU BF16; Mamba chunks carry conv/SSM state; attention chunks
    use blockwise online softmax over the engine KV cache; MoE dequantizes all experts to
    BF16 once per layer and processes token chunks.  Offloads embed/lm_head temporarily.
    """
    dev = eng.dev; ext = eng.ext; cfg = eng.cfg; T = len(ids)
    t0 = time.time()
    # build initial hidden on CPU
    ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
    hidden = F.embedding(ids_t, eng.embed_u16.view(torch.bfloat16)).to(torch.bfloat16).cpu()
    del ids_t
    if offload_embed:
        embed_cpu = eng.embed_u16.cpu()
        lm_pay_cpu = eng.lm_payload.cpu() if eng.lm_payload is not None else None
        lm_sc_cpu = eng.lm_scales_u16.cpu() if eng.lm_scales_u16 is not None else None
        del eng.embed_u16
        if lm_pay_cpu is not None:
            del eng.lm_payload, eng.lm_scales_u16
    gc.collect(); torch.cuda.empty_cache()
    for L, d in enumerate(eng.layers):
        tl = time.time(); typ = d['type']
        new_hidden = torch.empty_like(hidden)
        if typ == 'mamba':
            W_in_q = dequant_spine_w(ext, d, 'in_proj_q', dev, eng)
            W_out = dequant_spine_w(ext, d, 'out_proj', dev, eng)
            W_in = torch.cat([W_in_q, d['in_proj_dt'].view(torch.bfloat16)], dim=0)
            norm_bf = d['norm'].to(torch.bfloat16)
            w = dict(block_norm=norm_bf, in_proj=W_in,
                     conv1d_w=d['conv_w'].reshape(6144,1,4).to(torch.bfloat16), conv1d_b=d['conv_b'].to(torch.bfloat16),
                     dt_bias=d['dt_bias'].to(torch.bfloat16), A_log=d['A_log'].to(torch.bfloat16),
                     D=d['D'].to(torch.bfloat16), mixer_norm=d['mixer_norm'].to(torch.bfloat16),
                     out_proj=W_out)
            from welq.models.nemotron_h import mamba_ssd_scan
            ssm_state = d['ssm_state']; conv_state = d['conv_state']
            if not write_state:
                ssm_state.zero_(); conv_state.zero_()
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk)
                x = hidden[s0:s1].to(dev)
                h = rms_norm(x, norm_bf, cfg.rms_norm_eps)
                scan, ssm_state, tail = mamba_ssd_scan(h, w, cfg, chunk=64, return_state=True,
                                                       init_state=ssm_state,
                                                       init_conv_tail=conv_state[:, 1:].contiguous())
                conv_state.copy_(tail); d['ssm_state'].copy_(ssm_state)
                y = F.linear(scan, w['out_proj'])
                new_hidden[s0:s1] = (x + y).to(torch.bfloat16).cpu()
                del x, h, scan, y
            del W_in_q, W_in, w, norm_bf
        elif typ == 'attention':
            Wq = dequant_spine_w(ext, d, 'q_proj', dev, eng)
            Wk = dequant_spine_w(ext, d, 'k_proj', dev, eng)
            Wv = dequant_spine_w(ext, d, 'v_proj', dev, eng)
            Wo = dequant_spine_w(ext, d, 'o_proj', dev, eng)
            norm_bf = d['norm'].to(torch.bfloat16)
            kc, vc = d['kc'], d['vc']
            KB = 512
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk); C = s1 - s0
                x = hidden[s0:s1].to(dev)
                h = rms_norm(x, norm_bf, cfg.rms_norm_eps)
                q = F.linear(h, Wq).reshape(C, 32, 128).transpose(0, 1).contiguous()  # [32,C,128]
                k = F.linear(h, Wk).reshape(C, 2, 128).transpose(0, 1).contiguous()
                v = F.linear(h, Wv).reshape(C, 2, 128).transpose(0, 1).contiguous()
                if write_state:
                    if getattr(eng, 'kv_dtype', 'fp32') == 'int4':
                        kp, ksc = kv_int4_quant(k); vp, vsc = kv_int4_quant(v)
                        kc[:, s0:s1].copy_(kp); vc[:, s0:s1].copy_(vp)
                        d['ks'][:, s0:s1].copy_(ksc); d['vs'][:, s0:s1].copy_(vsc)
                    else:
                        kc[:, s0:s1].copy_(k.float()); vc[:, s0:s1].copy_(v.float())
                qf = q.float()
                m = torch.full((32, C), -1e30, dtype=torch.float32, device=dev)
                l = torch.zeros(32, C, dtype=torch.float32, device=dev)
                acc = torch.zeros(32, C, 128, dtype=torch.float32, device=dev)
                qpos = torch.arange(s0, s1, device=dev)
                for kb0 in range(0, s1, KB):
                    kb1 = min(s1, kb0 + KB); Lb = kb1 - kb0
                    if getattr(eng, 'kv_dtype', 'fp32') == 'int4':
                        kb = kv_int4_unpack(kc[:, kb0:kb1], d['ks'][:, kb0:kb1])
                        vb = kv_int4_unpack(vc[:, kb0:kb1], d['vs'][:, kb0:kb1])
                    else:
                        kb = kc[:, kb0:kb1].float(); vb = vc[:, kb0:kb1].float()
                    kblk = kb.repeat_interleave(16, dim=0)  # [32,Lb,128]
                    vblk = vb.repeat_interleave(16, dim=0)
                    scores = torch.matmul(qf, kblk.transpose(1, 2)) * 0.08838834764831845
                    if kb1 > s0:
                        kpos = torch.arange(kb0, kb1, device=dev)
                        allow = kpos[None, :] <= qpos[:, None]
                        scores.masked_fill_(~allow[None, :, :], -1e30)
                    mn = torch.maximum(m, scores.max(-1).values)
                    p = torch.exp(scores - mn[..., None])
                    alpha = torch.exp(m - mn)
                    l = l * alpha + p.sum(-1)
                    acc = acc * alpha[..., None] + torch.matmul(p, vblk)
                    m = mn
                    del kblk, vblk, scores, p, alpha
                o = (acc / l[..., None]).transpose(0, 1).reshape(C, 4096).to(torch.bfloat16)
                y = F.linear(o, Wo)
                new_hidden[s0:s1] = (x + y).to(torch.bfloat16).cpu()
                del x, h, q, k, v, qf, m, l, acc, o, y
            del Wq, Wk, Wv, Wo, norm_bf
        else:
            norm_bf = d['norm'].to(torch.bfloat16)
            Wsu = dequant_spine_w(ext, d, 'shared_up', dev, eng)
            Wsd = dequant_spine_w(ext, d, 'shared_down', dev, eng)
            Wup_buf = torch.empty(N_EXPERTS, HIDDEN, 1920, dtype=torch.bfloat16, device=dev)
            Wdn_buf = torch.empty(N_EXPERTS, 1920, HIDDEN, dtype=torch.bfloat16, device=dev)
            # dequantize all experts once for this layer
            off_u = 0; off_d = 0
            for e in range(N_EXPERTS):
                ku = d['up_k_list'][e]; k2u = d['up_k2_list'][e]; kd = d['down_k_list'][e]; k2d = d['down_k2_list'][e]
                n_el_u = (1920 * HIDDEN * (ku + k2u)) // 64 if k2u else (1920 * HIDDEN * ku) // 32
                n_el_d = (1920 * HIDDEN * (kd + k2d)) // 64 if k2d else (1920 * HIDDEN * kd) // 32
                pk_u = d['up_packed'][off_u:off_u + n_el_u]; off_u += n_el_u
                pk_d = d['down_packed'][off_d:off_d + n_el_d]; off_d += n_el_d
                if int(d.get('up_blk_out', 128)) == 64:
                    ext.dequant_col128_wprime_b64(pk_u, d['up_su'][e], eng.dout_up, d['up_sv'][e], Wup_buf[e],
                                                  1920, HIDDEN, ku, k2u, d['up_l_list'][e], d['up_delta_list'][e], eng.tab)
                else:
                    ext.dequant_col128_wprime(pk_u, d['up_su'][e], eng.dout_up, d['up_sv'][e], Wup_buf[e],
                                              1920, HIDDEN, ku, k2u, d['up_l_list'][e], d['up_delta_list'][e], eng.tab)
                if int(d.get('down_blk_out', 128)) == 64:
                    ext.dequant_col128_wprime_b64(pk_d, d['down_su'][e], eng.dout_down, d['down_sv'][e], Wdn_buf[e],
                                                  HIDDEN, 1920, kd, k2d, d['down_l_list'][e], d['down_delta_list'][e], eng.tab)
                else:
                    ext.dequant_col128_wprime(pk_d, d['down_su'][e], eng.dout_down, d['down_sv'][e], Wdn_buf[e],
                                              HIDDEN, 1920, kd, k2d, d['down_l_list'][e], d['down_delta_list'][e], eng.tab)
            din_down = eng.din_down
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk); C = s1 - s0
                x = hidden[s0:s1].to(dev)
                hnorm = rms_norm(x, norm_bf, cfg.rms_norm_eps)
                ti, tw = router_topk(hnorm, d['gate_w'].to(torch.bfloat16), d['gate_b'], cfg)
                a_s = F.relu(linear_spine_bf16(ext, d, 'shared_up', hnorm, eng, C, Wsu)).square()
                ys = linear_spine_bf16(ext, d, 'shared_down', a_s, eng, C, Wsd)
                del a_s
                xrot_up = had_lastdim(hnorm.float() * eng.din_up, 128).to(torch.bfloat16)
                out_flat = torch.zeros(C, HIDDEN, dtype=torch.float32, device=dev)
                for e in range(N_EXPERTS):
                    rows, ranks = torch.where(ti == e)
                    if rows.numel() == 0:
                        continue
                    y = torch.matmul(xrot_up.index_select(0, rows), Wup_buf[e])
                    a = F.relu(y[:, :MOE_INTER]).square()
                    apad = torch.zeros(y.shape[0], 1920, dtype=torch.bfloat16, device=dev)
                    apad[:, :MOE_INTER] = a
                    xrot_dn = had_lastdim(apad.float() * din_down, int(d.get('down_blk', 128))).to(torch.bfloat16)
                    yd = torch.matmul(xrot_dn, Wdn_buf[e])
                    ew = tw[rows, ranks].unsqueeze(1)
                    out_flat.index_add_(0, rows, yd.float() * ew)
                    del y, a, apad, xrot_dn, yd, ew
                out = out_flat.to(torch.bfloat16) + ys
                new_hidden[s0:s1] = (x + out).to(torch.bfloat16).cpu()
                del x, hnorm, ti, tw, ys, xrot_up, out_flat, out
            del norm_bf, Wsu, Wsd, Wup_buf, Wdn_buf
        hidden = new_hidden
        gc.collect(); torch.cuda.empty_cache()
        if verbose:
            print(f'[prefill_long] L{L:02d} {typ:9s} wall {time.time()-tl:.2f}s total {time.time()-t0:.1f}s', flush=True)
    if offload_embed:
        eng.embed_u16 = embed_cpu.to(dev).contiguous()
        if lm_pay_cpu is not None:
            eng.lm_payload = lm_pay_cpu.to(dev).contiguous()
            eng.lm_scales_u16 = lm_sc_cpu.to(dev).contiguous()
    gc.collect(); torch.cuda.empty_cache()
    if write_state:
        eng.pos = T; eng.pos_buf[0] = T
    logits = None
    if return_logits:
        last = hidden[-1].float().to(dev)
        eng.ext.rmsnorm(last, eng.final_norm, eng.hnorm, HIDDEN, cfg.rms_norm_eps)
        fmt = getattr(eng, 'lm_format', 'int5_row_symmetric')
        if fmt == 'col128_trellis':
            eng.ext.col128_prep_x(eng.hnorm, eng.din_lm, eng.lm_sv_u16, eng.lm_idx, eng.xrot_up, HIDDEN, 0)
            eng.ext.col128_dense_dot_k(eng.lm_packed, eng.xrot_up, eng.lm_part, eng.lm_ntr, eng.lm_ncg, HIDDEN, eng.lut, getattr(eng, 'lm_k', 8))
            eng.ext.col128_dense_row_transform(eng.lm_part, eng.lm_su_u16, eng.dout_lm, eng.logits, eng.lm_ntr, eng.lm_delta)
            if getattr(eng, 'lm_has_res', False):
                eng.ext.col128_residual_sign(eng.lm_signs, eng.lm_rscale, eng.hnorm, eng.logits, VOCAB, eng.lm_res_cols)
        elif fmt == 'int6_row_symmetric':
            eng.ext.int6_gemv(eng.lm_payload, eng.lm_scales_u16, eng.hnorm, eng.logits, VOCAB, HIDDEN)
        else:
            eng.ext.int5_gemv(eng.lm_payload, eng.lm_scales_u16, eng.hnorm, eng.logits, VOCAB, HIDDEN)
        torch.cuda.synchronize()
        logits = eng.logits.clone()
    return logits, hidden, time.time() - t0
