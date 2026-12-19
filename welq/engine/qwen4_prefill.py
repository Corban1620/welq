"""exp126 Step2: layer-major, chunked prefill for Qwen4-35B-A3B packed checkpoints.

prefill_chunked(token_ids, chunk_size=128/256) runs the packed WELQ model layer by layer
over sequence chunks:
  * per-layer attention WELQ matrices are dequantized once into a <=128 MB GPU scratchpad
    (gemv_col256.hip dequant_col256_fp16 / dequant_col256_bf16), then multiplied with
    F.linear (rocBLAS/WMMA) on token chunks;
  * GDN / QSA attention, HC residual updates and PLE run chunk-sequentially while carrying
    recurrent/indexer/KV state, and leave the engine caches in the exact decode-graph layout;
  * MoE is token-grouped per expert across the full sequence (each expert dequantized once);
  * Engram rows are gathered in one batched host gather and decoded in GPU token chunks.
All activation GEMMs use a per-row power-safe FP16 dynamic scale (row max -> FP16 tensor
core GEMM -> rescale in the H128 epilogue) so large late-layer activations cannot overflow.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

EOS = 248044
HIDDEN = 2048
HC = 4
HC_DIM = 8192
EPS = 1e-6
_USE_UNION_SPARSE = True
# rate_of index -> (k, k_alt, L, logn); index 3 is fractional 2.75 (alternating 5/6 bits)
EXP_CFG = [(4, 0, 10, 7), (5, 0, 9, 10), (6, 0, 8, 10), (5, 6, 10, 10)]


def _had_last(x: torch.Tensor, blk: int) -> torch.Tensor:
    shp = x.shape
    N = shp[-1]
    y = x.reshape(*shp[:-1], N // blk, blk)
    h = 1
    while h < blk:
        y = y.reshape(*shp[:-1], N // blk, blk // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*shp[:-1], N // blk, blk)
        h *= 2
    return (y * (blk ** -0.5)).reshape(shp)


def _rmsnorm_last(x, w_b, eps=EPS, one_plus=True):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if w_b is not None:
        w = w_b.float()
        if one_plus:
            w = 1.0 + w
        y = y * w
    return y


def _rmsnorm_grouped(x, w_b, eps=EPS, group_size=2048, one_plus=True):
    shp = x.shape
    H = shp[-1]
    g = H // group_size
    xf = x.float().reshape(*shp[:-1], g, group_size)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if w_b is not None:
        w = w_b.float().reshape(g, group_size)
        if one_plus:
            w = 1.0 + w
        y = y * w
    return y.reshape(shp)


def _rope_partial(x, cos32, sin32):
    """Partial RoPE on first 64 dims of x [..., D]; cos32/sin32 broadcast to x[..., :32]."""
    D = x.shape[-1]
    xf = x.float()
    x1 = xf[..., :32]
    x2 = xf[..., 32:64]
    c, s = cos32, sin32
    while c.ndim < xf.ndim:
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    if D == 64:
        return torch.cat((o1, o2), dim=-1)
    return torch.cat((o1, o2, xf[..., 64:]), dim=-1)


class _PrefillCtx:
    def __init__(self, eng, ids, chunk_size):
        self.eng = eng
        self.dev = eng.device
        self.ids = [int(t) for t in ids]
        self.L = len(self.ids)
        self.chunk = int(chunk_size)
        assert self.chunk > 0
        self.ext = eng.ext
        if not hasattr(eng, '_prefill_ext'):
            from welq.kernels.col256_gemv import get_gemv_ext
            eng._prefill_ext = get_gemv_ext(n_lut=1024)
        if not hasattr(eng, '_w_scratch'):
            # 33.6M fp16 elements = 67.2 MB scratchpad (<=128 MB); enough to hold all
            # attention WELQ matrices of one layer simultaneously (GDN 67.1 MB max).
            eng._w_scratch = torch.empty(33_600_000, dtype=torch.float16, device=self.dev)
        self.extg = eng._prefill_ext
        self.scratch = eng._w_scratch
        self.empty = eng.empty_f32
        self.tb = int(eng.tb_mode)
        self.eps = float(eng.eps)
        self._ws = {}

    def _lut(self, logn):
        return self.eng.lut7 if logn == 7 else self.eng.lut10

    # ---------- WELQ primitives (fp16 exact dequant + row-scaled FP16 GEMM) ----------
    def dequant_at(self, packed, M, N, k, L, logn, packed_off, elem_off, k_alt=0):
        out = self.scratch[elem_off:elem_off + N * M]
        self.extg.dequant_col256_fp16(packed, out, M, N, k, L, logn,
                                      self._lut(logn), int(packed_off), self.tb, int(k_alt))
        return out.view(N, M)

    def _ws_tensor(self, shape, dtype):
        key = (tuple(shape), dtype)
        t = self._ws.get(key)
        if t is None:
            t = torch.empty(shape, dtype=dtype, device=self.dev)
            self._ws[key] = t
        return t

    def lin_chunk(self, X, U_T, su, sv, dout, M):
        """X [t,N] fp32 -> Y [t,M] fp32: exact-fp16 split C into hi+lo rows, single stacked
        f16->f32 rocBLAS GEMM [2t,N] x U^T, epilogue sums row pairs + H128 + su/dout."""
        N = U_T.shape[0]
        t = X.shape[0]
        blk = 2048 if N >= 2048 else 512
        hi_lo = self._ws_tensor((2 * t, N), torch.float16)
        rsc = self._ws_tensor((t,), torch.float32)
        self.extg.prefill_prewht_fp16_scaled(X.contiguous(), self.eng.signs[N], sv.float(),
                                             hi_lo[:t], hi_lo[t:], rsc, blk)
        D2 = self._ws_tensor((2 * t, M), torch.float32)
        self.extg.prefill_gemm_f16_f32(U_T, hi_lo, D2, M, N, 2 * t, 0)
        Y = torch.empty((t, M), dtype=torch.float32, device=self.dev)
        self.extg.prefill_epi_h128(D2, su.float(), dout, self.empty, rsc, Y, M, t)
        return Y

    def lin_chunk_dm(self, X, dm, U_T):
        return self.lin_chunk(X, U_T, dm['su'], dm['sv'], self.eng.signs[dm['M']], dm['M'])

    # ---------- Hyper-connections (GatedResidual) ----------
    def hc_prepare(self, hc):
        return (hc['norm'].float(), hc['down'].float(), hc['up'].float())

    def gated_residual(self, h, hc_pre, use_combine=True, out_mixed=None, out_inj=None):
        """h [t,8192] fp32 -> mixed [t,2048], inj [t,4] (sticky f32)."""
        norm_w, down_w, up_w = hc_pre
        t = h.shape[0]
        normed = self._ws_tensor((t, HC_DIM), torch.float32)
        self.extg.prefill_hc_rmsnorm(h.contiguous(), norm_w, normed, t, self.eps)
        down = F.linear(normed, down_w)
        wm = self._ws_tensor((t, 256), torch.float32)
        self.extg.prefill_hc_wm(down, wm, t)
        up = F.linear(wm, up_w)
        mixed = out_mixed if out_mixed is not None else torch.empty((t, HIDDEN), dtype=torch.float32, device=self.dev)
        if use_combine:
            inj = out_inj if out_inj is not None else torch.empty((t, HC), dtype=torch.float32, device=self.dev)
        else:
            inj = self.empty
        self.extg.prefill_hc_mix(up, normed, down, mixed, inj, t)
        return mixed, (None if not use_combine else inj)

    def gated_residual_into(self, h, hc_pre, out_mixed, out_inj, use_combine=True, tile=512):
        L = h.shape[0]
        for s in range(0, L, tile):
            e = min(L, s + tile)
            self.gated_residual(h[s:e], hc_pre, use_combine,
                                out_mixed[s:e], out_inj[s:e] if out_inj is not None else None)

    # ---------- Batched Engram ----------
    def build_ngram_row_offsets(self):
        eng = self.eng; L = self.L
        h = eng.hist
        P = len(h) - 2
        seq = np.asarray(list(h) + self.ids, dtype=np.int64)
        p = np.arange(P, P + L, dtype=np.int64)
        h0 = seq[p]; h1 = seq[p + 1]; h2 = seq[p + 2]
        e0 = np.where(h0 == EOS, 0, -1).astype(np.int64)
        e1 = np.where(h1 == EOS, 1, -1).astype(np.int64)
        maxs = 1 - np.maximum(e0, e1)
        s0 = np.where(maxs >= 0, h2, EOS).astype(np.int64)
        s1 = np.where(maxs >= 1, h1, EOS).astype(np.int64)
        s2 = np.where(maxs >= 2, h0, EOS).astype(np.int64)
        m = eng._ple_mult; MASK = (1 << 64) - 1
        u64 = lambda x: x.astype(np.uint64)
        mix2 = (u64(s0) * np.uint64(m[0] & MASK)) ^ (u64(s1) * np.uint64(m[1] & MASK))
        mix3 = mix2 ^ (u64(s2) * np.uint64(m[2] & MASK))
        mix2s = mix2.view(np.int64); mix3s = mix3.view(np.int64)
        v = eng._ple_vocab; o = eng._ple_offs
        offs = np.empty((L, 16), dtype=np.int64)
        for i in range(8):
            offs[:, i] = np.remainder(mix2s, np.int64(v[i])) + o[i]
            offs[:, i + 8] = np.remainder(mix3s, np.int64(v[i + 8])) + o[i + 8]
        return offs

    def gather_engram_gpu(self, offs):
        eng = self.eng; L = self.L; R = L * 16
        offs_cpu = torch.from_numpy(np.ascontiguousarray(offs.reshape(-1), dtype=np.int64))
        dst = torch.empty(R * 66, dtype=torch.uint8, pin_memory=True)
        eng.ext.gather_rows_batch_host(eng._engram_table_ptr, int(dst.numpy().ctypes.data), offs_cpu)
        rows = torch.empty((R, 66), dtype=torch.uint8, device=self.dev)
        rows.copy_(dst.view(R, 66), non_blocking=True)
        torch.cuda.current_stream().synchronize()
        del dst
        return rows

    def decode_engram_chunk(self, rows_chunk):
        """rows_chunk [t*16,66] uint8 GPU -> [t,2048] fp32."""
        eng = self.eng; R = rows_chunk.shape[0]
        codes = rows_chunk[:, :64]
        sc = rows_chunk[:, 64:66].contiguous().view(torch.float16).float().reshape(R, 1)
        if eng.engram_v2:
            prev = torch.roll(codes, 1, dims=1)
            idx = prev.to(torch.int64) * 256 + codes.to(torch.int64)
            p0 = eng._v2_pair0_t.reshape(-1)[idx]
            p1 = eng._v2_pair1_t.reshape(-1)[idx]
            y = torch.stack((p0, p1), dim=-1).reshape(R, 128) * sc
            out = y @ eng._v2_H_t
        else:
            lev = eng.engram_levels.float()
            lo = (codes & 0x0F).to(torch.int64)
            hi = ((codes >> 4) & 0x0F).to(torch.int64)
            y = torch.empty((R, 128), dtype=torch.float32, device=self.dev)
            y[:, 0::2] = lev[lo]
            y[:, 1::2] = lev[hi]
            y *= sc
            out = y @ eng.engram_H.float()
        return out.reshape(R // 16, 2048)

    # ---------- PLE chunk ----------
    def ple_chunk(self, lay, h_slice, rows_chunk, wkey, wval, conv_w):
        t = h_slice.shape[0]; eps = self.eps
        emb = self.decode_engram_chunk(rows_chunk)
        key_raw = F.linear(emb.float(), wkey)  # [t,8192] fp32
        value = F.linear(emb.float(), wval)    # [t,2048] fp32
        kn = _rmsnorm_grouped(key_raw, lay['ple_norm_key'], eps, 2048, True).reshape(t, HC, HIDDEN)
        qn = _rmsnorm_grouped(h_slice, lay['ple_norm_query'], eps, 2048, True).reshape(t, HC, HIDDEN)
        gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(HIDDEN)
        mag = gate.abs().clamp_min(1e-6).sqrt()
        sg = torch.where(gate == 0, torch.zeros_like(gate), torch.sign(gate) * mag)
        gv = torch.sigmoid(sg) * value.unsqueeze(-2)
        gflat = gv.reshape(t, HC_DIM)
        normed = _rmsnorm_grouped(gflat, lay['ple_norm_conv'], eps, 2048, True)
        state = lay['ple_conv_state']
        X_ext = torch.cat((state, normed), dim=0)
        acc = (X_ext[0:t] * conv_w[:, 0]
               + X_ext[3:3 + t] * conv_w[:, 1]
               + X_ext[6:6 + t] * conv_w[:, 2]
               + X_ext[9:9 + t] * conv_w[:, 3])
        conv = F.silu(acc)
        lay['ple_conv_state'].copy_(X_ext[t:t + 9].contiguous())
        h_slice.add_(gflat).add_(conv)

    # ---------- GDN chunked delta rule ----------
    def _delta_rule_chunk(self, query, key, value, g, beta, initial_state, chunk_size=64):
        B, L, Hk, Kd = key.shape
        decay = g
        Hv, Vd = value.shape[-2], value.shape[-1]
        if Hk != Hv:
            rep = Hv // Hk
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)
        query, key, value, beta, decay = [
            x.transpose(1, 2).to(torch.float32).contiguous()
            for x in (query, key, value, beta, decay)
        ]
        query = query * torch.rsqrt((query * query).sum(-1, keepdim=True) + 1e-6) * (Kd ** -0.5)
        key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
        pad = (chunk_size - L % chunk_size) % chunk_size
        if pad:
            query = F.pad(query, (0, 0, 0, pad)); key = F.pad(key, (0, 0, 0, pad))
            value = F.pad(value, (0, 0, 0, pad)); beta = F.pad(beta, (0, pad))
            decay = F.pad(decay, (0, pad))
        TL = L + pad; nc = TL // chunk_size
        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        query, key, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
            for x in (query, key, k_beta, v_beta)
        ]
        decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
        if not hasattr(self, '_upper_masks'):
            self._upper_masks = {}
        strictly_upper = self._upper_masks.get(chunk_size)
        if strictly_upper is None:
            strictly_upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
            self._upper_masks[chunk_size] = strictly_upper
        cum_decay = decay.cumsum(dim=3)
        pairwise = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(strictly_upper, float('-inf')).exp()
        ut = (k_beta @ key.transpose(-1, -2)) * pairwise
        intra = (query @ key.transpose(-1, -2)) * pairwise
        decayed_k = k_beta * cum_decay.exp().unsqueeze(-1)
        new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
        k_cum = torch.linalg.solve_triangular(ut, decayed_k, upper=False, unitriangular=True)
        state = torch.zeros((B, Hv, Kd, Vd), dtype=new_values.dtype, device=new_values.device) if initial_state is None else initial_state.to(new_values)
        out = torch.zeros_like(new_values)
        query = query * cum_decay.exp().unsqueeze(-1)
        key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp()[..., None, None]
        for i in range(nc):
            v_new = new_values[:, :, i] - k_cum[:, :, i] @ state
            out[:, :, i] = query[:, :, i] @ state + intra[:, :, i] @ v_new
            state = state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
        out = out.reshape(B, Hv, TL, Vd)[:, :, :L].transpose(1, 2).contiguous()
        return out, state

    def gdn_chunk(self, lay, h_slice, c0, t, U_qkv, U_z, U_o, conv_w, mixed, inj):
        eps = self.eps; dev = self.dev; L = self.L
        qkv = self.lin_chunk_dm(mixed, lay['qkv'], U_qkv)  # [t,8192]
        z = self.lin_chunk_dm(mixed, lay['z'], U_z)        # [t,4096]
        ba = F.linear(mixed, lay['_ba_w_f'])               # [t,64]
        conv = torch.empty((t, 8192), dtype=torch.float32, device=dev)
        self.extg.prefill_gdn_conv(qkv, conv, conv_w, lay['conv_state'], t)
        if t >= 3:
            self.extg.prefill_gdn_conv_state(qkv, lay['conv_state'], t)
        else:
            ext = torch.cat((lay['conv_state'], qkv), dim=0)
            lay['conv_state'].copy_(ext[t:t + 3].contiguous())
        q = conv[:, :2048].reshape(1, t, 16, 128)
        k = conv[:, 2048:4096].reshape(1, t, 16, 128)
        v = conv[:, 4096:8192].reshape(1, t, 32, 128)
        b = torch.sigmoid(ba[:, :32]); a = ba[:, 32:]
        g = -torch.exp(lay['A_log'].float()) * F.softplus(a + lay['dt_bias'].float())
        init_state = lay['ssm_state'].unsqueeze(0).float()
        core, final_state = self._delta_rule_chunk(q, k, v, g.unsqueeze(0), b.unsqueeze(0),
                                                   init_state, chunk_size=64)
        lay['ssm_state'].copy_(final_state.squeeze(0))
        o = torch.empty((t, 4096), dtype=torch.float32, device=dev)
        self.extg.prefill_gdn_post(core, z, lay['norm_w'].float(), o, t, eps)
        aout = self.lin_chunk_dm(o, lay['oproj'], U_o)
        self.extg.prefill_inject_add(h_slice, aout, inj, t)

    # ---------- QSA chunk ----------
    def _kv_write(self, lay, kpos, vraw, c0, c1):
        """Write QSA K/V chunk directly into the target BF16/FP8 cache (no FP32 work buffers)."""
        mode = self.eng.kv_mode
        if mode == 0:
            lay['kcache'][c0:c1].copy_(kpos)
            lay['vcache'][c0:c1].copy_(vraw)
        elif mode == 1:
            lay['kcache'][c0:c1].view(torch.bfloat16).copy_(kpos.to(torch.bfloat16))
            lay['vcache'][c0:c1].view(torch.bfloat16).copy_(vraw.to(torch.bfloat16))
        elif mode == 2:
            ak = kpos.abs().amax(dim=-1)
            av = vraw.abs().amax(dim=-1)
            sk = torch.where(ak > 0, ak / 448.0, torch.ones_like(ak))
            sv = torch.where(av > 0, av / 448.0, torch.ones_like(av))
            qk = (kpos / sk.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
            qv = (vraw / sv.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
            lay['kcache'][c0:c1].copy_(qk)
            lay['vcache'][c0:c1].copy_(qv)
            # exp129 Step0: FP8 scales stored in fp16 (half the bytes of fp32)
            lay['kscale'][c0:c1].copy_(sk.to(torch.float16))
            lay['vscale'][c0:c1].copy_(sv.to(torch.float16))
        else:
            # exp131 INT4: symmetric per-group-32 packed nibbles + fp16 scales
            tt = c1 - c0
            def _pack4(x):
                g = x.reshape(tt, 2, 8, 32)
                am = g.abs().amax(dim=-1)
                sc = torch.where(am > 0, am / 7.0, torch.ones_like(am))
                q = torch.clamp(torch.round(g / sc.unsqueeze(-1)), -7, 7).to(torch.int8)
                lo = q[..., 0::2] & 0x0F
                hi = (q[..., 1::2] & 0x0F) << 4
                packed = (lo | hi).to(torch.uint8).reshape(tt, 2, 128)
                return packed, sc.to(torch.float16)
            pk, sk = _pack4(kpos)
            pv, sv = _pack4(vraw)
            lay['kcache'][c0:c1].copy_(pk)
            lay['vcache'][c0:c1].copy_(pv)
            lay['kscale'][c0:c1].copy_(sk)
            lay['vscale'][c0:c1].copy_(sv)

    def _kv_read_head(self, lay, key, kh, n):
        mode = self.eng.kv_mode
        cache = lay['kcache' if key == 'k' else 'vcache']
        if mode == 0:
            return cache[:n, kh].contiguous()
        if mode == 1:
            return cache[:n, kh].contiguous().view(torch.bfloat16).float()
        if mode == 3:
            packed = cache[:n, kh].contiguous()
            lo = (packed & 0x0F).to(torch.int8)
            lo = torch.where(lo >= 8, lo - 16, lo)
            hi = ((packed >> 4) & 0x0F).to(torch.int8)
            hi = torch.where(hi >= 8, hi - 16, hi)
            vals = torch.stack((lo, hi), dim=-1).reshape(n, 256).float()
            sc = lay['kscale' if key == 'k' else 'vscale'][:n, kh].float()
            return vals * sc.repeat_interleave(32, dim=-1)
        raw = cache[:n, kh].contiguous().view(torch.float8_e4m3fn).float()
        sc = lay['kscale' if key == 'k' else 'vscale'][:n, kh].float()
        return raw * sc.unsqueeze(-1)

    def qsa_chunk(self, lay, h_slice, c0, t, U_q, U_k, U_v, U_o, Widx, mixed, inj):
        dev = self.dev; eps = self.eps; L = self.L; c1 = c0 + t
        qproj = self.lin_chunk_dm(mixed, lay['q_proj'], U_q)
        kproj = self.lin_chunk_dm(mixed, lay['k_proj'], U_k)
        vproj = self.lin_chunk_dm(mixed, lay['v_proj'], U_v)
        qv = qproj.reshape(t, 16, 512)
        qraw = qv[:, :, :256]; gate = qv[:, :, 256:]
        kraw = kproj.reshape(t, 2, 256); vraw = vproj.reshape(t, 2, 256)
        cos32 = self.eng.cos_tab[c0:c1, :32].float()
        sin32 = self.eng.sin_tab[c0:c1, :32].float()
        qn = _rmsnorm_last(qraw, lay['q_norm_w'], eps, True)
        kn = _rmsnorm_last(kraw, lay['k_norm_w'], eps, True)
        qpos = _rope_partial(qn, cos32[:, None, :], sin32[:, None, :])
        kpos = _rope_partial(kn, cos32[:, None, :], sin32[:, None, :])
        self._kv_write(lay, kpos, vraw, c0, c1)
        # indexer q/k projections and 4-token group key state updates
        qk_out = F.linear(mixed, Widx)  # [t,640]
        qi_raw = qk_out[:, :512].reshape(t, 4, 128)
        ki_raw = qk_out[:, 512:].reshape(t, 128)
        ifn = _rmsnorm_last(qi_raw, lay['idx_qln'], eps, True)
        qidx_ = _rope_partial(ifn, cos32[:, None, :], sin32[:, None, :])
        rem = c0 & 3
        base = c0 - rem
        if rem > 0:
            src = torch.cat((lay['tail'][:rem], ki_raw), dim=0)
        else:
            src = ki_raw
        nrows = src.shape[0]
        num_comp = nrows // 4
        if num_comp > 0:
            kg = src[:num_comp * 4].reshape(num_comp, 4, 128)
            mean = (kg[:, 0] + kg[:, 1] + kg[:, 2] + kg[:, 3]) * 0.25
            mean_n = _rmsnorm_last(mean, lay['idx_kln'], eps, True)
            posg = base + 4 * torch.arange(num_comp, device=dev, dtype=torch.int64)
            gk = _rope_partial(mean_n, self.eng.cos_tab[posg, :32].float(),
                               self.eng.sin_tab[posg, :32].float())
            g0 = base // 4
            lay['group_keys'][g0:g0 + num_comp].copy_(gk)
        for p in range(max(c0, c1 - 4), c1):
            lay['tail'][p & 3].copy_(ki_raw[p - c0])
        qidx = qidx_
        # dense/sparse attention directly from the target KV cache, head-outer to keep
        # only one head's dequantized K/V resident at a time (no 134 MB FP32 kwork/vwork).
        kmax = c1
        achunk = max(1, min(128, 8_000_000 // max(1, 8 * kmax)))
        gk_all = lay['group_keys']
        masks = []
        opt_sparse = bool(_USE_UNION_SPARSE and c0 >= 2052 and (kmax // 4) > 4096)
        topg_all = None; pos_q = None; Gt_all = None
        if opt_sparse:
            # exp132: score the indexer once for all t queries in query blocks,
            # then attend each query only to its own 512 selected groups (2048
            # tokens) + tail via batched padded-support matmuls.  This removes
            # the union-support compute waste (O(na * union) -> O(na * 2051)).
            Gmax = kmax // 4
            pos_q = torch.arange(c0, c0 + t, device=dev, dtype=torch.int64)
            Gt_all = (pos_q + 1) // 4
            gkl = gk_all[:Gmax]
            gi = torch.arange(Gmax, device=dev, dtype=torch.int64)
            QB = 32
            topg_parts = []
            qidx_f = qidx.reshape(t * 4, 128).float()
            for qa in range(0, t, QB):
                qb = min(t, qa + QB); nq = qb - qa
                sc = torch.matmul(qidx_f[qa * 4:qb * 4], gkl.t()).reshape(nq, 4, Gmax)
                sc = torch.relu(sc).sum(dim=1) * (128.0 ** -0.5)
                sc = sc.masked_fill(gi[None, :] >= Gt_all[qa:qb, None], float('-inf'))
                topg_parts.append(torch.topk(sc, min(512, Gmax), dim=-1,
                                             largest=True, sorted=False).indices)
            topg_all = torch.cat(topg_parts, 0)
            del topg_parts, qidx_f, gkl
            masks = []
        else:
            masks = []
            for a0 in range(0, t, achunk):
                a1 = min(t, a0 + achunk); na = a1 - a0
                tQ = torch.arange(c0 + a0, c0 + a1, device=dev, dtype=torch.int64)
                kk = torch.arange(kmax, device=dev, dtype=torch.int64)
                causal = kk[None, :] <= tQ[:, None]
                Gmax = kmax // 4
                if _USE_UNION_SPARSE and int(tQ[0]) > 2050 and Gmax > 4096:
                    # exp131 long-context sparse attention: build the union of selected
                    # groups directly (no dense [na,kmax] mask/matmul); mathematically
                    # identical to dense masked softmax over the selected columns.
                    Gt = (tQ + 1) // 4
                    qh = qidx[a0:a1].reshape(na * 4, 128).float()
                    gkl = gk_all[:Gmax].float()
                    sc = torch.matmul(qh, gkl.t()).reshape(na, 4, Gmax)
                    sc = torch.relu(sc).sum(dim=1) * (128.0 ** -0.5)
                    gi = torch.arange(Gmax, device=dev, dtype=torch.int64)
                    sc = sc.masked_fill(gi[None, :] >= Gt[:, None], float('-inf'))
                    topg = torch.topk(sc, min(512, Gmax), dim=-1, largest=True, sorted=False).indices
                    ug = torch.unique(topg)
                    gmask = torch.zeros((na, Gmax), dtype=torch.bool, device=dev)
                    gmask.scatter_(1, topg, True)
                    msub = gmask.index_select(1, ug).repeat_interleave(4, dim=1)
                    cols = (ug[:, None] * 4 + torch.arange(4, device=dev, dtype=torch.int64)).reshape(-1)
                    vc = cols < kmax
                    if not bool(vc.all()):
                        cols = cols[vc]; msub = msub[:, vc]
                    extra_list = []; row_tail = []
                    for d in range(3):
                        tp = Gt * 4 + d
                        valid = (tp <= tQ) & (tp < kmax)
                        if bool(valid.any()):
                            rr = torch.nonzero(valid, as_tuple=False).squeeze(1)
                            extra_list.append(tp[valid]); row_tail.append((rr, tp[valid]))
                    if extra_list:
                        all_tail = torch.cat(extra_list)
                        in_g = torch.isin(all_tail, cols)
                        ex = all_tail[~in_g]
                        if ex.numel() > 0:
                            ex = torch.unique(ex)
                            cols = torch.cat([cols, ex])
                            msub = torch.cat([msub, torch.zeros((na, ex.numel()), dtype=torch.bool, device=dev)], dim=1)
                        order = torch.argsort(cols)
                        cols = cols[order]; msub = msub.index_select(1, order)
                        for rr, tp in row_tail:
                            pos_idx = torch.searchsorted(cols, tp)
                            msub[rr, pos_idx] = True
                    masks.append((a0, a1, None, msub, cols))
                    del gmask, topg
                    continue
                if int(tQ[-1]) <= 2050:
                    mask = causal
                else:
                    if Gmax > 0:
                        Gt = (tQ + 1) // 4
                        qh = qidx[a0:a1].reshape(na * 4, 128).float()
                        gkl = gk_all[:Gmax].float()
                        sc = torch.matmul(qh, gkl.t()).reshape(na, 4, Gmax)
                        sc = torch.relu(sc).sum(dim=1) * (128.0 ** -0.5)
                        gi = torch.arange(Gmax, device=dev, dtype=torch.int64)
                        sc = sc.masked_fill(gi[None, :] >= Gt[:, None], float('-inf'))
                        ktop = min(512, Gmax)
                        topg = torch.topk(sc, ktop, dim=-1, largest=True, sorted=False).indices
                        gmask = torch.zeros((na, Gmax), dtype=torch.bool, device=dev)
                        gmask.scatter_(1, topg, True)
                        tm = gmask.repeat_interleave(4, dim=1)
                        if tm.shape[1] < kmax:
                            tm = F.pad(tm, (0, kmax - tm.shape[1]))
                        else:
                            tm = tm[:, :kmax]
                        rows = torch.arange(na, device=dev)
                        for d in range(3):
                            tp = Gt * 4 + d
                            valid = (tp <= tQ) & (tp < kmax)
                            tm[rows[valid], tp[valid]] = True
                        mask = torch.where((tQ <= 2050)[:, None], causal, tm)
                    else:
                        mask = causal
                masks.append((a0, a1, mask, None, None))
        attn = torch.empty((t, 16, 256), dtype=torch.float32, device=dev)
        for kh in range(2):
            kk_h = self._kv_read_head(lay, 'k', kh, kmax)
            vv_h = self._kv_read_head(lay, 'v', kh, kmax)
            if opt_sparse:
                AB = 16
                tok4 = torch.arange(4, device=dev, dtype=torch.int64)
                tail3 = torch.arange(3, device=dev, dtype=torch.int64)
                for a0 in range(0, t, AB):
                    a1 = min(t, a0 + AB); na = a1 - a0
                    topg = topg_all[a0:a1]
                    tok_g = (topg[:, :, None] * 4 + tok4[None, None, :]).reshape(na, -1)
                    tQb = pos_q[a0:a1]
                    r = tQb & 3
                    gstart = tQb - r
                    tail_tok = gstart[:, None] + tail3[None, :]
                    tcnt = torch.where(r == 3, torch.zeros_like(r), r + 1)
                    tvalid = tail3[None, :] < tcnt[:, None]
                    cols = torch.cat((tok_g, tail_tok), dim=1)
                    vmask = torch.cat((torch.ones((na, tok_g.shape[1]), dtype=torch.bool, device=dev), tvalid), dim=1)
                    flat = cols.reshape(-1)
                    kk_g = kk_h.index_select(0, flat).reshape(na, cols.shape[1], 256)
                    vv_g = vv_h.index_select(0, flat).reshape(na, cols.shape[1], 256)
                    qkh = qpos[a0:a1, kh * 8:(kh + 1) * 8, :]
                    s = torch.matmul(qkh, kk_g.transpose(1, 2)) * 0.0625
                    s = s.masked_fill(~vmask[:, None, :], float('-inf'))
                    p = torch.softmax(s, dim=-1)
                    o_h = torch.matmul(p, vv_g)
                    attn[a0:a1, kh * 8:(kh + 1) * 8, :] = o_h
                    del kk_g, vv_g, s, p, o_h, cols, vmask
                del kk_h, vv_h
                continue
            for a0, a1, mask, msub, cols in masks:
                na = a1 - a0
                qkh = qpos[a0:a1, kh * 8:(kh + 1) * 8, :]
                if cols is not None:
                    kk_s = kk_h.index_select(0, cols)
                    vv_s = vv_h.index_select(0, cols)
                    s = torch.matmul(qkh.reshape(-1, 256), kk_s.t()).reshape(na, 8, -1) * 0.0625
                    s = s.masked_fill(~msub[:, None, :], float('-inf'))
                    p = torch.softmax(s, dim=-1)
                    o_h = torch.matmul(p.reshape(na * 8, -1), vv_s)
                    attn[a0:a1, kh * 8:(kh + 1) * 8, :] = o_h.reshape(na, 8, 256)
                    del s, p, o_h, kk_s, vv_s
                else:
                    s = torch.matmul(qkh.reshape(-1, 256), kk_h.t()).reshape(na, 8, kmax) * 0.0625
                    s = s.masked_fill(~mask[:, None, :], float('-inf'))
                    p = torch.softmax(s, dim=-1)
                    o_h = torch.matmul(p.reshape(na * 8, kmax), vv_h)
                    attn[a0:a1, kh * 8:(kh + 1) * 8, :] = o_h.reshape(na, 8, 256)
                    del s, p, o_h
            del kk_h, vv_h
        attn = attn * torch.sigmoid(gate)
        attn = attn.reshape(t, 4096)
        aout = self.lin_chunk_dm(attn, lay['o_proj'], U_o)
        self.extg.prefill_inject_add(h_slice, aout, inj, t)

    # ---------- MLP (token-grouped MoE + shared expert) ----------
    def mlp_stage(self, lay, mixed_mlp, inj_mlp, h, cs):
        L = self.L; dev = self.dev; sg = self.eng.signs
        ex = lay['experts']
        logits_ = F.linear(mixed_mlp, lay['router_gate_w'].float())
        rlog_ = logits_[:, :256]; sl_ = logits_[:, 256]
        pr_ = torch.softmax(rlog_, dim=-1)
        tv_, ti_ = torch.topk(pr_, 8, dim=-1)
        tv_ = tv_ / tv_.sum(dim=-1, keepdim=True)
        shared_logit, topv, topi = sl_, tv_, ti_
        # shared pre-WHT of MLP input for MoE gate/up (din signs, no sv), fp32 output
        # Must be computed before mixed_mlp is reused in-place as the MLP output accumulator.
        Bpre = torch.empty((L, 2048), dtype=torch.float32, device=dev)
        self.extg.prefill_prewht(mixed_mlp.contiguous(), sg[2048], self.empty, Bpre, 2048, 0)
        # shared expert: dequant 3 matrices into scratchpad, run on token chunks; write
        # results in-place into mixed_mlp (frees a full [L,2048] fp32 buffer at long ctx).
        sg_M, sg_N = 512, 2048
        sd_M, sd_N = 2048, 512
        off_g = 0
        U_sg = self.dequant_at(lay['shared_gate']['packed'], sg_M, sg_N, 8, 8, 10, 0, off_g)
        off_u = off_g + sg_N * sg_M
        U_su = self.dequant_at(lay['shared_up']['packed'], sg_M, sg_N, 8, 8, 10, 0, off_u)
        off_d = off_u + sg_N * sg_M
        U_sd = self.dequant_at(lay['shared_down']['packed'], sd_M, sd_N, 8, 8, 10, 0, off_d)
        out_mlp = mixed_mlp
        for c0 in range(0, L, cs):
            c1 = min(L, c0 + cs)
            xc = mixed_mlp[c0:c1]
            g_ = self.lin_chunk_dm(xc, lay['shared_gate'], U_sg)
            u_ = self.lin_chunk_dm(xc, lay['shared_up'], U_su)
            h_ = F.silu(g_) * u_
            d_ = self.lin_chunk_dm(h_, lay['shared_down'], U_sd)
            out_mlp[c0:c1] = d_ * torch.sigmoid(shared_logit[c0:c1])[:, None]
        # routed MoE token-grouped across the full sequence (each expert dequantized once)
        flat_exp = topi.reshape(-1)
        flat_tok = torch.arange(L, device=dev, dtype=torch.int64).unsqueeze(1).expand(L, 8).reshape(-1)
        flat_w = topv.reshape(-1)
        order = torch.argsort(flat_exp, stable=True)
        counts_cpu = torch.bincount(flat_exp, minlength=256).tolist()
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        sorted_tok_i32 = sorted_tok.to(torch.int32)
        rate_cpu = ex['rate_of_cpu'].tolist()
        gu_off = ex['gu_off_cpu'].tolist(); dn_off = ex['dn_off_cpu'].tolist()
        gu_su = ex['gu_su']; gu_sv = ex['gu_sv']; dn_su = ex['dn_su']; dn_sv = ex['dn_sv']
        pos_ = 0
        MAXB = 2048  # cap per-expert token microbatch so MoE buffers stay <=~75 MB at 32K ctx
        hlg_buf = torch.empty((2 * MAXB, 2048), dtype=torch.float16, device=dev)
        rg_buf = torch.empty(MAXB, dtype=torch.float32, device=dev)
        dg_buf = torch.empty((2 * MAXB, 1024), dtype=torch.float32, device=dev)
        hmid_buf = torch.empty((MAXB, 512), dtype=torch.float32, device=dev)
        hld_buf = torch.empty((2 * MAXB, 512), dtype=torch.float16, device=dev)
        rd_buf = torch.empty(MAXB, dtype=torch.float32, device=dev)
        dd_buf = torch.empty((2 * MAXB, 2048), dtype=torch.float32, device=dev)
        for e in range(256):
            cnt = counts_cpu[e]
            if cnt == 0:
                continue
            start = pos_; pos_ += cnt
            ri = rate_cpu[e]
            if ri < 0 or ri >= len(EXP_CFG):
                raise ValueError(f'unsupported expert rate index {ri}')
            kk, kk_alt, LL, logn = EXP_CFG[ri]
            gu_su_e = gu_su[e].float(); gu_sv_e = gu_sv[e].float()
            dn_su_e = dn_su[e].float(); dn_sv_e = dn_sv[e].float()
            for sub in range(0, cnt, MAXB):
                c = min(MAXB, cnt - sub)
                se = start + sub
                tok_i32 = sorted_tok_i32[se:se + c]
                ws = sorted_w[se:se + c]
                # gate/up: stack hi+lo rows -> one f16 GEMM [2c,2048] x U^T -> pair-sum epilogue + SiLU*up
                hl_gu = hlg_buf[:2 * c]
                rgu = rg_buf[:c]
                self.extg.prefill_gather_scale_fp16_scaled(Bpre, tok_i32, gu_sv_e,
                                                           hl_gu[:c], hl_gu[c:], rgu)
                Ugu = self.dequant_at(ex['gu_packed'], 1024, 2048, kk, LL, logn, gu_off[e], 0, kk_alt)
                Dgu = dg_buf[:2 * c]
                self.extg.prefill_gemm_f16_f32(Ugu, hl_gu, Dgu, 1024, 2048, 2 * c, 0)
                hmid = hmid_buf[:c]
                self.extg.prefill_moe_epi_act(Dgu, gu_su_e, sg[1024], rgu, hmid, c, c)
                # down: stack hi+lo -> one GEMM [2c,512] x U^T -> weighted scatter-add
                hl_dn = hld_buf[:2 * c]
                rdn = rd_buf[:c]
                self.extg.prefill_prewht_fp16_scaled(hmid, sg[512], dn_sv_e,
                                                     hl_dn[:c], hl_dn[c:], rdn, 512)
                Udn = self.dequant_at(ex['dn_packed'], 2048, 512, kk, LL, logn, dn_off[e], 0, kk_alt)
                Ddn = dd_buf[:2 * c]
                self.extg.prefill_gemm_f16_f32(Udn, hl_dn, Ddn, 2048, 512, 2 * c, 0)
                self.extg.prefill_epi_scatter(Ddn, dn_su_e, sg[2048], ws, rdn, tok_i32, out_mlp, 2048, c)
        # HC2 injection into h in place (single fused kernel over all tokens)
        self.extg.prefill_inject_add(h, out_mlp, inj_mlp, L)


@torch.no_grad()
def prefill_chunked(eng, token_ids, chunk_size=128, resume=False):
    ids = [int(t) for t in token_ids]
    L = len(ids)
    if L == 0:
        return eng.logits
    base_pos = int(eng.pos.item())
    if not resume:
        if base_pos != 0:
            raise RuntimeError('prefill_chunked expects fresh reset state (pos==0)')
    else:
        if len(eng.hist) - 2 != base_pos:
            raise RuntimeError(f'resume state mismatch hist {len(eng.hist)-2} pos {base_pos}')
    assert base_pos + L <= eng.max_ctx, (base_pos + L, eng.max_ctx)
    # exp129 Step0: automatic short-prompt fast path via the native single-token decode graph.
    # Avoids first-call chunked-prefill setup/scratch overhead for <=48-token prompts while
    # producing the exact same state (pos/kv_len/hist/h/logits) as sequential decode.
    if L <= 48 and getattr(eng, '_mm_pending', None) is None:
        cap_h = bool(getattr(eng, 'capture_h_stack', False))
        if cap_h:
            hs = torch.empty((L, HC_DIM), dtype=torch.bfloat16, device=eng.device)
        stages = getattr(eng, '_short_stage_bufs', None)
        if stages is None or len(stages) < 48:
            stages = [torch.empty(eng._stage_t.numel(), dtype=torch.uint8, pin_memory=True)
                      for _ in range(48)]
            eng._short_stage_bufs = stages
        g_nolm = getattr(eng, 'graph_nolm', None)
        g_full = eng.graph
        for i, tid in enumerate(ids):
            eng.pre_step_into(int(tid), stages[i])
            if g_full is not None:
                g = g_nolm if (i < L - 1 and g_nolm is not None) else g_full
                g.replay()
            else:
                eng._forward_ops(skip_lm=(i < L - 1))
            if cap_h:
                hs[i].copy_(eng.h)
        torch.cuda.synchronize()
        if cap_h:
            eng.last_h_stack = hs
        return eng.logits
    cs = int(chunk_size)
    ctx = _PrefillCtx(eng, ids, cs)
    dev = ctx.dev
    id_t = torch.tensor(ids, dtype=torch.long, device=dev)
    mm = getattr(eng, '_mm_pending', None)
    emb = eng.embed.view(torch.bfloat16)[id_t].float()
    if mm is not None:
        if resume or base_pos != 0:
            raise RuntimeError('multimodal prefill must start fresh at pos 0')
        if mm['ids'] != ids:
            raise RuntimeError('multimodal prefill token ids mismatch pending image staging')
        mask = (id_t == int(mm['image_token_id']))
        feats = mm['image_features'].to(device=dev, dtype=torch.float32)
        n_mask = int(mask.sum().item())
        if n_mask != int(feats.shape[0]):
            raise RuntimeError(f'image token/feature mismatch: {n_mask} pads vs {feats.shape[0]} features')
        emb[mask] = feats
        eng._mm_pending = None
    h = emb.repeat(1, 4).contiguous()
    del emb, id_t
    # batched Engram rows gathered once (used only by the PLE layer, layer 1)
    ple_layer = next((l for l in eng.layers if l['has_ple']), None)
    engram_rows = None
    if ple_layer is not None:
        offs = ctx.build_ngram_row_offsets()
        engram_rows = ctx.gather_engram_gpu(offs)
        del offs
    eps = ctx.eps
    mixed_all = torch.empty((L, HIDDEN), dtype=torch.float32, device=dev)
    inj_all = torch.empty((L, HC), dtype=torch.float32, device=dev)
    for lay in eng.layers:
        lay['_attn_hc_pre'] = ctx.hc_prepare(lay['attn_hc'])
        lay['_mlp_hc_pre'] = ctx.hc_prepare(lay['mlp_hc'])
        if lay['has_ple']:
            ple_wkey = lay['ple_key'].float().contiguous()
            ple_wval = lay['ple_val'].float().contiguous()
            ple_convw = lay['ple_conv'].float()
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                rc = engram_rows[c0 * 16:c1 * 16]
                ctx.ple_chunk(lay, h[c0:c1], rc, ple_wkey, ple_wval, ple_convw)
            del ple_wkey, ple_wval, ple_convw
            engram_rows = None
        ctx.gated_residual_into(h, lay['_attn_hc_pre'], mixed_all, inj_all, True)
        if lay['type'] == 'gdn':
            # dequant all attention WELQ matrices once into scratchpad (<=67.2 MB)
            qkv = lay['qkv']; z = lay['z']; op = lay['oproj']
            off = 0
            U_qkv = ctx.dequant_at(qkv['packed'], qkv['M'], qkv['N'], 8, 8, 10, 0, off); off += qkv['N'] * qkv['M']
            U_z = ctx.dequant_at(z['packed'], z['M'], z['N'], 8, 8, 10, 0, off); off += z['N'] * z['M']
            U_o = ctx.dequant_at(op['packed'], op['M'], op['N'], 8, 8, 10, 0, off); off += op['N'] * op['M']
            assert off <= ctx.scratch.numel()
            ba_w_f = lay['ba_w'].float()
            conv_w = lay['conv_w'].float()
            lay['_ba_w_f'] = ba_w_f
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                ctx.gdn_chunk(lay, h[c0:c1], c0, c1 - c0, U_qkv, U_z, U_o, conv_w,
                              mixed_all[c0:c1], inj_all[c0:c1])
            del U_qkv, U_z, U_o, ba_w_f, conv_w
            lay.pop('_ba_w_f', None)
        else:
            qp = lay['q_proj']; kp = lay['k_proj']; vp = lay['v_proj']; op = lay['o_proj']
            off = 0
            U_q = ctx.dequant_at(qp['packed'], qp['M'], qp['N'], 8, 8, 10, 0, off); off += qp['N'] * qp['M']
            U_k = ctx.dequant_at(kp['packed'], kp['M'], kp['N'], 8, 8, 10, 0, off); off += kp['N'] * kp['M']
            U_v = ctx.dequant_at(vp['packed'], vp['M'], vp['N'], 8, 8, 10, 0, off); off += vp['N'] * vp['M']
            U_o = ctx.dequant_at(op['packed'], op['M'], op['N'], 8, 8, 10, 0, off); off += op['N'] * op['M']
            assert off <= ctx.scratch.numel()
            Widx = lay['idx_q'].float() * lay['idx_scale'].float().unsqueeze(1)
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                ctx.qsa_chunk(lay, h[c0:c1], base_pos + c0, c1 - c0, U_q, U_k, U_v, U_o, Widx,
                              mixed_all[c0:c1], inj_all[c0:c1])
            del U_o, U_q, U_k, U_v, Widx
        # MLP stage: tiled tokenwise HC2 mixed/inj, then shared + token-grouped MoE
        ctx.gated_residual_into(h, lay['_mlp_hc_pre'], mixed_all, inj_all, True)
        ctx.mlp_stage(lay, mixed_all, inj_all, h, cs)
        for k in ('_attn_hc_pre', '_mlp_hc_pre'):
            lay.pop(k, None)
    # exp129: optional export of the trunk pre-collapse stream stack [L,8192] (BF16).
    # Keep it in pinned host memory for long prompts (chunked D2H conversion) so the
    # MTP prompt-context prefill does not add a 512 MiB GPU peak at 32K context.
    if getattr(eng, 'capture_h_stack', False):
        hs_cpu = torch.empty((L, HC_DIM), dtype=torch.bfloat16, pin_memory=True)
        for c0 in range(0, L, 512):
            c1 = min(L, c0 + 512)
            chunk_cpu = h[c0:c1].to('cpu', torch.float32)
            hs_cpu[c0:c1].copy_(chunk_cpu.to(torch.bfloat16))
            del chunk_cpu
        eng.last_h_stack = hs_cpu
    # final mixer on the last token only
    fpre = ctx.hc_prepare(eng.fixed)
    final_mixed, _ = ctx.gated_residual(h[-1:].contiguous(), fpre, False)
    lm_xrot = _had_last(final_mixed, 2048)[0]
    eng.lm_xrot.copy_(lm_xrot)
    eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, eng.lm_xrot, eng.logits, eng.V, 1024,
                             eng.argmax_pv, eng.argmax_pi)
    eng.ext.argmax_warps_fin(eng.argmax_pv, eng.argmax_pi, 8192, eng.argmax_out)
    eng.pos.fill_(base_pos + L); eng.kv_len.fill_(base_pos + L)
    eng.h.copy_(h[-1])
    eng.hist.extend(ids)
    torch.cuda.synchronize()
    return eng.logits
