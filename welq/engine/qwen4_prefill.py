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
exp136 pure-BF16 prefill: every dense/MoE/attention linear GEMM is a BF16 tensor-core GEMM
with FP32 accumulation and no FP16 activation downcasts.  Activations and WELQ codebook weights
are split into two BF16 terms (hi+lo, ~16 mantissa bits) so FP32-equivalent prefill parity is
retained at full BF16 throughput.  MoE experts are dequantized in device-indexed slabs into a
reusable 128 MiB BF16 pair scratchpad and executed with padded strided-batched BF16 GEMMs.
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
_MOE_PACK_RATIO = 1.25
_MOE_NEXP_CUT = 4
_MOE_LOW_T = 12
import os as _os0
_DENSE_TERMS = 3
_PF_LONG_OSEG = 0
if _os0.environ.get('WELQ_PREFILL_DENSE_TERMS'):
    _DENSE_TERMS = int(_os0.environ['WELQ_PREFILL_DENSE_TERMS'])
# rate_of index -> (k, k_alt, L, logn); index 3 is fractional 2.75 (alternating 5/6 bits)
EXP_CFG = [(4, 0, 10, 7), (5, 0, 9, 10), (6, 0, 8, 10), (5, 6, 10, 10),
           (8, 0, 8, 10), (7, 0, 8, 10), (4, 5, 10, 10)]
TAP_LAYERS = (19, 23, 27, 31, 35)
TAP_NEXT = {L + 1: i for i, L in enumerate(TAP_LAYERS)}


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
    def __init__(self, eng, ids, chunk_size, long_ctx=False):
        self.eng = eng
        self.dev = eng.device
        self.ids = [int(t) for t in ids]
        self.L = len(self.ids)
        self._long = bool(long_ctx or self.L > 8192)
        self.chunk = int(chunk_size)
        assert self.chunk > 0
        self.ext = eng.ext
        if not hasattr(eng, '_prefill_ext'):
            from welq.kernels.col256_gemv import get_gemv_ext
            eng._prefill_ext = get_gemv_ext(n_lut=1024)
        if not hasattr(eng, '_w_scratch'):
            # 33.6M BF16 hi elements = 67.2 MB; lo pair doubles to 134.4 MB.
            eng._w_scratch = torch.empty(33_600_000, dtype=torch.bfloat16, device=self.dev)
        if not hasattr(eng, '_w_scratch_lo'):
            eng._w_scratch_lo = torch.empty(33_600_000, dtype=torch.bfloat16, device=self.dev)
        self.extg = eng._prefill_ext
        self.scratch = eng._w_scratch
        self.scratch_lo = eng._w_scratch_lo
        self.empty = eng.empty_f32
        self.tb = int(eng.tb_mode)
        self.eps = float(eng.eps)
        self._ws = {}
        # exp136: reusable block-layout BF16 pair weight slab and padded activation/D buffers.
        # Long-context checkpoints (max_ctx > 8K) use a smaller slab cap to stay inside the
        # 15.0 GiB VRAM budget at 32K/128K.
        # exp147: long-context checkpoints use a smaller slab cap; optional env override
        # is a memory/speed tuning hook (same VRAM-safe default as exp145).
        import os as _os
        self.dense_terms = int(_os.environ.get('WELQ_PREFILL_DENSE_TERMS', str(_DENSE_TERMS)) or _DENSE_TERMS)
        _df_env = _os.environ.get('WELQ_QPF_DENSE_FAST')
        self.dense_f16 = self._long if _df_env is None else (_df_env == '1')
        _maxctx = int(getattr(eng, 'max_ctx', 8192))
        self.max_slab = 19 if _maxctx <= 8192 else int(_os.environ.get('WELQ_PF_SLAB_16K', '8'))
        _ms = _os.environ.get('WELQ_PREFILL_MAX_SLAB')
        if _ms:
            self.max_slab = max(1, int(_ms))
        self.moe_w_pair = torch.empty(self.max_slab * 2048 * 2048, dtype=torch.bfloat16, device=self.dev)
        self._slab_bufs = {}
        self._moe_meta_cache = {}

    def _lut(self, logn):
        return self.eng.lut7 if logn == 7 else self.eng.lut10

    # ---------- WELQ primitives (BF16 hi+lo pair dequant + BF16 GEMMs, FP32 accum) ----------
    def dequant_at(self, packed, M, N, k, L, logn, packed_off, elem_off, k_alt=0):
        if self.dense_f16:
            out = self.scratch[elem_off:elem_off + N * M]
            self.extg.dequant_col256_fp16(packed, out, M, N, k, L, logn, self._lut(logn),
                                          int(packed_off), self.tb, int(k_alt))
            return out.view(N, M), None, False
        # exp136: large-output dense weights use transposed [M,N] row-major layout to hit
        # the fast rocBLAS transposed-weight GEMM kernel; smaller output dims keep [N,M].
        transposed = (M >= 4096)
        out_hi = self.scratch[elem_off:elem_off + N * M]
        out_lo = self.scratch_lo[elem_off:elem_off + N * M]
        if transposed:
            self.extg.dequant_col256_bf16_pair_t(packed, out_hi, out_lo, M, N, k, L, logn,
                                                 self._lut(logn), int(packed_off), self.tb, int(k_alt))
            return out_hi.view(M, N), out_lo.view(M, N), True
        self.extg.dequant_col256_bf16_pair(packed, out_hi, out_lo, M, N, k, L, logn,
                                           self._lut(logn), int(packed_off), self.tb, int(k_alt))
        return out_hi.view(N, M), out_lo.view(N, M), False

    def _ws_tensor(self, shape, dtype, tag=None):
        key = (tag, tuple(shape), dtype)
        t = self._ws.get(key)
        if t is None:
            t = torch.empty(shape, dtype=dtype, device=self.dev)
            self._ws[key] = t
        return t

    def lin_chunk(self, X, U_pair, su, sv, dout, M, out=None):
        """X [t,N] fp32 -> Y [t,M] fp32 via hi+lo BF16 activations/weights (three BF16
        GEMM terms, FP32 accumulation) + H128/su/dout FP32 epilogue."""
        if self.dense_f16:
            from welq.engine.qwen4_prefill16 import get_prefill16_ext
            W16 = U_pair[0]
            N = int(W16.shape[0]); M = int(W16.shape[1]); t = int(X.shape[0])
            blk = 2048 if N >= 2048 else 512
            X2 = self._ws_tensor((t, N), torch.bfloat16)
            get_prefill16_ext().prefill_prewht_f16_single(
                X.contiguous(), self.eng.signs[N], sv.float(), X2, blk)
            D = self._ws_tensor((t, M), torch.float32)
            getattr(self.extg, 'prefill_gemm_' + 'f16_f32')(W16, X2, D, M, N, t, 0)
            Y = out if out is not None else torch.empty((t, M), dtype=torch.float32, device=self.dev)
            self.extg.prefill_epi_h128(D, su.float(), dout, self.empty, self.empty, Y, M, 0)
            return Y
        U_hi, U_lo, tr = U_pair
        N = U_hi.shape[1] if tr else U_hi.shape[0]
        t = X.shape[0]
        blk = 2048 if N >= 2048 else 512
        X2 = self._ws_tensor((2 * t, N), torch.bfloat16)
        X_hi = X2[:t]; X_lo = X2[t:]
        self.extg.prefill_prewht_bf16_pair(X.contiguous(), self.eng.signs[N], sv.float(),
                                           X_hi, X_lo, blk)
        D = self._ws_tensor((t, M), torch.float32)
        if tr:
            self.extg.prefill_gemm_bf16_acc_t(X_hi, X_lo, U_hi, U_lo, D, t, N, M, self.dense_terms)
        else:
            self.extg.prefill_gemm_bf16_acc(X_hi, X_lo, U_hi, U_lo, D, t, N, M, self.dense_terms)
        Y = out if out is not None else torch.empty((t, M), dtype=torch.float32, device=self.dev)
        self.extg.prefill_epi_h128(D, su.float(), dout, self.empty, self.empty, Y, M, 0)
        return Y

    def lin_chunk_dm(self, X, dm, U_T, out=None):
        return self.lin_chunk(X, U_T, dm['su'], dm['sv'], self.eng.signs[dm['M']], dm['M'], out=out)

    # ---------- Hyper-connections (GatedResidual) ----------
    def hc_prepare(self, hc):
        down = hc['down']
        if down.shape[0] != 260:
            down = F.pad(down, (0, 0, 0, 260 - down.shape[0]))
        up = hc['up']
        return (hc['norm'].float(), up.contiguous(), down.float().contiguous())

    def gated_residual(self, h, hc_pre, use_combine=True, out_mixed=None, out_inj=None,
                       add_out=None, add_inj=None):
        # exp136 parity-locked hybrid: exact FP32 down projection (full 260 rows) + BF16
        # hi+lo pair up projection.  This preserves strict v127/v128 prefill-vs-decode parity.
        norm_w, up_b, down_f = hc_pre
        t = h.shape[0]
        mixed = out_mixed if out_mixed is not None else torch.empty((t, HIDDEN), dtype=torch.float32, device=self.dev)
        if use_combine:
            inj = out_inj if out_inj is not None else torch.empty((t, HC), dtype=torch.float32, device=self.dev)
        else:
            inj = self.empty
        normed = self._ws_tensor((t, HC_DIM), torch.float32, tag='hc_normed')
        if add_out is not None:
            self.extg.prefill_hc_rmsnorm_add(h, norm_w, add_out, add_inj, normed, t, self.eps)
        else:
            self.extg.prefill_hc_rmsnorm(h.contiguous(), norm_w, normed, t, self.eps)
        down = F.linear(normed, down_f)
        wm = self._ws_tensor((t, 256), torch.float32)
        self.extg.prefill_hc_wm(down, wm, t)
        wm2 = self._ws_tensor((2 * t, 256), torch.bfloat16)
        self.extg.prefill_split_bf16_pair(wm, wm2[:t], wm2[t:])
        up = self._ws_tensor((t, HC_DIM), torch.float32, tag='hc_up')
        self.extg.prefill_gemm_bf16_acc_t(wm2[:t], wm2[t:], up_b, self.empty,
                                          up, t, 256, HC_DIM, 2)
        self.extg.prefill_hc_mix(up, normed, down, mixed, inj, t)
        return mixed, (None if not use_combine else inj)

    def gated_residual_into(self, h, hc_pre, out_mixed, out_inj, use_combine=True, tile=None,
                            add_out=None, add_inj=None):
        if tile is None:
            import os as _os
            tile = int(_os.environ.get('WELQ_PF_HC_TILE', '1024'))
        L = h.shape[0]
        for s in range(0, L, tile):
            e = min(L, s + tile)
            self.gated_residual(h[s:e], hc_pre, use_combine,
                                out_mixed[s:e], out_inj[s:e] if out_inj is not None else None,
                                add_out=add_out[s:e] if add_out is not None else None,
                                add_inj=add_inj[s:e] if add_inj is not None else None)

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
        dst = getattr(eng, '_ple_pin_dst', None)
        if dst is None or dst.numel() < R * 66:
            dst = torch.empty(R * 66, dtype=torch.uint8, pin_memory=True)
            eng._ple_pin_dst = dst
        eng.gather_engram_batch_host(int(dst.numpy().ctypes.data), offs_cpu)
        rows = torch.empty((R, 66), dtype=torch.uint8, device=self.dev)
        rows.copy_(dst[:R * 66].view(R, 66), non_blocking=True)
        torch.cuda.current_stream().synchronize()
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
        fast_loop = bool(B == 1 and Hv == 32 and Kd == 128 and Vd == 128 and chunk_size in (64, 128))
        if False and fast_loop:
            nM = B * Hv * nc
            new_values = torch.empty_like(v_beta)
            k_cum = torch.empty_like(decayed_k)
            self.extg.gdn_solve_tri_pair(ut.contiguous().view(nM, chunk_size, chunk_size),
                                         v_beta.contiguous().view(nM, chunk_size, Vd),
                                         decayed_k.contiguous().view(nM, chunk_size, Vd),
                                         new_values.view(nM, chunk_size, Vd),
                                         k_cum.view(nM, chunk_size, Vd),
                                         chunk_size, Vd, nM)
        else:
            new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
            k_cum = torch.linalg.solve_triangular(ut, decayed_k, upper=False, unitriangular=True)
            new_values = new_values.contiguous(); k_cum = k_cum.contiguous()
        state = torch.zeros((B, Hv, Kd, Vd), dtype=new_values.dtype, device=new_values.device) if initial_state is None else initial_state.to(new_values).clone()
        query = (query * cum_decay.exp().unsqueeze(-1)).contiguous()
        key = (key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)).contiguous()
        chunk_decay = cum_decay[..., -1].exp().contiguous()
        if fast_loop:
            out = torch.empty((B, L, Hv, Vd), dtype=torch.float32, device=query.device)
            self.extg.gdn_state_loop(
                query.view(Hv, nc, chunk_size, Kd), k_cum.view(Hv, nc, chunk_size, Kd),
                intra.contiguous().view(Hv, nc, chunk_size, chunk_size),
                key.view(Hv, nc, chunk_size, Kd), new_values.view(Hv, nc, chunk_size, Vd),
                chunk_decay.view(Hv, nc), state.view(Hv, Kd, Vd),
                out.view(L, Hv, Vd), Hv, nc, chunk_size, Kd, Vd, L)
            return out, state
        out = torch.zeros_like(new_values)
        chunk_decay6 = chunk_decay[..., None, None]
        for i in range(nc):
            v_new = new_values[:, :, i] - k_cum[:, :, i] @ state
            out[:, :, i] = query[:, :, i] @ state + intra[:, :, i] @ v_new
            state = state * chunk_decay6[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
        out = out.reshape(B, Hv, TL, Vd)[:, :, :L].transpose(1, 2).contiguous()
        return out, state

    def _gdn_delta_fast(self, qkv, ba, lay, initial_state, t, conv_w, chunk_size=64):
        H = 32; K = 128; V = 128; cs = chunk_size; dev = self.dev
        TL = ((t + cs - 1) // cs) * cs; nc = TL // cs
        qn = torch.empty((H, TL, K), dtype=torch.float32, device=dev)
        kn = torch.empty_like(qn); vb = torch.empty_like(qn); kb = torch.empty_like(qn)
        decay = torch.empty((H, TL), dtype=torch.float32, device=dev)
        Alog = lay['A_log'].float().contiguous(); dtb = lay['dt_bias'].float().contiguous()
        self.extg.gdn_conv_prep_chunk(qkv, ba.contiguous(), conv_w, lay['conv_state'],
                                      Alog, dtb, qn, kn, vb, kb, decay, t, TL)
        qnv = qn.view(1, H, nc, cs, K); knv = kn.view(1, H, nc, cs, K)
        vbv = vb.view(1, H, nc, cs, V); kbv = kb.view(1, H, nc, cs, K)
        cum = decay.view(1, H, nc, cs).cumsum(dim=3)
        if not hasattr(self, '_upper_masks'):
            self._upper_masks = {}
        su = self._upper_masks.get(cs)
        if su is None:
            su = torch.ones(cs, cs, dtype=torch.bool, device=dev).triu(1)
            self._upper_masks[cs] = su
        pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3))
        pairwise.masked_fill_(su, float('-inf')).exp_()
        ut = (kbv @ knv.transpose(-1, -2))
        ut.mul_(pairwise)
        intra = (qnv @ knv.transpose(-1, -2))
        intra.mul_(pairwise)
        cumf = cum.contiguous().view(H, nc, cs)
        nM = H * nc
        newv = torch.empty((H, nc, cs, V), dtype=torch.float32, device=dev)
        kcum = torch.empty_like(newv)
        self.extg.gdn_solve_tri_pair_cum(ut.contiguous().view(nM, cs, cs),
                                         vbv.contiguous().view(nM, cs, V),
                                         kb.view(H, nc, cs, V).contiguous().view(nM, cs, V),
                                         cumf.view(nM, cs),
                                         newv.view(nM, cs, V), kcum.view(nM, cs, V),
                                         cs, V, nM)
        state = initial_state.clone().to(torch.float32).contiguous()
        out = torch.empty((1, t, H, V), dtype=torch.float32, device=dev)
        self.extg.gdn_state_loop_cum(qn.view(H, nc, cs, K), kcum,
                                     intra.contiguous().view(H, nc, cs, cs),
                                     kn.view(H, nc, cs, K), newv, cumf,
                                     state.view(H, K, V), out.view(t, H, V),
                                     H, nc, cs, K, V, t)
        return out, state

    def gdn_chunk(self, lay, h_slice, c0, t, U_qkv, U_z, U_o, conv_w, mixed, inj):
        eps = self.eps; dev = self.dev; L = self.L
        qkv = self.lin_chunk_dm(mixed, lay['qkv'], U_qkv)  # [t,8192]
        z = self.lin_chunk_dm(mixed, lay['z'], U_z)        # [t,4096]
        ba = F.linear(mixed, lay['_ba_w_f'])               # [t,64]
        init_state = lay['ssm_state'].unsqueeze(0).float()
        core, final_state = self._gdn_delta_fast(qkv, ba, lay, init_state, t, conv_w, chunk_size=64)
        lay['ssm_state'].copy_(final_state.squeeze(0))
        if t >= 3:
            self.extg.prefill_gdn_conv_state(qkv, lay['conv_state'], t)
        else:
            ext = torch.cat((lay['conv_state'], qkv), dim=0)
            lay['conv_state'].copy_(ext[t:t + 3].contiguous())
        o = torch.empty((t, 4096), dtype=torch.float32, device=dev)
        self.extg.prefill_gdn_post(core, z, lay['norm_w'].float(), o, t, eps)
        self.lin_chunk_dm(o, lay['oproj'], U_o, out=self.attn_out[:t])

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
            tier = lay.get('tier')
            if tier is not None:
                self.eng.tiered_kv_host.write_chunk(tier, pk, pv, sk, sv, c0, c1)
            else:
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

    def _tiered_attn(self, lay, qpos, topg, c0, t, ng, attn):
        from .qwen4_kv_tiered import get_tiered_ext
        tier = lay['tier']
        newest = int(c0) + int(t) - 1
        if ng < 0:
            tg = self._ws_tensor((0,), torch.int32)
        else:
            tg = topg
        get_tiered_ext().tiered_qsa_sparse_attn(
            qpos.contiguous(), tg.contiguous(),
            tier['gpu_k'], tier['gpu_v'], tier['gpu_ks'], tier['gpu_vs'],
            tier['host_k'], tier['host_v'], tier['host_ks'], tier['host_vs'],
            attn, int(c0), int(t), newest, int(tier['sink']), int(tier['ring']),
            self.eng.tiered_stats)

    def _qsa_dense_attn_fast(self, lay, qpos, c0, t, attn):
        # exp136: dense causal BF16/fp32/int4 attention via the register-math kernel for
        # prefixes <=2048 (c0==0); causal loop runs tok=0..pos inside the kernel.
        if lay.get('tier') is not None:
            return self._tiered_attn(lay, qpos, None, c0, t, -1, attn)
        dummy = self._ws_tensor((1,), torch.int32)
        self.extg.qsa_sparse_attn(qpos.contiguous(), dummy, lay['kcache'], lay['vcache'],
                                  lay['kscale'], lay['vscale'], attn, c0, t, -1,
                                  int(self.eng.kv_mode))

    def _qsa_sparse_attn_fast(self, lay, qpos, qidx, c0, t, kmax, attn, dev):
        Gmax = kmax // 4
        gkl = self.eng._group_keys_float(lay, Gmax)
        pos_q = torch.arange(c0, c0 + t, device=dev, dtype=torch.int64)
        Gt_all = (pos_q + 1) // 4
        qidx_f = qidx.reshape(t * 4, 128).float()
        gi = torch.arange(Gmax, device=dev, dtype=torch.int64)
        # Memory-budgeted large-QB top-k (cuts ~32 Python micro-batches/chunk to 1-3).
        # Workspace cap 32M floats (~128 MB) for <=256K ctx; 16-row cap beyond.
        import os as _os_qb
        _qb_env = int(_os_qb.environ.get('WELQ_PF_QSA_QB', '0') or 0)
        if _qb_env > 0:
            QB = max(1, min(t, _qb_env))
        elif _qb_env < 0:
            QB = 16 if Gmax > 65536 else 64
        else:
            QB = max(16, min(t, 32_000_000 // max(1, 4 * Gmax)))
            if Gmax > 65536:
                QB = min(QB, 16)
        parts = []
        kk = 512 if Gmax >= 512 else Gmax
        for qa in range(0, t, QB):
            qb = min(t, qa + QB); nq = qb - qa
            sc = torch.matmul(qidx_f[qa * 4:qb * 4], gkl.t()).reshape(nq, 4, Gmax)
            sc = torch.relu_(sc).sum(dim=1) * (128.0 ** -0.5)
            sc = sc.masked_fill(gi[None, :] >= Gt_all[qa:qb, None], float('-inf'))
            parts.append(torch.topk(sc, kk, dim=-1, largest=True, sorted=False).indices)
            del sc
        topg = torch.cat(parts, 0).to(torch.int32).contiguous()
        if lay.get('tier') is not None:
            return self._tiered_attn(lay, qpos, topg, c0, t, int(topg.shape[1]), attn)
        self.extg.qsa_sparse_attn(qpos.contiguous(), topg, lay['kcache'], lay['vcache'],
                                  lay['kscale'], lay['vscale'], attn, c0, t,
                                  int(topg.shape[1]), int(self.eng.kv_mode))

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
            self.eng._store_group_keys_chunk(lay, g0, gk)
        for p in range(max(c0, c1 - 4), c1):
            lay['tail'][p & 3].copy_(ki_raw[p - c0])
        qidx = qidx_
        if (getattr(self.eng, 'capture_dspine_state', False)
                and c1 == getattr(self, 'base_pos', 0) + L
                and lay.get('L') in self.eng._dspine_qsa_lids):
            self.eng._dspine_qidx_cap[lay['L']] = qidx_[-1].detach().clone()
        # dense/sparse attention directly from the target KV cache, head-outer to keep
        # only one head's dequantized K/V resident at a time (no 134 MB FP32 kwork/vwork).
        kmax = c1
        if self.eng.kv_mode in (0, 1, 3) and c0 < 2048:
            attn = torch.empty((t, 16, 256), dtype=torch.float32, device=dev)
            self._qsa_dense_attn_fast(lay, qpos, c0, t, attn)
        elif c0 >= 2048 and self.eng.kv_mode in (0, 1, 3):
            attn = torch.empty((t, 16, 256), dtype=torch.float32, device=dev)
            self._qsa_sparse_attn_fast(lay, qpos, qidx, c0, t, kmax, attn, dev)
        else:
            achunk = max(1, min(128, 8_000_000 // max(1, 8 * kmax)))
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
                gkl = self.eng._group_keys_float(lay, Gmax)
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
                        gkl = self.eng._group_keys_float(lay, Gmax).float()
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
                            gkl = self.eng._group_keys_float(lay, Gmax).float()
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
            # exp136: tokens beyond the dense causal window (>2050) use BF16 attention matmuls
            # (T<=2048 strict parity path never enters this branch; NIAH/QA unaffected).
            use_bf16_attn = bool(c0 >= 2048)
            for kh in range(2):
                kk_h = self._kv_read_head(lay, 'k', kh, kmax)
                vv_h = self._kv_read_head(lay, 'v', kh, kmax)
                if use_bf16_attn:
                    kk_b = kk_h.to(torch.bfloat16)
                    vv_b = vv_h.to(torch.bfloat16)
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
                        if use_bf16_attn:
                            s = torch.matmul(qkh.reshape(-1, 256).to(torch.bfloat16), kk_b.t()).reshape(na, 8, kmax)
                            s = s * 0.0625
                            s = s.masked_fill(~mask[:, None, :], float('-inf'))
                            p = torch.softmax(s, dim=-1)
                            o_h = torch.matmul(p.reshape(na * 8, kmax), vv_b)
                            attn[a0:a1, kh * 8:(kh + 1) * 8, :] = o_h.reshape(na, 8, 256).float()
                        else:
                            s = torch.matmul(qkh.reshape(-1, 256), kk_h.t()).reshape(na, 8, kmax) * 0.0625
                            s = s.masked_fill(~mask[:, None, :], float('-inf'))
                            p = torch.softmax(s, dim=-1)
                            o_h = torch.matmul(p.reshape(na * 8, kmax), vv_h)
                            attn[a0:a1, kh * 8:(kh + 1) * 8, :] = o_h.reshape(na, 8, 256)
                        del s, p, o_h
                if use_bf16_attn:
                    del kk_b, vv_b
                del kk_h, vv_h
        attn = attn * torch.sigmoid(gate)
        attn = attn.reshape(t, 4096)
        self.lin_chunk_dm(attn, lay['o_proj'], U_o, out=self.attn_out[:t])

    # ---------- MLP (token-grouped MoE + shared expert) ----------
    def _moe_meta(self, lay):
        # Static per-layer MoE routing metadata; cache on the layer dict so prefill calls
        # reuse it without rebuilding or re-uploading rank maps.
        meta = lay.get('_moe_meta136')
        if meta is not None:
            return meta
        rate_cpu = [int(x) for x in lay['experts']['rate_of_cpu'].tolist()]
        groups = []; rank_to_expert = []; rank_map = [0] * 256
        for r in range(len(EXP_CFG)):
            ids = [e for e in range(256) if rate_cpu[e] == r]
            if not ids:
                continue
            rs = len(rank_to_expert)
            for e in ids:
                rank_map[e] = len(rank_to_expert)
                rank_to_expert.append(e)
            groups.append((r, rs, len(rank_to_expert)))
        if len(rank_to_expert) != 256:
            raise ValueError('unsupported expert rate partition')
        meta = dict(groups=groups, rank_to_expert=rank_to_expert,
                    rate_cpu=rate_cpu, rank_map=rank_map)
        lay['_moe_meta136'] = meta
        return meta

    def _slab_buf(self, name, rows, cols, dtype):
        key = (name, dtype)
        t = self._slab_bufs.get(key)
        if t is None or t.shape[0] < rows:
            t = torch.empty((rows, cols), dtype=dtype, device=self.dev)
            self._slab_bufs[key] = t
        return t[:rows]

    def _flat_buf(self, name, n, dtype):
        key = (name, dtype)
        t = self._slab_bufs.get(key)
        if t is None or t.numel() < n:
            t = torch.empty(n, dtype=dtype, device=self.dev)
            self._slab_bufs[key] = t
        return t[:n]

    def _run_low_pairs(self, lay, Bpre, out_mlp, low_tok, low_eid, low_w, pair_starts,
                       P_low, sg512, sg1024, sg2048, L):
        ex = lay['experts']
        y_gu = self._flat_buf('low_ygu', P_low * 1024, torch.float32)
        xr = self._flat_buf('low_xr', P_low * 512, torch.float32)
        yp = self._flat_buf('low_yp', P_low * 2048, torch.float32)
        self.extg.prefill_pair_gateup(ex['gu_packed'], ex['gu_off'], ex['gu_su'], ex['gu_sv'],
                                      sg1024, Bpre, low_tok, low_eid, ex['rate_of'], y_gu,
                                      self.eng.lut7, self.eng.lut10, self.tb)
        self.extg.prefill_pair_act_prep(y_gu, sg512, ex['dn_sv'], low_eid, xr)
        self.extg.prefill_pair_down(ex['dn_packed'], ex['dn_off'], ex['dn_su'], sg2048, xr,
                                    low_eid, low_w, ex['rate_of'], yp,
                                    self.eng.lut7, self.eng.lut10, self.tb)
        self.extg.prefill_pair_scatter(yp, pair_starts, out_mlp, L)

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
        sc_shared = min(L, 2048)
        for c0 in range(0, L, sc_shared):
            c1 = min(L, c0 + sc_shared)
            xc = mixed_mlp[c0:c1]
            g_ = self.lin_chunk_dm(xc, lay['shared_gate'], U_sg)
            u_ = self.lin_chunk_dm(xc, lay['shared_up'], U_su)
            h_ = F.silu(g_) * u_
            d_ = self.lin_chunk_dm(h_, lay['shared_down'], U_sd)
            out_mlp[c0:c1] = d_ * torch.sigmoid(shared_logit[c0:c1])[:, None]
        # routed MoE: build per-layer active expert list grouped by (rate, token count)
        # for minimal padding waste, then run padded block-layout BF16 pair dequant +
        # one strided-batched block BF16 GEMM per slab/direction (4-term block includes
        # hi*hi + lo*hi + hi*lo + tiny lo*lo; FP32 accumulation/output).
        meta = self._moe_meta(lay)
        flat_exp = topi.reshape(-1)
        flat_w = topv.reshape(-1)
        flat_tok = torch.arange(L, device=dev, dtype=torch.int64).unsqueeze(1).expand(L, 8).reshape(-1)
        counts_orig = torch.bincount(flat_exp, minlength=256)
        counts_orig_cpu = counts_orig.cpu().tolist()
        rate_cpu = meta['rate_cpu']
        # exp136: route very-low-count experts (<=_MOE_LOW_T tokens) to direct packed-weight
        # decode GEMV pairs instead of dequantizing full weight pairs for a handful of tokens.
        tlow = _MOE_LOW_T if self.tb == 2 else 0
        P_low = 0
        lowflag = [False] * 256
        if tlow > 0:
            for e in range(256):
                c = counts_orig_cpu[e]
                if 0 < c <= tlow and rate_cpu[e] < 3:
                    lowflag[e] = True
                    P_low += c
        low_tok = low_eid = low_w = pair_starts = None
        groups = []; rank_to_expert = []
        for r in range(len(EXP_CFG)):
            ids = [e for e in range(256) if rate_cpu[e] == r and counts_orig_cpu[e] > 0
                   and not lowflag[e]]
            ids.sort(key=lambda e: counts_orig_cpu[e])
            if ids:
                rs = len(rank_to_expert)
                rank_to_expert.extend(ids)
                groups.append((r, rs, len(rank_to_expert)))
        nact = len(rank_to_expert)
        sg512 = sg[512]; sg1024 = sg[1024]; sg2048 = sg[2048]
        # One stable sort partitions assignments: active experts by their per-prompt rank
        # (rank 0..nact-1), then low-count expert assignments at key=nact preserving original
        # token-major/topk-major order. This replaces boolean indexing / nonzero syncs.
        rank_map = [0] * 256
        for rank, e in enumerate(rank_to_expert):
            rank_map[e] = rank
        for e in range(256):
            if lowflag[e]:
                rank_map[e] = nact
        pack = torch.tensor(rank_map + rank_to_expert, dtype=torch.int64, device=dev)
        rank_map_t = pack[:256]
        rank_exp_t = pack[256:].to(torch.int32)
        key = rank_map_t[flat_exp]
        order = torch.argsort(key, stable=True)
        P_act = int(flat_exp.numel()) - P_low
        act_order = order[:P_act]
        if P_low > 0:
            low_order = order[P_act:]
            low_tok = (low_order >> 3).to(torch.int32)
            low_eid = flat_exp[low_order].to(torch.int32)
            low_w = flat_w[low_order].to(torch.float32)
            tok_counts = torch.bincount(low_tok.to(torch.int64), minlength=L)
            pair_starts = torch.empty((L + 1,), dtype=torch.int32, device=dev)
            pair_starts[0] = 0
            pair_starts[1:] = torch.cumsum(tok_counts.to(torch.int32), 0)
        if nact == 0:
            if P_low > 0:
                self._run_low_pairs(lay, Bpre, out_mlp, low_tok, low_eid, low_w, pair_starts,
                                    P_low, sg512, sg1024, sg2048, L)
            return
        sort_key = key[act_order]
        sorted_tok = flat_tok[act_order].to(torch.int32)
        sorted_w = flat_w[act_order].to(torch.float32)
        counts = torch.bincount(sort_key, minlength=nact)
        counts_i32 = counts.to(torch.int32)
        offs_all = torch.cumsum(counts_i32, 0, dtype=torch.int32)
        counts_sorted_cpu = [counts_orig_cpu[e] for e in rank_to_expert]
        prefix = [0] * (nact + 1)
        for i in range(nact):
            prefix[i + 1] = prefix[i] + counts_sorted_cpu[i]
        import os as _os
        MAX_SLAB = self.max_slab
        MAX_PAD_ROWS = 16384 if L <= 2048 else (4096 if L <= 8192 else int(_os.environ.get('WELQ_PF_PAD_16K', '2048')))
        _mp = _os.environ.get('WELQ_PREFILL_MAX_PAD')
        if _mp:
            MAX_PAD_ROWS = max(64, int(_mp))
        slabs = []
        for r, rs, re_ in groups:
            a = rs
            while a < re_:
                b = a; curmax = 0; nexp = 0; csum = 0
                while b < re_:
                    c = counts_sorted_cpu[b]
                    nmax = c if c > curmax else curmax
                    padded = (nexp + 1) * nmax
                    if b > a and (nexp + 1 > MAX_SLAB or padded > MAX_PAD_ROWS or
                                  (nexp >= _MOE_NEXP_CUT and padded > _MOE_PACK_RATIO * (csum + c))):
                        break
                    curmax = nmax; nexp += 1; csum += c; b += 1
                slabs.append((r, a, b, prefix[a], prefix[b]))
                a = b
        for ri, ra, rb, row_start, row_end in slabs:
            cnts_cpu = counts_sorted_cpu[ra:rb]
            mc = max(cnts_cpu)
            if mc <= 0:
                continue
            B = rb - ra
            Tpad = B * mc
            eids = rank_exp_t[ra:rb]
            cnt_slab = counts_i32[ra:rb]
            if ra == 0:
                offs_slab = offs_all[ra:rb]
            else:
                offs_slab = offs_all[ra:rb] - offs_all[ra - 1]
            kk, kk_alt, LL, logn = EXP_CFG[ri]
            lut = self._lut(logn)
            _mf_env = _os.environ.get('WELQ_QPF_MOE_FAST')
            _moe_fast = (3 if self._long else 0) if _mf_env is None else int(_mf_env or 0)
            if _moe_fast == 3:
                from welq.engine.qwen4_prefill16 import get_prefill16_ext
                _e16 = get_prefill16_ext()
                abuf16 = self._flat_buf('moe_act_f16', Tpad * 2048, torch.bfloat16)
                agu_h = abuf16.view(Tpad, 2048)
                _e16.prefill_moe_gather_f16_block(
                    Bpre, sorted_tok, cnt_slab, offs_slab, eids, ex['gu_sv'],
                    agu_h, row_start, mc, 2048)
                wgu_f16 = self.moe_w_pair[:B * 2048 * 1024]
                _e16.dequant_col256_f16_batch(
                    ex['gu_packed'], wgu_f16, eids, ex['gu_off'],
                    1024, 2048, kk, LL, logn, lut, self.tb, kk_alt)
                hmid = self._flat_buf('moe_hmid', Tpad * 512, torch.float32).view(Tpad, 512)
                dgu = self._flat_buf('moe_d3', Tpad * 1024, torch.float32).view(Tpad, 1024)
                _e16.prefill_moe_gemm_f16_single(agu_h, wgu_f16, dgu, B, mc, 2048, 1024)
                self.extg.prefill_moe_epi_act_single(dgu, ex['gu_su'], sg1024, eids, hmid, mc)
                wdn_f16 = self.moe_w_pair[:B * 512 * 2048]
                _e16.dequant_col256_f16_batch(
                    ex['dn_packed'], wdn_f16, eids, ex['dn_off'],
                    2048, 512, kk, LL, logn, lut, self.tb, kk_alt)
                adn_h = abuf16[:Tpad * 512].view(Tpad, 512)
                _e16.prefill_moe_prewht_f16_block(
                    hmid, sg512, ex['dn_sv'], cnt_slab, eids, adn_h, mc)
                ddn = self._flat_buf('moe_d2', Tpad * 2048, torch.float32).view(Tpad, 2048)
                _e16.prefill_moe_gemm_f16_single(adn_h, wdn_f16, ddn, B, mc, 512, 2048)
                sub_row = row_start
                for bi in range(B):
                    cnt = cnts_cpu[bi]
                    if cnt == 0:
                        continue
                    e = rank_to_expert[ra + bi]
                    r1 = sub_row + cnt
                    self.extg.prefill_epi_scatter_single(
                        ddn, bi, mc, cnt, ex['dn_su'][e], sg2048,
                        sorted_w[sub_row:r1], sorted_tok[sub_row:r1], out_mlp, 2048)
                    sub_row = r1
                del agu_h, adn_h
                continue
            if _moe_fast:
                from welq.engine.qwen4_prefill16 import get_prefill16_ext
                _e16 = get_prefill16_ext()
                abuf = self._flat_buf('moe_act_block', Tpad * 2 * 2048, torch.bfloat16)
                agu_block = abuf.view(B * 2 * mc, 2048)
                self.extg.prefill_moe_gather_bf16_block(
                    Bpre, sorted_tok, cnt_slab, offs_slab, eids, ex['gu_sv'],
                    agu_block, row_start, mc, 2048)
                wgu_s = self.moe_w_pair[:B * 2048 * 1024]
                self.extg.dequant_col256_bf16_batch(
                    ex['gu_packed'], wgu_s, eids, ex['gu_off'],
                    1024, 2048, kk, LL, logn, lut, self.tb, kk_alt)
                hmid = self._flat_buf('moe_hmid', Tpad * 512, torch.float32).view(Tpad, 512)
                if _moe_fast == 1:
                    dgu = self._flat_buf('moe_d3', Tpad * 1024, torch.float32).view(Tpad, 1024)
                    _e16.prefill_moe_gemm_bf16_single(agu_block, wgu_s, dgu, B, mc, 2048, 1024, 0)
                    self.extg.prefill_moe_epi_act_single(dgu, ex['gu_su'], sg1024, eids, hmid, mc)
                else:
                    dgu2 = self._flat_buf('moe_d3', Tpad * 2048, torch.float32)[:2 * Tpad * 1024].view(2 * Tpad, 1024)
                    _e16.prefill_moe_gemm_bf16_single(agu_block, wgu_s, dgu2, B, mc, 2048, 1024, 1)
                    self.extg.prefill_moe_epi_act_single_stack(dgu2, ex['gu_su'], sg1024, eids, hmid, mc)
                wdn_s = self.moe_w_pair[:B * 512 * 2048]
                self.extg.dequant_col256_bf16_batch(
                    ex['dn_packed'], wdn_s, eids, ex['dn_off'],
                    2048, 512, kk, LL, logn, lut, self.tb, kk_alt)
                adn_block = abuf[:B * 2 * mc * 512].view(B * 2 * mc, 512)
                self.extg.prefill_moe_prewht_bf16_block(
                    hmid, sg512, ex['dn_sv'], cnt_slab, eids, adn_block, mc)
                sub_row = row_start
                if _moe_fast == 1:
                    ddn = self._flat_buf('moe_d2', Tpad * 2048, torch.float32).view(Tpad, 2048)
                    _e16.prefill_moe_gemm_bf16_single(adn_block, wdn_s, ddn, B, mc, 512, 2048, 0)
                    for bi in range(B):
                        cnt = cnts_cpu[bi]
                        if cnt == 0:
                            continue
                        e = rank_to_expert[ra + bi]
                        r1 = sub_row + cnt
                        self.extg.prefill_epi_scatter_single(
                            ddn, bi, mc, cnt, ex['dn_su'][e], sg2048,
                            sorted_w[sub_row:r1], sorted_tok[sub_row:r1], out_mlp, 2048)
                        sub_row = r1
                else:
                    ddn2 = self._flat_buf('moe_d2', 2 * Tpad * 2048, torch.float32)[:2 * Tpad * 2048].view(2 * Tpad, 2048)
                    _e16.prefill_moe_gemm_bf16_single(adn_block, wdn_s, ddn2, B, mc, 512, 2048, 1)
                    for bi in range(B):
                        cnt = cnts_cpu[bi]
                        if cnt == 0:
                            continue
                        e = rank_to_expert[ra + bi]
                        r1 = sub_row + cnt
                        self.extg.prefill_epi_scatter_single_stack(
                            ddn2, bi, mc, cnt, ex['dn_su'][e], sg2048,
                            sorted_w[sub_row:r1], sorted_tok[sub_row:r1], out_mlp, 2048)
                        sub_row = r1
                del agu_block, adn_block
                continue
            # gate/up: always stacked-row 2-GEMM (A_hi+A_lo rows against W_hi, then A_hi
            # against W_lo) which halves W reads and cuts 3 calls -> 2.  Old layout
            # [B,K,2Nout] for mc<=500, transposed [B,2Nout,K] above the old-orientation cliff.
            gu_t = mc > 500
            wgu_pair = self.moe_w_pair[:B * 2048 * 2048]
            if gu_t:
                self.extg.dequant_col256_bf16_block_pair_batch_t(
                    ex['gu_packed'], wgu_pair, eids, ex['gu_off'],
                    1024, 2048, kk, LL, logn, lut, self.tb, kk_alt)
            else:
                self.extg.dequant_col256_bf16_block_pair_batch(
                    ex['gu_packed'], wgu_pair, eids, ex['gu_off'],
                    1024, 2048, kk, LL, logn, lut, self.tb, kk_alt)
            abuf = self._flat_buf('moe_act_block', Tpad * 2 * 2048, torch.bfloat16)
            agu_block = abuf.view(B * 2 * mc, 2048)
            self.extg.prefill_moe_gather_bf16_block(
                Bpre, sorted_tok, cnt_slab, offs_slab, eids, ex['gu_sv'],
                agu_block, row_start, mc, 2048)
            dflat = self._flat_buf('moe_d3', Tpad * 2048, torch.float32)
            dgu2 = dflat[:2 * Tpad * 1024].view(2 * Tpad, 1024)
            if gu_t:
                self.extg.prefill_moe_gemm_bf16_strided_t2s(
                    agu_block, wgu_pair.view(B, 2048, 2048), dgu2, B, mc, 2048, 1024)
            else:
                self.extg.prefill_moe_gemm_bf16_3term2s(
                    agu_block, wgu_pair.view(B, 2048, 2048), dgu2, B, mc, 2048, 1024)
            hmid = self._flat_buf('moe_hmid', Tpad * 512, torch.float32).view(Tpad, 512)
            self.extg.prefill_moe_epi_act_single_stack(
                dgu2, ex['gu_su'], sg1024, eids, hmid, mc)
            # down: at L<=2048 use stacked 2-GEMM (memory slack); for longer contexts
            # keep the 3-term path to stay inside the 8K VRAM budget.
            dn_stack = L <= int(_os.environ.get('WELQ_PF_DN_STACK_MAX_L', '2048'))
            dn_t = ((mc >= 320 and mc <= 960) if dn_stack else (448 <= mc < 2048))
            wdn_pair = self.moe_w_pair[:B * 512 * 4096]
            if dn_t:
                self.extg.dequant_col256_bf16_block_pair_batch_t(
                    ex['dn_packed'], wdn_pair, eids, ex['dn_off'],
                    2048, 512, kk, LL, logn, lut, self.tb, kk_alt)
            else:
                self.extg.dequant_col256_bf16_block_pair_batch(
                    ex['dn_packed'], wdn_pair, eids, ex['dn_off'],
                    2048, 512, kk, LL, logn, lut, self.tb, kk_alt)
            adn_block = abuf[:B * 2 * mc * 512].view(B * 2 * mc, 512)
            self.extg.prefill_moe_prewht_bf16_block(
                hmid, sg512, ex['dn_sv'], cnt_slab, eids, adn_block, mc)
            if dn_stack:
                dflat2 = self._flat_buf('moe_d2', 2 * Tpad * 2048, torch.float32)
                ddn2 = dflat2[:2 * Tpad * 2048].view(2 * Tpad, 2048)
                if dn_t:
                    self.extg.prefill_moe_gemm_bf16_strided_t2s(
                        adn_block, wdn_pair.view(B, 4096, 512), ddn2, B, mc, 512, 2048)
                else:
                    self.extg.prefill_moe_gemm_bf16_3term2s(
                        adn_block, wdn_pair.view(B, 512, 4096), ddn2, B, mc, 512, 2048)
                sub_row = row_start
                for bi in range(B):
                    cnt = cnts_cpu[bi]
                    if cnt == 0:
                        continue
                    e = rank_to_expert[ra + bi]
                    r1 = sub_row + cnt
                    self.extg.prefill_epi_scatter_single_stack(
                        ddn2, bi, mc, cnt, ex['dn_su'][e], sg2048,
                        sorted_w[sub_row:r1], sorted_tok[sub_row:r1], out_mlp, 2048)
                    sub_row = r1
                del ddn2
            else:
                ddn = dflat[:Tpad * 2048].view(Tpad, 2048)
                if dn_t:
                    self.extg.prefill_moe_gemm_bf16_strided_t(
                        adn_block, wdn_pair.view(B, 4096, 512), ddn, B, mc, 512, 2048)
                else:
                    self.extg.prefill_moe_gemm_bf16_3term(
                        adn_block, wdn_pair.view(B, 512, 4096), ddn, B, mc, 512, 2048)
                sub_row = row_start
                for bi in range(B):
                    cnt = cnts_cpu[bi]
                    if cnt == 0:
                        continue
                    e = rank_to_expert[ra + bi]
                    r1 = sub_row + cnt
                    self.extg.prefill_epi_scatter_single(
                        ddn, bi, mc, cnt, ex['dn_su'][e], sg2048,
                        sorted_w[sub_row:r1], sorted_tok[sub_row:r1], out_mlp, 2048)
                    sub_row = r1
                del ddn
            del agu_block, dgu2, adn_block
        if P_low > 0:
            self._run_low_pairs(lay, Bpre, out_mlp, low_tok, low_eid, low_w, pair_starts,
                                P_low, sg512, sg1024, sg2048, L)
        # HC2 injection into h is fused into the next layer's HC RMSNorm (or applied
        # once after the loop / before a PLE layer).


def _prefill_oseg_default(eng, L):
    env = _os0.environ.get('WELQ_QPF_OSEG')
    if env is not None:
        return int(env)
    if L <= 8192:
        return 0
    rc = getattr(eng, '_rate_expert_counts', None) or {}
    tot = sum(int(v) for v in rc.values())
    if tot > 0:
        avg = sum(float(k) * int(v) for k, v in rc.items()) / float(tot)
        if avg > 2.6:
            return 4096
    return 0


@torch.no_grad()
def prefill_chunked(eng, token_ids, chunk_size=128, resume=False, _long_ctx=False):
    ids = [int(t) for t in token_ids]
    L = len(ids)
    if L == 0:
        return eng.logits
    _oseg = _prefill_oseg_default(eng, L)
    if not resume and _oseg > 0 and L > _oseg:
        _res = None
        for _pos in range(0, L, _oseg):
            _part = ids[_pos:_pos + _oseg]
            _res = prefill_chunked(eng, _part, chunk_size=chunk_size, resume=(_pos > 0), _long_ctx=True)
            if _pos + _oseg < L:
                torch.cuda.empty_cache()
        return _res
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
    if (L <= 48 and getattr(eng, '_mm_pending', None) is None
            and not getattr(eng, 'capture_dspine_state', False)
            and getattr(eng, 'head_alias_rt', None) is None
            and not getattr(eng, '_head_alias', False)):
        cap_h = bool(getattr(eng, 'capture_h_stack', False))
        cap_taps = bool(getattr(eng, 'capture_dflash_taps', False))
        if cap_h:
            hs = torch.empty((L, HC_DIM), dtype=torch.bfloat16, device=eng.device)
        if cap_taps:
            taps_buf = torch.empty((L, 5, 2048), dtype=torch.float32, device=eng.device)
        stages = getattr(eng, '_short_stage_bufs', None)
        if stages is None or len(stages) < 48:
            stages = [torch.empty(eng._stage_t.numel(), dtype=torch.uint8, pin_memory=True)
                      for _ in range(48)]
            eng._short_stage_bufs = stages
        g_nolm = getattr(eng, 'graph_nolm', None)
        g_full = eng.graph
        for i, tid in enumerate(ids):
            eng.pre_step_into(int(tid), stages[i])
            if cap_taps:
                # eager _forward_ops is bit-identical to the replay graph and exposes the
                # five target tap reads through eng.decode_taps for DFlash context capture.
                eng._forward_ops(skip_lm=(i < L - 1))
            elif g_full is not None:
                g = g_nolm if (i < L - 1 and g_nolm is not None) else g_full
                g.replay()
            else:
                eng._forward_ops(skip_lm=(i < L - 1))
            if cap_h:
                hs[i].copy_(eng.h)
            if cap_taps:
                taps_buf[i].copy_(eng.decode_taps)
        torch.cuda.synchronize()
        if cap_h:
            eng.last_h_stack = hs
        if cap_taps:
            eng.last_dflash_taps = taps_buf
            eng.last_dflash_taps_pos0 = base_pos
        return eng.logits
    cs = int(chunk_size)
    ctx = _PrefillCtx(eng, ids, cs, long_ctx=_long_ctx or L > 8192)
    ctx.base_pos = base_pos
    dev = ctx.dev
    offl = getattr(eng, 'offload', None)
    hrt = getattr(eng, 'head_alias_rt', None) if offl is None else None
    if offl is not None:
        offl.prefill_begin()
    elif hrt is not None:
        hrt.prefill_begin()
    id_t = torch.tensor(ids, dtype=torch.long, device=dev)
    mm = getattr(eng, '_mm_pending', None)
    if offl is not None:
        emb = offl.prefill_embed_ids(id_t)
    elif hrt is not None:
        emb = hrt.prefill_embed_ids(id_t)
    else:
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
    ctx.attn_out = torch.empty((min(L, 2048), HIDDEN), dtype=torch.float32, device=dev)
    cap_taps = bool(getattr(eng, 'capture_dflash_taps', False))
    nvalid_taps = min(L, 2048)
    if cap_taps:
        tap_cpu = torch.empty((nvalid_taps, 5, HIDDEN), dtype=torch.float32, pin_memory=True)
        tap_row0 = L - nvalid_taps
        eng.dflash_taps_prefill = tap_cpu
    pending_mlp = False
    for li_lay, lay in enumerate(eng.layers):
        if offl is not None:
            offl.prefill_prefetch(li_lay + 1)
        lay['_attn_hc_pre'] = ctx.hc_prepare(lay['attn_hc'])
        lay['_mlp_hc_pre'] = ctx.hc_prepare(lay['mlp_hc'])
        if lay['has_ple']:
            if pending_mlp:
                ctx.extg.prefill_inject_add(h, mixed_all, inj_all, L)
                pending_mlp = False
            ple_wkey = lay['ple_key'].float().contiguous()
            ple_wval = lay['ple_val'].float().contiguous()
            ple_convw = lay['ple_conv'].float()
            # fixed internal PLE chunk so prefill chunk_size does not change GEMM tiling
            # or numerics (chunk256/chunk512 equivalence).
            ple_cs = 512
            for c0 in range(0, L, ple_cs):
                c1 = min(L, c0 + ple_cs)
                rc = engram_rows[c0 * 16:c1 * 16]
                ctx.ple_chunk(lay, h[c0:c1], rc, ple_wkey, ple_wval, ple_convw)
            del ple_wkey, ple_wval, ple_convw
            engram_rows = None
        if pending_mlp:
            ctx.gated_residual_into(h, lay['_attn_hc_pre'], mixed_all, inj_all, True,
                                    add_out=mixed_all, add_inj=inj_all)
            pending_mlp = False
        else:
            ctx.gated_residual_into(h, lay['_attn_hc_pre'], mixed_all, inj_all, True)
        if cap_taps and ((li_lay - 1) in TAP_LAYERS):
            ti = TAP_NEXT[li_lay]
            tap_cpu[:, ti, :].copy_(mixed_all[tap_row0:L].detach().to('cpu', dtype=torch.float32))
        if (getattr(eng, 'capture_dspine_state', False)
                and int(lay.get('L', -1)) in eng._dspine_gdn_lids):
            gx = mixed_all[max(0, L - 3):L].detach().to(torch.bfloat16).contiguous()
            if gx.shape[0] < 3:
                pad = torch.zeros((3 - gx.shape[0], HIDDEN), dtype=torch.bfloat16, device=gx.device)
                gx = torch.cat((pad, gx), dim=0)
            eng._dspine_gdn_cap[int(lay['L'])] = gx.cpu()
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
            import os as _os_sc
            sc = min(L, int(_os_sc.environ.get('WELQ_PF_ATTN_SC', '2048')))
            for c0 in range(0, L, sc):
                c1 = min(L, c0 + sc)
                ctx.gdn_chunk(lay, h[c0:c1], c0, c1 - c0, U_qkv, U_z, U_o, conv_w,
                              mixed_all[c0:c1], inj_all[c0:c1])
                ctx.gated_residual_into(h[c0:c1], lay['_mlp_hc_pre'], mixed_all[c0:c1],
                                        inj_all[c0:c1], True, add_out=ctx.attn_out[:c1 - c0],
                                        add_inj=inj_all[c0:c1])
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
            import os as _os_sc
            sc = min(L, int(_os_sc.environ.get('WELQ_PF_ATTN_SC', '2048')))
            for c0 in range(0, L, sc):
                c1 = min(L, c0 + sc)
                ctx.qsa_chunk(lay, h[c0:c1], base_pos + c0, c1 - c0, U_q, U_k, U_v, U_o, Widx,
                              mixed_all[c0:c1], inj_all[c0:c1])
                ctx.gated_residual_into(h[c0:c1], lay['_mlp_hc_pre'], mixed_all[c0:c1],
                                        inj_all[c0:c1], True, add_out=ctx.attn_out[:c1 - c0],
                                        add_inj=inj_all[c0:c1])
            del U_o, U_q, U_k, U_v, Widx
        # MLP stage (MLP HC was fused per attention chunk above), then shared + MoE
        if offl is not None:
            offl.prefill_activate(li_lay, lay)
        ctx.mlp_stage(lay, mixed_all, inj_all, h, cs)
        if offl is not None:
            offl.prefill_release(li_lay, lay)
            ctx._ws.clear()
            ctx._slab_bufs.clear()
        pending_mlp = True
        if 2048 < L <= 8192:
            torch.cuda.empty_cache()
        for k in ('_attn_hc_pre', '_mlp_hc_pre'):
            lay.pop(k, None)
    if pending_mlp:
        ctx.extg.prefill_inject_add(h, mixed_all, inj_all, L)
        pending_mlp = False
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
    if cap_taps:
        eng.last_dflash_taps = tap_cpu
        eng.last_dflash_taps_pos0 = base_pos + tap_row0
    # final mixer on the last token only
    fpre = ctx.hc_prepare(eng.fixed)
    final_mixed, _ = ctx.gated_residual(h[-1:].contiguous(), fpre, False)
    if getattr(eng, 'capture_dspine_state', False):
        eng._dspine_h_prev = final_mixed[0].detach().to(torch.bfloat16).clone()
        eng._dspine_prompt_len = int(base_pos + L)
    lm_xrot = _had_last(final_mixed, 2048)[0]
    eng.lm_xrot.copy_(lm_xrot)
    eng.h.copy_(h[-1])
    # Release full-prompt activations and slab scratch before head staging.
    ctx._ws.clear(); ctx._slab_bufs.clear()
    ctx.moe_w_pair = torch.empty(0, dtype=torch.bfloat16, device=eng.device)
    del h, mixed_all
    if offl is not None:
        offl.prefill_lmhead(eng.lm_xrot)
    elif hrt is not None:
        hrt.prefill_lmhead(eng.lm_xrot)
    else:
        eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, eng.lm_xrot, eng.logits, eng.V, 1024,
                                 eng.argmax_pv, eng.argmax_pi)
    eng.ext.argmax_warps_fin(eng.argmax_pv, eng.argmax_pi, 8192, eng.argmax_out)
    eng.pos.fill_(base_pos + L); eng.kv_len.fill_(base_pos + L)
    eng.hist.extend(ids)
    torch.cuda.synchronize()
    if offl is not None:
        offl.prefill_end()
    elif hrt is not None:
        hrt.prefill_end()
        for _a in ('_w_scratch', '_w_scratch_lo'):
            if hasattr(eng, _a):
                delattr(eng, _a)
    return eng.logits
