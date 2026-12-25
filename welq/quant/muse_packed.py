"""Packed WELQ Col256 Muse-Glimmer checkpoint helpers (zero-pickle safetensors).

Provides exact GPU decode of packed integer/fractional TB_circ matrices to BF16 and a
strict checkpoint loader used by the reference FP32 evaluator and draft packer.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np
import torch

from welq.io.checkpoint import load_struct_safetensors
from welq.models.muse_glimmer import PROJ_KEYS, NORM_KEYS
from welq.codebooks.col256 import packed_to_words_frac, words_to_packed_frac, words_to_packed
from welq.quant.moe_quant import decode_U_batch, deterministic_signs, choose_blk

_CODECS = {}
_ROOT = Path(__file__).resolve().parents[2]


def _codec(bpw, L, n_lut, device, build_dir=None):
    from welq.quant.codec import Col256Codec
    bd = str(build_dir or os.environ.get('WELQ_VITERBI_BUILD_DIR',
                                        str(_ROOT / '.welq_build' / 'viterbi_col256')))
    key = (round(float(bpw), 2), int(L), int(n_lut), str(device), bd)
    if key not in _CODECS:
        _CODECS[key] = Col256Codec(bpw, int(L), n_lut=int(n_lut), device=str(device),
                                   build_dir=bd, tb_mode=2)
    return _CODECS[key]


def _packed_words_np(packed, nt, N, k, k2):
    if k2 > 0:
        return packed_to_words_frac(packed.astype(np.uint16), nt, N, k, k2)
    # vectorized integer unpack (same as exp118 packed118.packed_to_words_np)
    P = np.asarray(packed, dtype=np.uint32).reshape(nt, N // 8, 32, k)
    BP = 4 * k; mask = (1 << BP) - 1
    out_seg = np.empty((nt, N // 8, 32, 8), dtype=np.uint64)
    for c in range(8):
        bit = c * BP; wi = bit // 32; off = bit % 32
        val = P[..., wi].astype(np.uint64) >> np.uint64(off)
        if off > 0 and wi + 1 < k:
            val |= P[..., wi + 1].astype(np.uint64) << np.uint64(32 - off)
        out_seg[..., c] = val & np.uint64(mask)
    segs = out_seg.transpose(0, 1, 3, 2).reshape(nt, N, 32)
    words = np.zeros((nt, N, 2 * k), dtype=np.uint64)
    for lane in range(32):
        seg = segs[:, :, lane]
        bit = lane * BP; wi = bit // 64; off = bit % 64
        words[:, :, wi] |= (seg << np.uint64(off)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        if off + BP > 64:
            words[:, :, wi + 1] |= seg >> np.uint64(64 - off)
    return words


@torch.no_grad()
def decode_welq_matrix_bf16(mat, device='cuda:0', build_dir=None, out_dtype=torch.bfloat16):
    """Decode one WELQ Col256 matrix metadata dict to row-major [M,N] BF16."""
    M = int(mat['M']); N = int(mat['N']); k = int(mat['k']); k2 = int(mat.get('k_alt', 0) or 0)
    L = int(mat['L']); nl = int(mat['n_lut']); bpw = float(mat.get('bpw', k / 2.0 if k2 == 0 else (k + k2) / 2.0))
    tb = int(mat.get('tb_mode', 2)); nt = M // 256
    packed = mat['packed']
    if torch.is_tensor(packed):
        packed = packed.detach().cpu().numpy()
    if k2 > 0:
        words = packed_to_words_frac(packed.astype(np.uint16), nt, N, k, k2)
    else:
        words = _packed_words_np(packed, nt, N, k, k2)
    NW = words.shape[-1]
    wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device)
    if wflat.dtype != torch.int64:
        wflat = wflat.to(torch.int64)
    codec = _codec(bpw, L, nl, device, build_dir)
    P = codec.decode_words(wflat, tb_mode=tb)
    delta = float(mat['Delta'].float().reshape(-1)[0]) if torch.is_tensor(mat['Delta']) else float(mat['Delta'])
    su = mat['su'].float().reshape(1, -1).to(device)
    sv = mat['sv'].float().reshape(1, -1).to(device)
    V = P.reshape(1, nt, N, 256).permute(0, 4, 2, 3).reshape(1, M, N) if False else None
    # P is [nt*N, 256] where row index = tr*N + col; tile values dims 256 -> [nt, N, 256]
    V = P.reshape(nt, N, 256).permute(0, 2, 1).reshape(1, M, N) * delta
    ctx = dict(blk=choose_blk(N), blk_out=128,
               din=deterministic_signs(N, device=device),
               dout=deterministic_signs(M, device=device), sv=sv)
    W = decode_U_batch(V, su, ctx).to(out_dtype)
    del P, V, wflat, words
    return W[0].contiguous()


@torch.no_grad()
def decode_welq_matrix_bf16_chunked(mat, device='cuda:0', build_dir=None,
                                    out_dtype=torch.bfloat16, tile_chunk: int = 2):
    """Memory-bounded exact decode of an integer WELQ Col256 matrix (k2==0).

    Decodes groups of 256-row tiles (packed is tile-major), applying row/column
    transforms per chunk so decode peak scales with tile_chunk instead of full M.
    Bit-identical to decode_welq_matrix_bf16.
    """
    from welq.quant.moe_quant import had_rows_block, had_cols_block
    M = int(mat['M']); N = int(mat['N']); k = int(mat['k']); k2 = int(mat.get('k_alt', 0) or 0)
    assert k2 == 0, 'chunked decoder supports integer rates only'
    L = int(mat['L']); nl = int(mat['n_lut']); bpw = float(mat.get('bpw', k / 2.0))
    tb = int(mat.get('tb_mode', 2)); nt = M // 256
    packed = mat['packed']
    if torch.is_tensor(packed):
        packed = packed.detach().cpu().numpy()
    packed = np.asarray(packed, dtype=np.uint32).reshape(nt, N // 8, 32, k)
    delta = float(mat['Delta'].float().reshape(-1)[0]) if torch.is_tensor(mat['Delta']) else float(mat['Delta'])
    su = mat['su'].float().reshape(-1).to(device)
    sv = mat['sv'].float().reshape(1, -1).to(device)
    dout = deterministic_signs(M, 42, device=device).float()
    din = deterministic_signs(N, 42, device=device).float()
    blk = choose_blk(N); blk_out = 128
    codec = _codec(bpw, L, nl, device, build_dir)
    out = torch.empty((M, N), dtype=out_dtype, device=device)
    NW = 2 * k
    for t0 in range(0, nt, int(tile_chunk)):
        t1 = min(nt, t0 + int(tile_chunk)); ntc = t1 - t0
        words = _packed_words_np(packed[t0:t1], ntc, N, k, 0)
        wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device)
        if wflat.dtype != torch.int64:
            wflat = wflat.to(torch.int64)
        P = codec.decode_words(wflat, tb_mode=tb)
        V = (P.reshape(ntc, N, 256).permute(0, 2, 1).reshape(1, ntc * 256, N) * delta)
        y = V * su[t0 * 256:t1 * 256].reshape(1, ntc * 256)[:, :, None]
        y = had_rows_block(y, blk_out)
        y = y * dout[t0 * 256:t1 * 256][None, :, None] * sv[:, None, :]
        y = had_cols_block(y, blk)
        y = y * din[None, None, :]
        out[t0 * 256:t1 * 256].copy_(y[0].to(out_dtype))
        del words, wflat, P, V, y
        torch.cuda.empty_cache() if str(device).startswith('cuda') else None
    return out


@torch.no_grad()
def decode_welq_mat_padded(mat, device='cuda:0', build_dir=None, out_dtype=torch.bfloat16):
    """Decode matrix whose stored M may be padded above mat['active_M']."""
    W = decode_welq_matrix_bf16(mat, device=device, build_dir=build_dir, out_dtype=out_dtype)
    am = int(mat.get('active_M', mat['M']))
    return W[:am].contiguous()


@torch.no_grad()
def dequantize_layer(ld, device='cuda:0', build_dir=None):
    out = {}
    for k in NORM_KEYS:
        out[k] = ld['norms'][k].to(device, dtype=torch.bfloat16).contiguous()
    for name in PROJ_KEYS:
        e = ld['matrices'][name]
        out[name] = decode_welq_matrix_bf16(e, device=device, build_dir=build_dir)
    return out



@torch.no_grad()
def build_direct_pair_table(n_lut: int = 1024):
    """Build [16384] uint32 half2 direct pair table for 14-bit Wd codebook (2.0/2.5/3.0)."""
    import numpy as np
    from welq.codebooks.col256 import build_lut
    mag = build_lut(int(n_lut)).view(np.uint16).copy()
    logn = int(round(math.log2(int(n_lut))))
    ex = logn - 7
    Wv = np.arange(16384, dtype=np.uint64)
    h = (Wv * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
    h = h ^ (h >> np.uint64(16))
    b0 = (h >> np.uint64(24)) & np.uint64(0xFF)
    b1 = (h >> np.uint64(16)) & np.uint64(0xFF)
    if ex == 0:
        m0 = (b0 & np.uint64(127)).astype(np.int64)
        m1 = (b1 & np.uint64(127)).astype(np.int64)
    else:
        exm = np.uint64((1 << ex) - 1)
        e0 = (h >> np.uint64(16 - ex)) & exm
        e1 = (h >> np.uint64(16 - 2 * ex)) & exm
        m0 = (((b0 & np.uint64(127)) << np.uint64(ex)) | e0).astype(np.int64)
        m1 = (((b1 & np.uint64(127)) << np.uint64(ex)) | e1).astype(np.int64)
    s0 = (((b0 >> np.uint64(7)) & np.uint64(1)).astype(np.uint32)) << np.uint32(15)
    s1 = (((b1 >> np.uint64(7)) & np.uint64(1)).astype(np.uint32)) << np.uint32(15)
    v0 = mag[m0].astype(np.uint32) ^ s0
    v1 = mag[m1].astype(np.uint32) ^ s1
    return torch.from_numpy((v0 | (v1 << np.uint32(16))).astype(np.uint32))

__all__ = ['decode_welq_matrix_bf16', 'decode_welq_matrix_bf16_chunked', 'decode_welq_mat_padded', 'dequantize_layer', 'build_direct_pair_table']


@torch.no_grad()
def quantize_welq_direct(W, bpw=4.0, n_lut=1024, L=None, mult=1.04, build_dir=None,
                         device='cuda:0', pad_m=True):
    """Solver-free WELQ Col256 encoder (used for the 4.0-bpw DFlash-2 assistant pack).

    Applies the standard deterministic sign/block-WHT(512)/row-WHT128 transform, two-sided
    Sinkhorn scales, Delta search, native HIP Viterbi encode with su^2 weights, exact pack and
    full decode-vs-grid bit_error verification. Pads active M to a multiple of 256.
    """
    from welq.quant.codec import Col256Codec
    from welq.quant.moe_quant import (had_cols_block, had_rows_block, deterministic_signs,
                                      decode_U_batch, choose_blk, CRMS, PROD8)
    from welq.codebooks.col256 import words_to_packed, words_to_packed_frac, packed_to_words_frac
    dev = torch.device(device)
    W0 = W.float()
    active_M, N = W0.shape
    M = ((active_M + 255) // 256) * 256 if pad_m else active_M
    if M != active_M:
        Wp = torch.zeros((M, N), dtype=torch.float32, device=W0.device)
        Wp[:active_M].copy_(W0)
        Wf = Wp.to(dev)
    else:
        Wf = W0.to(dev)
    assert M % 256 == 0
    blk = choose_blk(N); blk_out = 128
    assert M % blk_out == 0
    codec = _codec(bpw, L, n_lut, device, build_dir)
    nt = M // 256
    din = deterministic_signs(N, seed=42, device=dev)
    dout = deterministic_signs(M, seed=42, device=dev)
    y = Wf * dout[:, None] * din[None, :]
    y = had_cols_block(y.unsqueeze(0), blk)[0]
    y = had_rows_block(y.unsqueeze(0), blk_out)[0]
    W_rot0 = y
    su0 = (W_rot0.square().mean(-1).sqrt() / CRMS).clamp_min(1e-6).half().float()
    U1 = W_rot0 / su0[:, None]
    sv = (U1.square().mean(0).sqrt() / CRMS).clamp_min(1e-4).half().float()
    U2 = U1 / sv[None, :]
    su2 = (U2.square().mean(-1).sqrt() / CRMS).clamp_min(1e-6)
    su = (su0 * su2).half().float()
    W_rot = W_rot0 / sv[None, :]
    su_eff = (su * CRMS * PROD8 * mult).half().float()
    # zero-padded rows have W_rot=0 and tiny scales; keep a finite positive scale so
    # U=0/scale stays 0 (NaN would corrupt the shared 256-row trellis tile)
    su_eff = torch.where(su_eff > 0, su_eff, torch.ones_like(su_eff))
    U = W_rot / su_eff[:, None]
    # Delta search on column subsample
    stride = 32 if N >= 1024 else 16
    cols = torch.arange(0, N, stride, device=dev)
    C = len(cols)
    sub = U[:, cols]
    best = None
    for Dc in (0.55, 0.70, 0.85, 1.0, 1.10, 1.20, 1.30, 1.40, 1.50):
        Xt = (sub / Dc).reshape(nt, 256, C).permute(2, 0, 1).reshape(-1, 256).contiguous()
        P, _ = codec.encode_points(Xt, None)
        P = P.reshape(C, nt, 256).permute(1, 2, 0).reshape(M, C) * Dc
        mse = float((sub - P).square().mean())
        if best is None or mse < best[0]:
            best = (mse, Dc)
        del Xt, P
    Delta = float(best[1])
    V = torch.empty((M, N), dtype=torch.float32, device=dev)
    words = torch.empty((nt, N, 2 * codec.k), dtype=torch.int64, device=dev)
    Bcol = max(1, min(64, int(2.5e8 // max(nt * 256 * 4, 1))))
    weights = su_eff.square().reshape(nt, 256)
    words_all = []
    for c0 in range(0, N, Bcol):
        c1 = min(N, c0 + Bcol); Bc = c1 - c0
        Y = U[:, c0:c1]
        Xt = (Y / Delta).reshape(nt, 256, Bc).permute(2, 0, 1).reshape(-1, 256).contiguous()
        Wt = weights.unsqueeze(0).expand(Bc, nt, 256).reshape(-1, 256).contiguous()
        P, w = codec.encode_points(Xt, Wt)
        Pgrid = (P * Delta).reshape(Bc, nt, 256).permute(1, 2, 0).reshape(M, Bc)
        Pdec = codec.decode_words(w).reshape(Bc, nt, 256).permute(1, 2, 0).reshape(M, Bc)
        biterr = float((Pdec * Delta - Pgrid).abs().max())
        assert biterr == 0.0, biterr
        V[:, c0:c1] = Pdec * Delta
        words_all.append(w.reshape(Bc, nt, 2 * codec.k).permute(1, 0, 2))
        del Xt, Wt, P, w, Pgrid, Pdec
    words = torch.cat(words_all, dim=1).contiguous()  # [nt,N,NW]
    W_hat = decode_U_batch(V.unsqueeze(0), su_eff.unsqueeze(0),
                           dict(blk=blk, blk_out=blk_out, din=din, dout=dout,
                                sv=sv.unsqueeze(0)))[0].to(torch.bfloat16).cpu()
    W_hat = W_hat[:active_M].contiguous()
    wnp = words.cpu().numpy().astype(np.uint64)
    if getattr(codec, 'k1', 0) > 0:
        packed = words_to_packed_frac(wnp, nt, N, codec.k0, codec.k1).reshape(1, nt, N // 8, 32, codec.c['lane_words'])
        packed = torch.from_numpy(np.ascontiguousarray(packed))
    else:
        packed = words_to_packed(wnp, nt, N, codec.k).reshape(1, nt, N // 8, 32, codec.k)
        packed = torch.from_numpy(np.ascontiguousarray(packed))
    delta = torch.tensor([Delta], dtype=torch.float32)
    # store su/sv in [1,M]/[1,N]
    su_save = su_eff.unsqueeze(0).half().cpu()
    sv_save = sv.unsqueeze(0).half().cpu()
    # NOTE: stored su is su_eff (already includes CRMS*PROD8*mult); decode uses su*Delta directly
    stored_bytes = int(packed.numel() * packed.element_size() + su_save.numel() * 2 + sv_save.numel() * 2 + 4)
    Wref = Wf[:active_M]
    rms = float(((W_hat.float().to(dev) - Wref).square().mean().sqrt() /
                 Wref.square().mean().sqrt().clamp_min(1e-12)).item())
    maxd = float((W_hat.float().to(dev) - Wref).abs().max().item())
    out = dict(kind='welq', packed=packed.cpu().contiguous(), su=su_save, sv=sv_save,
               Delta=delta, M=int(M), N=int(N), active_M=int(active_M),
               k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L), n_lut=int(codec.n_lut),
               bpw=float(bpw), tb_mode=2, v2=True, bit_error=0.0, rms=rms, maxd=maxd,
               stored_bytes=stored_bytes)
    del Wf, y, W_rot0, U1, U2, W_rot, U, V, W_hat, words
    return out
