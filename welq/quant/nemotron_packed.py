"""Packed WELQ-Nemotron checkpoint decoding (zero-pickle safetensors).

Decodes INT8 row-symmetric spine/shared matrices and WELQ Col128 T=64 routed-expert
matrices to BF16 canonical layer weight dicts for the pure-PyTorch reference evaluator.
"""
from __future__ import annotations
import os, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from welq.codebooks.col128 import Col128Codec, packed_to_words_col128, words_to_packed_col128
from welq.quant.col128_quant import decode_U_batch, deterministic_signs
from welq.models.nemotron_h import (N_EXPERTS, MOE_INTER, HIDDEN, MAMBA_DIM, IN_PROJ_OUT,
                                    DT_ROWS, LAYER_TYPES)

ROOT = Path(__file__).resolve().parents[2]
_CODECS = {}


def get_codec(bpw, L, n_lut, device='cuda:0', build_dir=None):
    key = (round(float(bpw), 2), int(L), int(n_lut), str(device), str(build_dir))
    if key not in _CODECS:
        _CODECS[key] = Col128Codec(float(bpw), int(L), n_lut=int(n_lut), device=str(device),
                                   build_dir=build_dir, tb_mode=2)
    return _CODECS[key]


def decode_int8(q, scale, device='cuda:0', dtype=torch.bfloat16):
    return (q.to(device).float() * scale.to(device, dtype=torch.float32)[:, None]).to(dtype)


@torch.no_grad()
def decode_welq_col128(packed, su, sv, Delta, meta, device='cuda:0', build_dir=None,
                       out_dtype=torch.bfloat16):
    M, N = int(meta['M']), int(meta['N'])
    k, k2, L = int(meta['k']), int(meta.get('k_alt', 0) or 0), int(meta['L'])
    n_lut = int(meta['n_lut']); bpw = float(meta['bpw'])
    blk = int(meta.get('blk', 128)); blk_out = int(meta.get('blk_out', 128))
    nt = M // 128
    pk = packed.cpu().numpy() if torch.is_tensor(packed) else np.asarray(packed)
    pk5 = pk[None] if pk.ndim == 4 else pk
    words = packed_to_words_col128(pk5.astype(np.uint16), nt, N, k, k2)
    NW = words.shape[-1]
    wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device, dtype=torch.int64)
    codec = get_codec(bpw, L, n_lut, device, build_dir)
    P = codec.decode_words(wflat, tb_mode=2)
    delta = float(Delta.reshape(-1)[0]) if torch.is_tensor(Delta) else float(Delta)
    V = P.reshape(nt, N, 128).permute(0, 2, 1).reshape(1, M, N) * delta
    suf = su.to(device, dtype=torch.float32).reshape(1, M)
    svf = sv.to(device, dtype=torch.float32).reshape(1, N)
    ctx = dict(blk=blk, blk_out=blk_out,
               din=deterministic_signs(N, 42, device=device),
               dout=deterministic_signs(M, 42, device=device), sv=svf)
    W = decode_U_batch(V, suf, ctx).to(out_dtype)
    del P, V, wflat
    return W[0].contiguous()


def _decode_spine(ld, name, device='cuda:0', dtype=torch.bfloat16, build_dir=None):
    if 'int8' in ld and name in ld['int8']:
        ent = ld['int8'][name]
        return decode_int8(ent['q'], ent['scale'], device, dtype=dtype)
    if 'int6' in ld and name in ld['int6']:
        ent = ld['int6'][name]
        return unpack_int6_rows(ent['payload'], ent['scale']).to(device, dtype=dtype)
    spc = ld.get('welq_spine')
    if spc and name in spc:
        ent = spc[name]
        pk = ent['packed']
        M = int(pk.shape[0]) * 128; N = int(pk.shape[1]) * 8
        meta = dict(M=M, N=N, k=int(ent['k']), k_alt=int(ent.get('k_alt', 0) or 0),
                    L=int(ent.get('L', 8)), n_lut=int(ent.get('n_lut', 1024)),
                    bpw=float(ent.get('bpw', ent.get('rate', 4.0))),
                    blk=int(ent.get('blk', 128)), blk_out=int(ent.get('blk_out', 128)))
        return decode_welq_col128(pk, ent['su'], ent['sv'], ent['Delta'], meta, device,
                                  build_dir, out_dtype=dtype)
    raise KeyError(('spine', name, sorted(ld.keys())))


@torch.no_grad()
def dequantize_layer(ld, L, cfg, device='cuda:0', build_dir=None):
    typ = cfg.layer_types[L] if cfg is not None and hasattr(cfg, 'layer_types') else LAYER_TYPES[L]
    fixed = ld['fixed']
    w = {'block_norm': fixed['norm'].to(device, dtype=torch.bfloat16).contiguous()}
    if typ == 'mamba':
        w['in_proj_q'] = _decode_spine(ld, 'in_proj_q', device, build_dir=build_dir)
        w['in_proj_dt'] = fixed['in_proj_dt'].to(device, dtype=torch.bfloat16).contiguous()
        w['conv1d_w'] = fixed['conv1d_w'].to(device, dtype=torch.bfloat16).contiguous()
        w['conv1d_b'] = fixed['conv1d_b'].to(device, dtype=torch.bfloat16).contiguous()
        w['dt_bias'] = fixed['dt_bias'].to(device, dtype=torch.bfloat16).contiguous()
        w['A_log'] = fixed['A_log'].to(device, dtype=torch.bfloat16).contiguous()
        w['D'] = fixed['D'].to(device, dtype=torch.bfloat16).contiguous()
        w['mixer_norm'] = fixed['mixer_norm'].to(device, dtype=torch.bfloat16).contiguous()
        w['out_proj'] = _decode_spine(ld, 'out_proj', device, build_dir=build_dir)
    elif typ == 'attention':
        for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            w[k] = _decode_spine(ld, k, device, build_dir=build_dir)
    elif typ == 'moe':
        w['gate_w'] = fixed['gate_w'].to(device, dtype=torch.bfloat16).contiguous()
        w['gate_b'] = fixed['gate_b'].to(device, dtype=torch.float32).contiguous()
        w['shared_up'] = _decode_spine(ld, 'shared_up', device, build_dir=build_dir)
        w['shared_down'] = _decode_spine(ld, 'shared_down', device, build_dir=build_dir)
        up = [None] * N_EXPERTS; dn = [None] * N_EXPERTS
        for e in range(N_EXPERTS):
            eu = ld['welq']['expert_up'][str(e)]
            ed = ld['welq']['expert_down'][str(e)]
            mu = dict(M=1920, N=HIDDEN, k=meta_k(eu, 'up', L, e), L=meta_L(eu, 'up', L, e),
                      k_alt=meta_ka(eu, 'up', L, e), n_lut=1024,
                      bpw=meta_bpw(eu, 'up', L, e), blk=meta_blk(eu, 'up', L, e),
                      blk_out=meta_blk_out(eu, 'up', L, e))
            md = dict(M=HIDDEN, N=1920, k=meta_k(ed, 'down', L, e), L=meta_L(ed, 'down', L, e),
                      k_alt=meta_ka(ed, 'down', L, e), n_lut=1024,
                      bpw=meta_bpw(ed, 'down', L, e), blk=meta_blk(ed, 'down', L, e),
                      blk_out=meta_blk_out(ed, 'down', L, e))
            Wu = decode_welq_col128(eu['packed'], eu['su'], eu['sv'], eu['Delta'], mu, device, build_dir)
            Wd = decode_welq_col128(ed['packed'], ed['su'], ed['sv'], ed['Delta'], md, device, build_dir)
            up[e] = Wu[:MOE_INTER].contiguous()
            dn[e] = Wd[:, :MOE_INTER].contiguous()
            del Wu, Wd
        w['expert_up'] = up; w['expert_down'] = dn
    else:
        raise ValueError(typ)
    return w


# global metadata table populated from welq_config.json by evaluator
_LAYER_META = {}


def set_layer_meta(welq_config):
    global _LAYER_META
    _LAYER_META = welq_config.get('expert_meta', {})


def _mget(e, direction, L, eid):
    return _LAYER_META[str(L)][str(eid)][direction]


def meta_k(t, direction, L, e): return int(_mget(e, direction, L, e)['k'])
def meta_ka(t, direction, L, e): return int(_mget(e, direction, L, e).get('k_alt', 0) or 0)
def meta_L(t, direction, L, e): return int(_mget(e, direction, L, e)['L'])
def meta_bpw(t, direction, L, e): return float(_mget(e, direction, L, e)['bpw'])
def meta_blk(t, direction, L, e): return int(_mget(e, direction, L, e).get('blk', 128))
def meta_blk_out(t, direction, L, e): return int(_mget(e, direction, L, e).get('blk_out', 128))


# ---------------- INT5 lm_head (row-symmetric, 5-bit) ----------------
def pack_int5_rows(W, chunk=2048):
    """W [V,H] (H%8==0) -> payload uint8 [V,H*5//8], scale fp16 [V], deq bf16 [V,H]."""
    V, H = W.shape
    assert H % 8 == 0 and (H * 5) % 8 == 0
    ngrp = H // 8; rb = ngrp * 5
    payload = torch.empty((V, rb), dtype=torch.uint8)
    scales = torch.empty((V,), dtype=torch.float16)
    deq = torch.empty((V, H), dtype=torch.bfloat16)
    shifts = torch.arange(8, dtype=torch.int64) * 5
    byte_shifts = torch.arange(5, dtype=torch.int64) * 8
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        Wc = W[r0:r1].float()
        amax = Wc.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        sc = (amax / 15.0).half()
        q = torch.round(Wc / sc.float().clamp_min(1e-12)).clamp(-15, 15).to(torch.int64)
        qu = (q & 0x1F).reshape(r1 - r0, ngrp, 8)
        g = (qu * (1 << shifts)).sum(dim=-1)              # [n,ngrp] < 2^40
        by = ((g.unsqueeze(-1) >> byte_shifts) & 0xFF).to(torch.uint8).reshape(r1 - r0, rb)
        payload[r0:r1] = by
        scales[r0:r1] = sc.squeeze(1).cpu()
        deq[r0:r1] = (q.float() * sc.float()).to(torch.bfloat16)
    return payload, scales, deq


def unpack_int5_rows(payload, scales, chunk=4096):
    V, rb = payload.shape
    assert rb % 5 == 0
    ngrp = rb // 5; H = ngrp * 8
    deq = torch.empty((V, H), dtype=torch.bfloat16)
    byte_shifts = torch.arange(5, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 5
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 5)
        g = (p * (1 << byte_shifts)).sum(dim=-1)          # [n,ngrp]
        vals = ((g.unsqueeze(-1) >> val_shifts) & 0x1F).reshape(r1 - r0, H)
        vals = torch.where(vals >= 16, vals - 32, vals)
        sc = scales[r0:r1].float()[:, None]
        deq[r0:r1] = (vals.float() * sc).to(torch.bfloat16)
    return deq


def unpack_int5_rows_fp32(payload, scales, chunk=4096):
    """Exact float32 dequant q*scale (for FP32 reference parity)."""
    V, rb = payload.shape
    ngrp = rb // 5; H = ngrp * 8
    deq = torch.empty((V, H), dtype=torch.float32)
    byte_shifts = torch.arange(5, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 5
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 5)
        g = (p * (1 << byte_shifts)).sum(dim=-1)
        vals = ((g.unsqueeze(-1) >> val_shifts) & 0x1F).reshape(r1 - r0, H)
        vals = torch.where(vals >= 16, vals - 32, vals)
        deq[r0:r1] = vals.float() * scales[r0:r1].float()[:, None]
    return deq

# ---------------- INT6 lm_head (row-symmetric, 6-bit) ----------------
def pack_int6_rows(W, chunk=2048):
    """W [V,H] (H%8==0) -> payload uint8 [V,H*6//8], scale fp16 [V], deq bf16 [V,H]."""
    V, H = W.shape
    assert H % 8 == 0 and (H * 6) % 8 == 0
    ngrp = H // 8; rb = ngrp * 6
    payload = torch.empty((V, rb), dtype=torch.uint8)
    scales = torch.empty((V,), dtype=torch.float16)
    deq = torch.empty((V, H), dtype=torch.bfloat16)
    shifts = torch.arange(8, dtype=torch.int64) * 6
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        Wc = W[r0:r1].float()
        amax = Wc.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        sc = (amax / 31.0).half()
        q = torch.round(Wc / sc.float().clamp_min(1e-12)).clamp(-31, 31).to(torch.int64)
        qu = (q & 0x3F).reshape(r1 - r0, ngrp, 8)
        g = (qu * (1 << shifts)).sum(dim=-1)              # [n,ngrp] < 2^48
        by = ((g.unsqueeze(-1) >> byte_shifts) & 0xFF).to(torch.uint8).reshape(r1 - r0, rb)
        payload[r0:r1] = by
        scales[r0:r1] = sc.squeeze(1).cpu()
        deq[r0:r1] = (q.float() * sc.float()).to(torch.bfloat16)
    return payload, scales, deq


def unpack_int6_rows(payload, scales, chunk=4096):
    V, rb = payload.shape
    assert rb % 6 == 0
    ngrp = rb // 6; H = ngrp * 8
    deq = torch.empty((V, H), dtype=torch.bfloat16)
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 6
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 6)
        g = (p * (1 << byte_shifts)).sum(dim=-1)
        vals = ((g.unsqueeze(-1) >> val_shifts) & 0x3F).reshape(r1 - r0, H)
        vals = torch.where(vals >= 32, vals - 64, vals)
        sc = scales[r0:r1].float()[:, None]
        deq[r0:r1] = (vals.float() * sc).to(torch.bfloat16)
    return deq


def unpack_int6_rows_fp32(payload, scales, chunk=4096):
    V, rb = payload.shape
    ngrp = rb // 6; H = ngrp * 8
    deq = torch.empty((V, H), dtype=torch.float32)
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 6
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 6)
        g = (p * (1 << byte_shifts)).sum(dim=-1)
        vals = ((g.unsqueeze(-1) >> val_shifts) & 0x3F).reshape(r1 - r0, H)
        vals = torch.where(vals >= 32, vals - 64, vals)
        deq[r0:r1] = vals.float() * scales[r0:r1].float()[:, None]
    return deq
