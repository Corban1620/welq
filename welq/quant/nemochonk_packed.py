"""Packed codecs for NemoChonk-Nano WELQ checkpoints (Col256 / INT8 / INT6 rows).

Pure tensor encode/decode helpers shared by the exp146 builder, evaluator and engine.
No exp_opt imports. Minimal dependencies (numpy/torch + welq codec).
"""
from __future__ import annotations
import math
import numpy as np
import torch

from welq.quant.moe_quant import decode_U_batch, deterministic_signs, choose_blk
from welq.quant.codec import Col256Codec


def tensor_nbytes(t):
    return int(t.numel()) * int(t.element_size())


_CODECS = {}


def get_codec(bpw, L, n_lut):
    key = (round(float(bpw), 1), None if L is None else int(L), int(n_lut))
    if key not in _CODECS:
        _CODECS[key] = Col256Codec(bpw, L if L is None else int(L), int(n_lut))
    return _CODECS[key]


def packed_to_words_np(packed, ntr, N, k):
    """Unpack thinky packed uint32 column words to int64 codec words [ntr*N, 2k]."""
    P = np.asarray(packed, dtype=np.uint32).reshape(ntr, N // 8, 32, k)
    BP = 4 * k
    mask = (1 << BP) - 1
    out_seg = np.empty((ntr, N // 8, 32, 8), dtype=np.uint64)
    for c in range(8):
        bit = c * BP
        wi = bit // 32
        off = bit % 32
        val = P[..., wi].astype(np.uint64) >> np.uint64(off)
        if off > 0 and wi + 1 < k:
            val |= P[..., wi + 1].astype(np.uint64) << np.uint64(32 - off)
        out_seg[..., c] = val & np.uint64(mask)
    segs = out_seg.transpose(0, 1, 3, 2).reshape(ntr, N, 32)
    words = np.zeros((ntr, N, 2 * k), dtype=np.uint64)
    for lane in range(32):
        seg = segs[:, :, lane]
        bit = lane * BP
        wi = bit // 64
        off = bit % 64
        words[:, :, wi] |= (seg << np.uint64(off)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        if off + BP > 64:
            words[:, :, wi + 1] |= seg >> np.uint64(64 - off)
    return words


def to_packed_tensor(arr):
    if torch.is_tensor(arr):
        return arr.contiguous().cpu()
    return torch.from_numpy(np.array(arr, dtype=np.uint32, copy=True)).contiguous()


@torch.no_grad()
def decode_welq_packed_float(packed, su, sv, Delta, M, N, k, L, n_lut, device='cuda:0'):
    """Decode packed WELQ tensors [E, nt, N/8, 32, k] to FP32 [E, M, N]."""
    E = int(packed.shape[0]); nt = M // 256
    P = packed_to_words_np(packed.cpu().numpy(), E * nt, N, k)
    words = torch.from_numpy(np.ascontiguousarray(P.reshape(-1, 2 * k).view(np.int64))).to(device)
    bpw = round(k / 2.0, 1)
    codec = get_codec(bpw, L, n_lut)
    Pdec = codec.decode_words(words)
    del words
    V = Pdec.reshape(E, nt, N, 256).permute(0, 1, 3, 2).reshape(E, M, N)
    V = V * Delta.to(device).float()[:, None, None]
    del Pdec
    ctx = dict(blk=choose_blk(N), blk_out=128,
               din=deterministic_signs(N, device=device), dout=deterministic_signs(M, device=device),
               sv=sv.to(device=device, dtype=torch.float32))
    W = decode_U_batch(V, su.to(device=device, dtype=torch.float32), ctx)
    del V
    return W


@torch.no_grad()
def decode_welq_packed_bf16(packed, su, sv, Delta, M, N, k, L, n_lut, device='cuda:0', out_device='cpu'):
    W = decode_welq_packed_float(packed, su, sv, Delta, M, N, k, L, n_lut, device=device).to(torch.bfloat16)
    return W.cpu() if out_device == 'cpu' else W


@torch.no_grad()
def quantize_int8_rows_packed(W):
    Wf = W.float(); M, N = Wf.shape
    maxabs = Wf.abs().amax(-1, keepdim=True)
    s = maxabs / 127.0
    s16 = s.to(torch.float16); sf = s16.float()
    q = torch.where(sf > 0, torch.round(Wf / sf.clamp_min(1e-30)), torch.zeros_like(Wf)).clamp(-127, 127)
    deq = q * sf
    qi = q.to(torch.int8).contiguous(); s16c = s16.reshape(-1).contiguous()
    assert float((qi.float() * s16c.float()[:, None] - deq).abs().max()) == 0.0
    d = deq.to(torch.bfloat16).float() - Wf
    sig = float(Wf.square().sum()); err = float(d.square().sum())
    rms = math.sqrt(err / max(sig, 1e-30)); sqnr = 10 * math.log10(sig / max(err, 1e-30)) if err > 0 else 99.0
    rec = dict(kind='int8_row', rows=M, cols=N, stored_bytes=int(M * N + 2 * M), bit_error_max=0.0,
               rms=round(float(rms), 5), sqnr_db=round(float(sqnr), 3), maxd=round(float(d.abs().max()), 6))
    return qi, s16c, deq.to(torch.bfloat16).contiguous(), rec


@torch.no_grad()
def decode_int8_packed(q, s16, out_device='cpu'):
    w = (q.float() * s16.float().reshape(-1)[:, None]).to(torch.bfloat16)
    return w.cpu() if out_device == 'cpu' else w.to(out_device)


@torch.no_grad()
def quantize_int6_rows_packed(W, chunk=2048):
    """Per-row symmetric INT6 ([-31,31], fp16 row scale), packed 8 vals / 6 bytes."""
    Wf = W.float(); V, H = Wf.shape
    assert H % 8 == 0
    ngrp = H // 8; rb = ngrp * 6
    dev = Wf.device
    payload = torch.empty((V, rb), dtype=torch.uint8, device=dev)
    scales = torch.empty((V,), dtype=torch.float16, device=dev)
    byte_shifts = (torch.arange(6, dtype=torch.int64, device=dev) * 8)
    val_shifts = (torch.arange(8, dtype=torch.int64, device=dev) * 6)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        Wc = Wf[r0:r1]
        amax = Wc.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        sc = (amax / 31.0).half()
        sf = sc.float().clamp_min(1e-30)
        q = torch.round(Wc / sf).clamp(-31, 31).to(torch.int64)
        qu = (q & 0x3F).reshape(r1 - r0, ngrp, 8)
        g = (qu * (1 << val_shifts)).sum(dim=-1)
        by = ((g.unsqueeze(-1) >> byte_shifts) & 0xFF).to(torch.uint8).reshape(r1 - r0, rb)
        payload[r0:r1] = by
        scales[r0:r1] = sc.reshape(-1)
    deq = decode_int6_packed(payload, scales, out_device='cpu')
    Wfc = Wf.detach().cpu()
    d = deq.float() - Wfc.float()
    sig = float(Wfc.square().sum()); err = float(d.square().sum())
    rms = math.sqrt(err / max(sig, 1e-30)); sqnr = 10 * math.log10(sig / max(err, 1e-30)) if err > 0 else 99.0
    rec = dict(kind='int6_row', rows=V, cols=H, stored_bytes=int(V * rb + 2 * V), bit_error_max=0.0,
               rms=round(float(rms), 5), sqnr_db=round(float(sqnr), 3), maxd=round(float(d.abs().max()), 6))
    return payload.contiguous(), scales.contiguous(), deq.to(torch.bfloat16).contiguous(), rec


@torch.no_grad()
def decode_int6_packed(payload, scales, out_device='cpu', chunk=4096):
    V, rb = payload.shape
    assert rb % 6 == 0
    ngrp = rb // 6; H = ngrp * 8
    dev = payload.device
    deq = torch.empty((V, H), dtype=torch.bfloat16, device=dev)
    byte_shifts = torch.arange(6, dtype=torch.int64, device=dev) * 8
    val_shifts = torch.arange(8, dtype=torch.int64, device=dev) * 6
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 6)
        g = (p * (1 << byte_shifts)).sum(dim=-1)
        vals = ((g.unsqueeze(-1) >> val_shifts) & 0x3F).reshape(r1 - r0, H)
        vals = torch.where(vals >= 32, vals - 64, vals).float()
        deq[r0:r1] = (vals * scales[r0:r1].float().reshape(-1, 1)).to(torch.bfloat16)
    return deq.cpu() if out_device == 'cpu' else deq.to(out_device)


def quantized_entry_nbytes(e):
    """Tensor payload bytes for one packed entry (including 4B Delta for WELQ)."""
    kind = e['kind']
    if kind == 'raw': return tensor_nbytes(e['tensor'])
    if kind == 'welq':
        return sum(tensor_nbytes(e[f]) for f in ('packed', 'su', 'sv', 'Delta'))
    if kind == 'int8':
        return tensor_nbytes(e['q']) + tensor_nbytes(e['scale'])
    if kind == 'int6':
        return tensor_nbytes(e['payload']) + tensor_nbytes(e['scale'])
    raise ValueError(kind)


def decode_entry(e, device='cuda:0'):
    kind = e['kind']
    if kind == 'raw':
        return e['tensor'].clone()
    if kind == 'int8':
        return decode_int8_packed(e['q'], e['scale'], out_device='cpu')
    if kind == 'int6':
        return decode_int6_packed(e['payload'], e['scale'], out_device='cpu')
    if kind == 'welq':
        M, N = int(e['M']), int(e['N'])
        w = decode_welq_packed_bf16(e['packed'], e['su'], e['sv'], e['Delta'], M, N,
                                    int(e['k']), int(e['L']), int(e['n_lut']), device=device, out_device='cpu')
        if w.shape[0] == 1 and tuple(w.shape[1:]) == tuple(e['shape']):
            w = w[0]
        assert tuple(w.shape) == tuple(e['shape']), (w.shape, e['shape'])
        return w.contiguous()
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Checkpoint layer safetensors reader (zero-pickle, flat keys + JSON metadata)
# ---------------------------------------------------------------------------
def read_layer_file(path):
    """Read exp146 layer safetensors into (raw dict, dense entries, expert groups, info)."""
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load_file
    path = str(path)
    with safe_open(path, framework='pt', device='cpu') as f:
        md = dict(f.metadata() or {})
    assert md.get('welq_format') == 'nemochonk_layer146', md.get('welq_format')
    info = json.loads(md['info'])
    tensors = st_load_file(path, device='cpu')
    raw = {}
    dense = {}
    exp = {'w1': {}, 'w2': {}}
    for k, t in tensors.items():
        if k.startswith('raw::'):
            raw[k[len('raw::'):]] = t
        elif k.startswith('dense::'):
            rest = k[len('dense::'):]
            rel, _, field = rest.rpartition('::')
            dense.setdefault(rel, {})[field] = t
        elif k.startswith('experts::'):
            rest = k[len('experts::'):]
            direction, rate_s, field = rest.split('::', 2)
            exp[direction].setdefault(rate_s, {})[field] = t
        else:
            raise ValueError(f'unknown tensor key {k}')
    # assemble entries
    dense_entries = {}
    for rel, fields in dense.items():
        di = (info.get('dense') or {}).get(rel, {})
        kind = str(di.get('kind', '')).lower()
        fmt = ' '.join(str(di.get(k, '')) for k in
                       ('format', 'quant_format', 'codec', 'dtype')).lower()
        # Metadata-driven dispatch: actual packed fields win over a stale kind
        # label, and accept int8 format aliases/meta tags (same as lm_head).
        if 'packed' in fields and 'su' in fields and 'sv' in fields and 'Delta' in fields:
            kind = 'welq'
        elif ('q' in fields or 'weight_int8' in fields) and ('scale' in fields or 'scales' in fields):
            kind = 'int8'
        elif 'payload' in fields and ('scale' in fields or 'scales' in fields):
            kind = 'int8' if 'int8' in fmt or 'int8' in kind else 'int6'
        if kind in ('welq', 'welq4'):
            kind = 'welq'
            e = dict(kind='welq', packed=fields['packed'], su=fields['su'], sv=fields['sv'],
                     Delta=fields['Delta'], M=int(di['M']), N=int(di['N']), k=int(di['k']),
                     L=int(di['L']), n_lut=int(di['n_lut']), bpw=float(di.get('bpw', 4.0)),
                     shape=list(di['shape']), bit_error_max=0.0)
        elif kind == 'int8' or 'int8' in kind or ('int8' in fmt and ('q' in fields or 'payload' in fields)):
            q = fields.get('q', fields.get('weight_int8', fields.get('payload')))
            if q is None:
                raise ValueError(f'missing int8 q tensor for {rel}')
            sc = fields.get('scale', fields.get('scales'))
            if sc is None:
                raise ValueError(f'missing int8 scale tensor for {rel}')
            shape = list(di.get('shape') or list(q.shape))
            e = dict(kind='int8', q=q, scale=sc, shape=shape)
        elif kind == 'int6' or 'int6' in kind:
            payload = fields.get('payload')
            if payload is None:
                raise ValueError(f'missing int6 payload tensor for {rel}')
            sc = fields.get('scale', fields.get('scales'))
            if sc is None:
                raise ValueError(f'missing int6 scale tensor for {rel}')
            shape = list(di.get('shape') or [int(payload.shape[0]), int(payload.shape[1]) * 8 // 6])
            e = dict(kind='int6', payload=payload, scale=sc, shape=shape)
        else:
            raise ValueError(kind or rel)
        dense_entries[rel] = e
    expert_groups = {'w1': {}, 'w2': {}}
    for direction in ('w1', 'w2'):
        for rate_s, fields in exp[direction].items():
            gi = info['experts'][direction][rate_s]
            grp = dict(expert_ids=list(gi['expert_ids']), k=int(gi['k']), L=int(gi['L']),
                       n_lut=int(gi['n_lut']), bpw=float(gi['bpw']), M=int(gi['M']), N=int(gi['N']),
                       **fields)
            expert_groups[direction][rate_s] = grp
    return raw, dense_entries, expert_groups, info


@torch.no_grad()
def decode_layer_state(raw, dense_entries, expert_groups, device='cuda:0', n_experts=512,
                       decode_experts=True):
    """Decode packed layer entries into a local state-dict (BF16 raw/decoded + F32 router_biases)."""
    w = {}
    for rel, t in raw.items():
        if t.dtype == torch.float32:
            w[rel] = t.to(device=device, dtype=torch.float32).contiguous()
        else:
            w[rel] = t.to(device=device, dtype=torch.bfloat16).contiguous()
    for rel, e in dense_entries.items():
        w[rel] = decode_entry(e, device=device).to(device=device, dtype=torch.bfloat16).contiguous()
    if decode_experts and (expert_groups['w1'] or expert_groups['w2']):
        w['ffn.experts_w1'] = torch.empty((n_experts, 4096, 768), dtype=torch.bfloat16, device=device)
        w['ffn.experts_w2'] = torch.empty((n_experts, 768, 4096), dtype=torch.bfloat16, device=device)
        for direction, shape, out_key in (('w1', (4096, 768), 'ffn.experts_w1'),
                                          ('w2', (768, 4096), 'ffn.experts_w2')):
            for rate_s, grp in expert_groups[direction].items():
                ids = list(grp['expert_ids']); E = len(ids); M, N = shape
                for a in range(0, E, 8):
                    b = min(E, a + 8)
                    Wd = decode_welq_packed_bf16(
                        grp['packed'][a:b], grp['su'][a:b], grp['sv'][a:b], grp['Delta'][a:b],
                        M, N, int(grp['k']), int(grp['L']), int(grp['n_lut']),
                        device=device, out_device=device)
                    for j, eid in enumerate(ids[a:b]):
                        w[out_key][eid] = Wd[j]
                    del Wd
        torch.cuda.empty_cache()
    return w
