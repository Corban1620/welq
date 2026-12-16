"""Reusable Qwen4 L0-L3 spine quantizers for exp117 Fix1.

Provides exact packed per-row symmetric INT8 and WELQ-Col256 dense matrix helpers,
plus the two spine recipes compared by exp117:
  * col256_4bpw: GDN/QSA/shared at 4.0 bpw WELQ-Col256; non-256 indexer at INT8.
  * hybrid_match: QSA + shared + indexer at INT8, GDN qkv at 4.0 and z/out at 3.5.
All returned tensors are BF16-dequantized override tensors; byte counts are exact
stored payload+scale bytes; bit_error is asserted 0.0 by exact word round-trip.
"""
from __future__ import annotations
import time, math, gc
from pathlib import Path
import torch
from welq.quant.moe_quant import quantize_welq_batch, choose_blk
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from welq.quant.moe_quant import spectral_balance_H_batched

# layer-relative tensor -> (family, input-H key)
SPINE_DENSE_MAP = {
    'linear_attn.in_proj_qkv.weight': ('GDN', 'gdn_in'),
    'linear_attn.in_proj_z.weight': ('GDN', 'gdn_in'),
    'linear_attn.out_proj.weight': ('GDN', 'gdn_out'),
    'self_attn.q_proj.weight': ('QSA', 'qsa_q'),
    'self_attn.k_proj.weight': ('QSA', 'qsa_k'),
    'self_attn.v_proj.weight': ('QSA', 'qsa_v'),
    'self_attn.o_proj.weight': ('QSA', 'qsa_o'),
    'self_attn.indexer.index_qk_proj.weight': ('QSA_indexer', 'qsa_indexer'),
    'mlp.shared_expert.gate_proj.weight': ('shared', 'layer_in'),
    'mlp.shared_expert.up_proj.weight': ('shared', 'layer_in'),
    'mlp.shared_expert.down_proj.weight': ('shared', 'shared_down'),
}

def quant_int8_rows(W: torch.Tensor, mode='spine', layer=0, rel='', family=''):
    """Per-row symmetric INT8 ([-127,127], fp16 row scale), exact byte round-trip."""
    t0 = time.time(); Wf = W.float(); M, N = Wf.shape
    maxabs = Wf.abs().amax(-1, keepdim=True)
    s = maxabs / 127.0
    s16 = s.to(torch.float16); sf = s16.float()
    q = torch.where(sf > 0, torch.round(Wf / sf.clamp_min(1e-30)), torch.zeros_like(Wf)).clamp(-127, 127)
    deq = q * sf
    raw_i8 = q.to(torch.int8).contiguous()
    raw_s = s16.view(torch.int16).contiguous()
    deq2 = raw_i8.float() * raw_s.view(torch.float16).float()
    bit_error = float((deq2 - deq).abs().max()); assert bit_error == 0.0
    d = deq.to(torch.bfloat16).float() - Wf
    sig = float(Wf.square().sum()); err = float(d.square().sum())
    rms = math.sqrt(err / max(sig, 1e-30)); sqnr = 10*math.log10(sig/max(err,1e-30)) if err>0 else 99.0
    stored = int(M*N + 2*M)
    rec = dict(kind='spine_quant', mode=mode, layer=layer, key=rel, family=family,
               rows=M, cols=N, bpw=8.0, codec='int8_row', stored_bytes=stored,
               bit_error_max=0.0, rms=round(rms,5), sqnr_db=round(sqnr,3),
               maxd=round(float(d.abs().max()),6), wall_s=round(time.time()-t0,3))
    return deq.to(torch.bfloat16).contiguous(), rec

def quant_welq_dense(W: torch.Tensor, H: torch.Tensor, bpw: float, layer=0, rel='', family='',
                     mode='spine', codec=None, p_bal=1.0, mult=1.08, su_mode='ridge', verbose=False):
    t0 = time.time()
    codec = codec or Col256Codec(bpw, None, rate_n_lut(bpw))
    r = quantize_welq_batch(W.float()[None], H[None].to(codec.device), bpw=bpw,
                            n_lut=rate_n_lut(bpw), codec=codec, blk=choose_blk(W.shape[1]),
                            blk_out=128, mult=mult, p_bal=p_bal, su_mode=su_mode, verbose=verbose)
    st = r['stats']; assert st['bit_error_max'] == 0.0
    rec = dict(kind='spine_quant', mode=mode, layer=layer, key=rel, family=family,
               rows=int(W.shape[0]), cols=int(W.shape[1]), bpw=float(bpw), L=int(codec.L),
               n_lut=int(codec.n_lut), codec='welq_col256', stored_bytes=int(st['stored_bytes']),
               bit_error_max=0.0, rms=float(st['rms'][0]), sqnr_db=round(-20*math.log10(max(st['rms'][0],1e-12)),3),
               maxd=float(st['maxd'][0]), wall_s=round(time.time()-t0,2),
               p_bal=float(p_bal), mult=float(mult), su_mode=str(su_mode))
    return r['W'][0].to(torch.bfloat16).contiguous(), rec, r

def spine_bpw_rule(variant: str, rel: str):
    fam = SPINE_DENSE_MAP[rel][0]
    if variant == 'col256_4bpw':
        return ('int8' if fam == 'QSA_indexer' else 'welq', 4.0)
    if variant == 'hybrid_match':
        if fam in ('QSA', 'QSA_indexer', 'shared'):
            return ('int8', 8.0)
        # GDN: qkv 4.0, z/out 3.5 to stay strictly within Mia spine budget
        if rel == 'linear_attn.in_proj_qkv.weight':
            return ('welq', 4.0)
        return ('welq', 3.5)
    raise ValueError(variant)

def quantize_spine_layer(variant: str, layer: int, tensors: dict, dense_means: dict,
                         p_bal=1.0, mult=1.08, su_mode='ridge', codecs=None):
    """Quantize quantized-spine keys for one layer; returns (dict rel->bf16 W, records)."""
    out = {}; recs = []
    hnorm = {}
    for rel in SPINE_DENSE_MAP:
        if rel not in tensors: continue
        fam, hkey = SPINE_DENSE_MAP[rel]
        W = tensors[rel]
        kind, bpw = spine_bpw_rule(variant, rel)
        if kind == 'int8':
            Wq, rec = quant_int8_rows(W, mode=variant, layer=layer, rel=rel, family=fam)
            out[rel] = Wq; recs.append(rec)
        else:
            H = dense_means[hkey]
            # jitter same convention as dense calibration
            d = H.diagonal().mean().clamp_min(1e-12)
            Hn = (H.float() + 1e-6 * d * torch.eye(H.shape[0], dtype=torch.float32)).contiguous()
            key = round(float(bpw), 1)
            codec = codecs[key] if codecs and key in codecs else Col256Codec(bpw, None, rate_n_lut(bpw))
            Wq, rec, r = quant_welq_dense(W, Hn, bpw, layer=layer, rel=rel, family=fam,
                                          mode=variant, codec=codec, p_bal=p_bal, mult=mult, su_mode=su_mode)
            out[rel] = Wq; recs.append(rec)
            del r; gc.collect(); torch.cuda.empty_cache()
    return out, recs
