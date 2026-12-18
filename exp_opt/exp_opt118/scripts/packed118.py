"""Packed WELQ-Col256 checkpoint encode/decode helpers for exp118 (v118)."""
from __future__ import annotations
import sys, json, math, gc, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from welq.quant.moe_quant import decode_U_batch, deterministic_signs, choose_blk
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from welq.quant.spine import SPINE_DENSE_MAP

BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
EXP = ROOT / 'exp_opt/exp_opt118'; WORK = EXP / 'work'; RES = EXP / 'results'
CKPT = WORK / 'welq_qwen4_35b_12gb_v118'
MIA_LAYER_GDN = 246515992
MIA_LAYER_QSA = 243309344
MIA_LAYER_L1 = 288508184
MIA_EXCL_LM = 10896089104
MIA_LM = 381920260
MIA_INCL_LM = 11278009364
MIA_ENGRAM = 10560240920
MIA_NONLAYER_FIXED = 1025523712
MIA_ROUTED_EXPERT_BYTES = 797704  # combined gate_up [1024,2048] + down [2048,512], each +4B Delta: (530432+4)+(267264+4)
UPGRADE_UNIT = 196608
BASE_LAYER_EXPERTS = 256 * MIA_ROUTED_EXPERT_BYTES

_CODECS = {}
def get_codec(bpw, L, n_lut):
    key = (round(float(bpw),1), None if L is None else int(L), int(n_lut))
    if key not in _CODECS:
        _CODECS[key] = Col256Codec(bpw, L if L is None else int(L), int(n_lut))
    return _CODECS[key]

def packed_to_words_np(packed, ntr, N, k):
    P = np.asarray(packed, dtype=np.uint32).reshape(ntr, N // 8, 32, k)
    BP = 4 * k; mask = (1 << BP) - 1
    out_seg = np.empty((ntr, N // 8, 32, 8), dtype=np.uint64)
    for c in range(8):
        bit = c * BP; wi = bit // 32; off = bit % 32
        val = P[..., wi].astype(np.uint64) >> np.uint64(off)
        if off > 0 and wi + 1 < k:
            val |= P[..., wi + 1].astype(np.uint64) << np.uint64(32 - off)
        out_seg[..., c] = val & np.uint64(mask)
    segs = out_seg.transpose(0, 1, 3, 2).reshape(ntr, N, 32)
    words = np.zeros((ntr, N, 2 * k), dtype=np.uint64)
    for lane in range(32):
        seg = segs[:, :, lane]
        bit = lane * BP; wi = bit // 64; off = bit % 64
        words[:, :, wi] |= (seg << np.uint64(off)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        if off + BP > 64:
            words[:, :, wi + 1] |= seg >> np.uint64(64 - off)
    return words

@torch.no_grad()
def decode_welq_packed_to_bf16(packed, su, sv, Delta, M, N, k, L, n_lut, device='cuda:0', out_device='cpu'):
    """Decode packed WELQ tensors [E,nt,N/8,32,k] to bf16 [E,M,N]. Exact inverse of pack."""
    E = int(packed.shape[0]); nt = M // 256
    P = packed_to_words_np(packed.cpu().numpy(), E * nt, N, k)
    words = torch.from_numpy(np.ascontiguousarray(P.reshape(-1, 2 * k).view(np.int64))).to(device)
    bpw = round(k / 2.0, 1)
    codec = get_codec(bpw, L, n_lut)
    Pdec = codec.decode_words(words)  # [E*nt*N,256]
    del words
    V = Pdec.reshape(E, nt, N, 256).permute(0, 1, 3, 2).reshape(E, M, N)
    V = V * Delta.to(device).float()[:, None, None]
    del Pdec
    ctx = dict(blk=choose_blk(N), blk_out=128,
               din=deterministic_signs(N, device=device), dout=deterministic_signs(M, device=device),
               sv=sv.to(device=device, dtype=torch.float32))
    W = decode_U_batch(V, su.to(device=device, dtype=torch.float32), ctx).to(torch.bfloat16)
    del V
    torch.cuda.empty_cache()
    return W.cpu() if out_device == 'cpu' else W

def quantize_int8_rows_packed(W):
    Wf = W.float(); M, N = Wf.shape
    maxabs = Wf.abs().amax(-1, keepdim=True)
    s = maxabs / 127.0
    s16 = s.to(torch.float16); sf = s16.float()
    q = torch.where(sf > 0, torch.round(Wf / sf.clamp_min(1e-30)), torch.zeros_like(Wf)).clamp(-127, 127)
    deq = q * sf
    qi = q.to(torch.int8).contiguous(); s16c = s16.contiguous()
    deq2 = qi.float() * s16c.float()
    assert float((deq2 - deq).abs().max()) == 0.0
    d = deq.to(torch.bfloat16).float() - Wf
    sig = float(Wf.square().sum()); err = float(d.square().sum())
    rms = math.sqrt(err / max(sig, 1e-30)); sqnr = 10*math.log10(sig/max(err,1e-30)) if err > 0 else 99.0
    rec = dict(kind='quant_int8_spine', rows=M, cols=N, stored_bytes=int(M*N + 2*M),
               bit_error_max=0.0, rms=round(float(rms),5), sqnr_db=round(float(sqnr),3),
               maxd=round(float(d.abs().max()),6))
    return qi, s16c.reshape(-1).contiguous(), deq.to(torch.bfloat16).contiguous(), rec

def decode_int8_packed(q, s16, out_device='cpu'):
    w = (q.float() * s16.float().reshape(-1)[:, None]).to(torch.bfloat16)
    return w.cpu() if out_device == 'cpu' else w.to(out_device)

def layer_key_sets(layer, weight_map):
    prefix = f'model.language_model.layers.{layer}.'
    raw = []; welq = []; int8 = []; experts = []; ngram_skip = []
    for k in weight_map:
        if not k.startswith(prefix): continue
        rel = k[len(prefix):]
        if rel.startswith('ple.ple_embedding.ngram_embedding.shard_'):
            ngram_skip.append(rel); continue
        if rel in ('mlp.experts.gate_up_proj', 'mlp.experts.down_proj'):
            experts.append(rel); continue
        if rel in SPINE_DENSE_MAP:
            if SPINE_DENSE_MAP[rel][0] == 'QSA_indexer':
                int8.append(rel)
            else:
                welq.append(rel)
        else:
            raw.append(rel)
    return dict(raw=raw, welq=welq, int8=int8, experts=experts, ngram_skip=ngram_skip)

def load_base_keys(layer, rels):
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    prefix = f'model.language_model.layers.{layer}.'
    out = {}; by = {}
    for rel in rels:
        k = prefix + rel
        by.setdefault(wm[k], []).append((rel, k))
    from safetensors import safe_open
    for shard, items in by.items():
        with safe_open(str(BASE / shard), framework='pt', device='cpu') as fh:
            for rel, k in items: out[rel] = fh.get_tensor(k)
    return out

def tensor_nbytes(t):
    return int(t.numel()) * int(t.element_size())

def count_layer_tensor_bytes(layer_data):
    tot = 0
    for k, e in layer_data['tensors'].items():
        kind = e['kind']
        if kind == 'raw': tot += tensor_nbytes(e['tensor'])
        elif kind == 'int8': tot += tensor_nbytes(e['q']) + tensor_nbytes(e['scale'])
        elif kind == 'welq':
            for f in ('packed','su','sv','Delta'): tot += tensor_nbytes(e[f])
        else: raise ValueError(kind)
    ex = layer_data['experts']
    for direction in ('gateup','down'):
        for rate, grp in ex[direction].items():
            for f in ('packed','su','sv','Delta'): tot += tensor_nbytes(grp[f])
    return int(tot)

@torch.no_grad()
def decode_layer_state(layer_data, device='cuda:0', verbose=False):
    """Strictly decode a packed layer dict to bf16/int64 state tensors (CPU then moved by caller)."""
    out = {}
    for rel, e in layer_data['tensors'].items():
        kind = e['kind']
        if kind == 'raw':
            out[rel] = e['tensor'].clone()
        elif kind == 'int8':
            out[rel] = decode_int8_packed(e['q'], e['scale'])
        elif kind == 'welq':
            M, N = int(e['M']), int(e['N'])
            w = decode_welq_packed_to_bf16(e['packed'], e['su'], e['sv'], e['Delta'], M, N,
                                           int(e['k']), int(e['L']), int(e['n_lut']), device=device, out_device='cpu')
            if w.shape[0] == 1 and tuple(w.shape[1:]) == tuple(e['shape']):
                w = w[0]
            assert tuple(w.shape) == tuple(e['shape']), (rel, w.shape, e['shape'])
            out[rel] = w.contiguous()
        else: raise ValueError(kind)
    ex = layer_data['experts']
    out_gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
    out_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    for rate, grp in ex['gateup'].items():
        ids = list(grp['expert_ids']); E = len(ids)
        packed = grp['packed']; su = grp['su']; sv = grp['sv']; Delta = grp['Delta']
        for a in range(0, E, 32):
            b = min(E, a + 32)
            Wd = decode_welq_packed_to_bf16(packed[a:b], su[a:b], sv[a:b], Delta[a:b], 1024, 2048,
                                             int(grp['k']), int(grp['L']), int(grp['n_lut']), device=device, out_device='cpu')
            for i in range(a, b):
                out_gu[ids[i]] = Wd[i-a]
            del Wd
    for rate, grp in ex['down'].items():
        ids = list(grp['expert_ids']); E = len(ids)
        packed = grp['packed']; su = grp['su']; sv = grp['sv']; Delta = grp['Delta']
        for a in range(0, E, 32):
            b = min(E, a + 32)
            Wd = decode_welq_packed_to_bf16(packed[a:b], su[a:b], sv[a:b], Delta[a:b], 2048, 512,
                                             int(grp['k']), int(grp['L']), int(grp['n_lut']), device=device, out_device='cpu')
            for i in range(a, b):
                out_dn[ids[i]] = Wd[i-a]
            del Wd
    out['mlp.experts.gate_up_proj'] = out_gu.contiguous()
    out['mlp.experts.down_proj'] = out_dn.contiguous()
    return out

def to_packed_tensor(arr):
    """quantize_welq_batch returns packed as numpy uint32 array; store as CPU torch tensor."""
    if torch.is_tensor(arr):
        return arr.contiguous().cpu()
    return torch.from_numpy(np.array(arr, dtype=np.uint32, copy=True)).contiguous()

@torch.no_grad()
def decode_welq_packed_float(packed, su, sv, Delta, M, N, k, L, n_lut, device='cuda:0'):
    """Exact float32 decode (no bf16 rounding) for kernel parity reference."""
    E = int(packed.shape[0]); nt = M // 256
    P = packed_to_words_np(packed.cpu().numpy(), E * nt, N, k)
    words = torch.from_numpy(np.ascontiguousarray(P.reshape(-1, 2 * k).view(np.int64))).to(device)
    codec = get_codec(round(k/2.0,1), L, n_lut)
    Pdec = codec.decode_words(words); del words
    V = Pdec.reshape(E, nt, N, 256).permute(0, 1, 3, 2).reshape(E, M, N)
    V = V * Delta.to(device).float()[:, None, None]
    del Pdec
    ctx = dict(blk=choose_blk(N), blk_out=128,
               din=deterministic_signs(N, device=device), dout=deterministic_signs(M, device=device),
               sv=sv.to(device=device, dtype=torch.float32))
    W = decode_U_batch(V, su.to(device=device, dtype=torch.float32), ctx)
    del V
    return W
