"""Streaming layer-at-a-time loader for packed exp118 WELQ Qwen4 checkpoint."""
from __future__ import annotations
import sys, json, time, gc, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from welq.models.qwen4_stream import SparseNGramEmbedding
from packed118 import decode_layer_state, decode_welq_packed_to_bf16

def make_layer_from_packed(config, model_dir, weight_map, layer_idx, layer_data, compact_nf4_dir, device='cuda:0', dtype=torch.bfloat16):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
    t0 = time.time()
    sd = decode_layer_state(layer_data, device=device)
    with torch.device('meta'):
        layer = Qwen4MoeTextDecoderLayer(config, layer_idx)
    sd_dev = {}
    for rel, t in sd.items():
        if t.is_floating_point():
            sd_dev[rel] = t.to(device=device, dtype=dtype)
        else:
            sd_dev[rel] = t.to(device=device)
    missing, unexpected = layer.load_state_dict(sd_dev, strict=False, assign=True)
    assert not unexpected, (layer_idx, unexpected[:5])
    if layer.ple is not None:
        pfx = f'model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding'
        ng = SparseNGramEmbedding(str(model_dir), weight_map, pfx, device=device, dtype=dtype, compact_dir=compact_nf4_dir)
        layer.ple.ple_embedding.ngram_embedding = ng
        missing = [m for m in missing if 'ngram_embedding.weight' not in m]
    assert not missing, (layer_idx, missing[:5])
    bad = [nm for nm, p in layer.named_parameters() if p.device.type == 'meta']
    bad += [nm for nm, b in layer.named_buffers() if b.device.type == 'meta']
    assert not bad, (layer_idx, bad[:5])
    del sd, sd_dev
    gc.collect()
    return layer, round(time.time()-t0, 2)

def load_embed_tokens(packed_dir, device='cuda:0', dtype=torch.bfloat16):
    p = Path(packed_dir) / 'embed_tokens.bin'
    arr = np.memmap(str(p), dtype=np.uint16, mode='r', shape=(248320, 2048))
    w = torch.from_numpy(np.ascontiguousarray(arr)).view(torch.bfloat16).to(device=device, dtype=dtype)
    return w

def load_fixed_text(packed_dir, device='cuda:0', dtype=torch.bfloat16):
    d = torch.load(str(Path(packed_dir) / 'fixed_text.pt'), map_location='cpu', weights_only=False)
    out = {}
    for k, v in d['tensors'].items():
        out[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
    return out

def decode_lm_head_int6(packed_dir, meta=None, device='cuda:0', dtype=torch.bfloat16):
    pdir = Path(packed_dir)
    if meta is None: meta = json.load(open(pdir / 'lm_head_meta.json'))
    p = Path(meta['file']) if Path(meta['file']).exists() else (pdir / 'lm_head_int6.bin')
    V, N = int(meta['rows']), int(meta['cols'])
    payload_bytes = int(meta['payload_bytes']); scales_offset = int(meta['scales_offset'])
    mm = np.memmap(str(p), dtype=np.uint8, mode='r')
    payload = torch.from_numpy(np.asarray(mm[:payload_bytes]).reshape(V, N*6//8))
    scales = torch.from_numpy(np.asarray(mm[scales_offset:scales_offset+V*2]).copy()).view(torch.float16).reshape(V)
    W = torch.empty((V, N), dtype=dtype, device=device)
    chunk = 8192
    for a in range(0, V, chunk):
        b = min(V, a+chunk); r = b-a
        g = payload[a:b].reshape(r, N//4, 3).to(torch.int16)
        b0, b1, b2 = g[:,:,0], g[:,:,1], g[:,:,2]
        c0 = b0 & 63
        c1 = ((b0 >> 6) & 3) | ((b1 & 15) << 2)
        c2 = ((b1 >> 4) & 15) | ((b2 & 3) << 4)
        c3 = (b2 >> 2) & 63
        q = torch.stack([c0,c1,c2,c3], dim=-1).reshape(r, N).to(torch.int16) - 32
        sf = scales[a:b].float().clamp_min(1e-30)[:, None]
        deq = (q.float() * sf).to(torch.bfloat16)
        if meta.get('had2048') or meta.get('transform') == 'had2048':
            H = torch.ones((1,1), dtype=torch.float32)
            while H.shape[0] < 2048:
                H = torch.cat([torch.cat([H,H],0), torch.cat([H,-H],0)],1)
            H = (H / math.sqrt(2048.0)).to(device=device)
            deq = (deq.to(device).float() @ H).to(torch.bfloat16)
        elif meta.get('had128') or meta.get('transform') == 'had128':
            from welq.quant.engram_codec import had128_matrix
            H = had128_matrix(device, torch.float32)
            deq = (deq.to(device).float().reshape(-1,16,128) @ H).reshape(-1,2048).to(torch.bfloat16)
        W[a:b] = deq.to(device=device)
    del payload, scales
    return W
