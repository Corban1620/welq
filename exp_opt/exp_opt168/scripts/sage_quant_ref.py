"""Zero-pickle packed WELQ Sage-A1.5 layer loader / reference evaluator.

Reads our layer_XX.safetensors (INT8 dense + raw sensitive + WELQ Col256 experts),
decodes one layer at a time exactly to BF16/FP32 module weights, and builds the
HF Qwen3_5MoeDecoderLayer for parity/evaluation/Stage3.
"""
from __future__ import annotations
import os, sys, json, time, gc, math
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts'),
                str(ROOT / 'exp_opt/exp_opt118/scripts')]
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import decode_U_batch, choose_blk, deterministic_signs
from packed118 import packed_to_words_np

DEV = torch.device('cuda:0')
_BD = str(ROOT / 'exp_opt/exp_opt149/work/warehouse/extbuild_viterbi149')
_CODECS = {}

def get_codec(rate, L, nl, tb=2):
    key = (round(float(rate), 2), int(L), int(nl), int(tb))
    if key not in _CODECS:
        _CODECS[key] = Col256Codec(key[0], key[1], n_lut=key[2], device='cuda:0',
                                   build_dir=_BD, tb_mode=key[3])
    return _CODECS[key]


@torch.no_grad()
def decode_welq_group(packed, su, sv, Delta, M, N, k, L, n_lut, rate, tb_mode=2, device='cuda:0'):
    E = int(packed.shape[0]); nt = int(M) // 256
    words = packed_to_words_np(packed.cpu().numpy().astype(np.uint32), E * nt, int(N), int(k))
    NW = words.shape[-1]
    wf = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW)).view(np.int64)).to(device)
    codec = get_codec(rate, L, n_lut, tb_mode)
    P = codec.decode_words(wf, tb_mode=int(tb_mode))
    Vv = P.reshape(E, nt, int(N), 256).permute(0, 1, 3, 2).reshape(E, int(M), int(N))
    Vv = Vv * Delta.to(device).float()[:, None, None]
    ctx = dict(blk=choose_blk(int(N)), blk_out=128,
               din=deterministic_signs(int(N), device=device),
               dout=deterministic_signs(int(M), device=device),
               sv=sv.to(device, dtype=torch.float32))
    W = decode_U_batch(Vv, su.to(device, dtype=torch.float32), ctx)
    return W


@torch.no_grad()
def load_layer_from_ckpt(ckpt_dir, L, device='cuda:0', dtype=torch.bfloat16, config=None,
                         return_info=False):
    ckpt_dir = Path(ckpt_dir); dev = torch.device(device)
    if config is None:
        cfg_root = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
        config = cfg_root.text_config if hasattr(cfg_root, 'text_config') and cfg_root.text_config is not None else cfg_root
    path = ckpt_dir / f'layer_{L:02d}.safetensors'
    with safe_open(str(path), framework='pt', device='cpu') as fh:
        md = dict(fh.metadata() or {})
        info = json.loads(md['info'])
        def get(k):
            return fh.get_tensor(k)
        sd = {}
        for rel, de in info['dense'].items():
            q = get(de['q']).to(dev)
            s = get(de['scale']).to(dev, dtype=torch.float32)
            sd[rel] = (q.float() * s[:, None]).to(dtype).contiguous()
        for r in info['raw']:
            t = get(r['key'])
            if t.dtype.is_floating_point:
                t = t.to(device=dev, dtype=dtype)
            else:
                t = t.to(device=dev)
            sd[r['rel']] = t
        gu = torch.empty((256, 1024, 2048), dtype=dtype, device=dev)
        dn = torch.empty((256, 2048, 512), dtype=dtype, device=dev)
        for direction, out_arr in (('gateup', gu), ('down', dn)):
            for rate_s, ge in info['experts'][direction].items():
                ids = torch.tensor(ge['expert_ids'], dtype=torch.long)
                f = ge['fields']
                packed = get(f['packed']); su = get(f['su']); sv = get(f['sv']); dlt = get(f['Delta'])
                M, N = int(ge['M']), int(ge['N'])
                # decode in chunks of experts to bound VRAM
                for a in range(0, len(ids), 32):
                    b = min(len(ids), a + 32)
                    W = decode_welq_group(packed[a:b], su[a:b], sv[a:b], dlt[a:b], M, N,
                                          int(ge['k']), int(ge['L']), int(ge['n_lut']),
                                          float(ge['bpw']), int(ge.get('tb_mode', 2)), device=device)
                    out_arr[ids[a:b]] = W.to(dtype)
                    del W
        sd['mlp.experts.gate_up_proj'] = gu
        sd['mlp.experts.down_proj'] = dn
    with torch.device('meta'):
        layer = Qwen3_5MoeDecoderLayer(config, L)
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f'layer {L} state mismatch missing={missing[:5]} unexpected={unexpected[:5]}')
    layer = layer.to(device=dev)
    layer.eval()
    for p in layer.parameters(): p.requires_grad_(False)
    del sd, gu, dn
    gc.collect(); torch.cuda.empty_cache()
    return (layer, info) if return_info else layer
