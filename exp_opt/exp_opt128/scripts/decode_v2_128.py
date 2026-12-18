"""Decode packed layers for exp128: v128/v125-style TB_circ v2 layers use exp128's
own 32-step TB_circ build, while legacy v121 non-v2 layers fall back to the exact
forensic119_lib lowmem decoder (non-TB Col256)."""
from __future__ import annotations
import sys, math, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt127/scripts', ROOT/'exp_opt/exp_opt128/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from welq.codebooks.col256 import packed_to_words_frac
from packed118 import packed_to_words_np
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import decode_U_batch, choose_blk, deterministic_signs
from common128 import BD as VB

_C = {}

def _codec(bpw, L, n_lut, tb, k0, k2, build_dir=None):
    key = (round(float(bpw), 2), int(L), int(n_lut), int(tb), int(k0), int(k2), str(build_dir or VB))
    if key not in _C:
        _C[key] = Col256Codec(bpw, int(L), n_lut=int(n_lut), device='cuda:0',
                              build_dir=build_dir or str(VB), tb_mode=int(tb))
    return _C[key]


def _decode_welq(e, device='cuda:0'):
    M = int(e['M']); N = int(e['N']); nt = M // 256; k = int(e['k'])
    k2 = int(e.get('k_alt', 0) or 0); L = int(e['L']); nl = int(e['n_lut'])
    tb = int(e.get('tb_mode', 0)); bpw = float(e.get('bpw', k / 2.0))
    E = int(e['packed'].shape[0]); ntr = E * nt
    if k2 > 0:
        words = packed_to_words_frac(e['packed'].cpu().numpy().astype(np.uint16), ntr, N, k, k2)
    else:
        words = packed_to_words_np(e['packed'].cpu().numpy(), ntr, N, k)
    NW = words.shape[-1]
    wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW)).view(np.int64)).to(device)
    codec = _codec(bpw, L, nl, tb, k, k2)
    P = codec.decode_words(wflat, tb_mode=tb)
    V = P.reshape(E, nt, N, 256).permute(0, 1, 3, 2).reshape(E, M, N) * e['Delta'].to(device).float()[:, None, None]
    ctx = dict(blk=choose_blk(N), blk_out=128, din=deterministic_signs(N, device=device),
               dout=deterministic_signs(M, device=device), sv=e['sv'].to(device, dtype=torch.float32))
    W = decode_U_batch(V, e['su'].to(device, dtype=torch.float32), ctx).to(torch.bfloat16).cpu()
    del V, P, wflat, words
    return W


@torch.no_grad()
def decode_layer_state_v2(ld, device='cuda:0'):
    has_v2 = (any(e.get('v2') for e in ld['tensors'].values()) or
              any(g.get('v2') for d in ('gateup', 'down') for g in ld['experts'][d].values()))
    if not has_v2:
        from forensic119_lib import decode_layer_state_lowmem
        return decode_layer_state_lowmem(ld, device=device, exp_bs=8)
    out = {}
    for rel, e in ld['tensors'].items():
        if e['kind'] == 'raw':
            out[rel] = e['tensor'].clone()
        elif e['kind'] == 'int8':
            w = (e['q'].float() * e['scale'].float().reshape(-1, 1)).to(torch.bfloat16)
            out[rel] = w.contiguous()
        elif e['kind'] == 'welq':
            w = _decode_welq(e, device)
            if w.shape[0] == 1 and tuple(w.shape[1:]) == tuple(e['shape']):
                w = w[0]
            assert tuple(w.shape) == tuple(e['shape']), (rel, w.shape, e['shape'])
            out[rel] = w.contiguous()
        else:
            raise ValueError(e['kind'])
    out_gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
    out_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    for direction, out_t in (('gateup', out_gu), ('down', out_dn)):
        for rate, grp in ld['experts'][direction].items():
            ids = list(grp['expert_ids']); E = len(ids)
            M, N = (1024, 2048) if direction == 'gateup' else (2048, 512); nt = M // 256
            k = int(grp['k']); k2 = int(grp.get('k_alt', 0) or 0); L = int(grp['L'])
            nl = int(grp['n_lut']); tb = int(grp.get('tb_mode', 0)); bpw = float(grp.get('bpw', rate))
            if k2 > 0:
                words = packed_to_words_frac(grp['packed'].cpu().numpy().astype(np.uint16), E * nt, N, k, k2)
            else:
                words = packed_to_words_np(grp['packed'].cpu().numpy(), E * nt, N, k)
            NW = words.shape[-1]
            words = words.reshape(E, nt, N, NW)
            codec = _codec(bpw, L, nl, tb, k, k2)
            for a in range(0, E, 8):
                b = min(E, a + 8); Ee = b - a
                wf = torch.from_numpy(np.ascontiguousarray(words[a:b].reshape(-1, NW)).view(np.int64)).to(device)
                P = codec.decode_words(wf, tb_mode=tb)
                V = P.reshape(Ee, nt, N, 256).permute(0, 1, 3, 2).reshape(Ee, M, N) * grp['Delta'][a:b].to(device).float()[:, None, None]
                ctx = dict(blk=choose_blk(N), blk_out=128, din=deterministic_signs(N, device=device),
                           dout=deterministic_signs(M, device=device), sv=grp['sv'][a:b].to(device, dtype=torch.float32))
                W = decode_U_batch(V, grp['su'][a:b].to(device, dtype=torch.float32), ctx).to(torch.bfloat16).cpu()
                for i in range(Ee):
                    out_t[ids[a + i]] = W[i]
                del V, P, W, wf
    out['mlp.experts.gate_up_proj'] = out_gu.contiguous()
    out['mlp.experts.down_proj'] = out_dn.contiguous()
    return out
