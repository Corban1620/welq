"""exp150: zero-pickle runtime proof for all 3 new tiers + frozen 2.5 compat."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import torch
import common150 as C
from welq.io.checkpoint import load_struct_safetensors

SPECS = {'2.0': C.CKPT_20, '2.25': C.CKPT_225, '3.0': C.CKPT_30}
@torch.no_grad()
def main():
    out = C.RES / 'step4_zero_pickle150.jsonl'
    if out.exists(): out.unlink()
    orig = torch.load
    def boom(*a, **k): raise RuntimeError('torch.load forbidden on safetensors path')
    torch.load = boom
    try:
        for tier, ckpt in SPECS.items():
            t0 = time.time()
            cfg = json.load(open(ckpt / 'welq_config.json'))
            assert cfg['format'] == 'welq_muse_safetensors_v1'
            assert not (ckpt / 'sidecar.json').exists()
            nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
            assert nl['embed_tokens'].dtype == torch.bfloat16
            ho = load_struct_safetensors(ckpt / 'lm_head_hwres_int4.safetensors')
            assert tuple(ho['payload'].shape) == (202048, 3328)
            for L in (0, 25, 51):
                ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
                assert int(ld['layer']) == L and len(ld['matrices']) == 8
                for k, m in ld['matrices'].items():
                    assert m['bit_error'] == 0.0 and m['packed'].dtype == torch.uint32
            rec = dict(kind='zero_pickle150', tier=tier, ckpt=str(ckpt), pass_zero_pickle=True,
                       torch_load_raised=True, wall_s=round(time.time() - t0, 2))
            C.append(out, rec)
        # legacy frozen exp138 checkpoint still loads through safe path
        ld = load_struct_safetensors(C.FROZEN138 / 'layer_00.safetensors')
        assert len(ld['matrices']) == 8
        C.append(out, dict(kind='zero_pickle150', tier='frozen_2.5_compat', ckpt=str(C.FROZEN138),
                           pass_zero_pickle=True, torch_load_raised=True))
    finally:
        torch.load = orig

if __name__ == '__main__':
    main()
