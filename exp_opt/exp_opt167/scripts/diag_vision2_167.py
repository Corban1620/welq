"""Diagnose wide_1280 feature & embedding cosine distribution vs BF16 and FP32 references."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import sys, json, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
import torch.nn.functional as F
from PIL import Image
from vision_ref167 import build_ref_modules, make_test_images, VDIR, preprocess

@torch.no_grad()
def main():
    p = make_test_images()[1]
    im = Image.open(p).convert('RGB')
    pv, isz = preprocess([im])
    vt_b, pj_b, _ = build_ref_modules(torch.bfloat16)
    vt_b = vt_b.to('cuda:0'); pj_b = pj_b.to('cuda:0')
    rbf, ghw = vt_b(pv.to('cuda:0'), image_sizes=isz.to('cuda:0'))
    ebf = pj_b(rbf, ghw)
    del vt_b, pj_b, pv
    gc.collect(); torch.cuda.empty_cache()

    vt32, pj32, _ = build_ref_modules(torch.float32)
    vt32 = vt32.to('cuda:0'); pj32 = pj32.to('cuda:0')
    pv32, isz32 = preprocess([Image.open(p).convert('RGB')])
    r32, ghw2 = vt32(pv32.to('cuda:0'), image_sizes=isz32.to('cuda:0'))
    e32 = pj32(r32, ghw2)
    del vt32, pj32, pv32
    gc.collect(); torch.cuda.empty_cache()

    from welq.engine.vision_elastic import ElasticVisionManager
    vm = ElasticVisionManager(weights_path=str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    pv3, isz3 = preprocess([Image.open(p).convert('RGB')])
    emy = vm.encode(pv3, isz3, engine=None).to('cuda:0')

    def stats(a, b, label):
        af = a.float().reshape(a.shape[0], -1); bf = b.float().reshape(b.shape[0], -1)
        tc = F.cosine_similarity(af, bf, dim=-1)
        oc = F.cosine_similarity(af.reshape(1, -1), bf.reshape(1, -1)).item()
        vals = tc.cpu().numpy().tolist()
        low = [(i, round(v, 5)) for i, v in enumerate(vals) if v < 0.9999][:20]
        out = dict(pair=label, overall_cos=round(oc, 6), mean_tok_cos=round(sum(vals)/len(vals), 6),
                   min_tok_cos=round(min(vals), 6), n_below_0_9999=sum(1 for v in vals if v < 0.9999),
                   sample_low=low[:10])
        print(out, flush=True)
        return out
    res = [
        stats(ebf, e32, 'ref_bf16_vs_ref_fp32'),
        stats(emy, ebf, 'elastic_bf16_vs_ref_bf16'),
        stats(emy, e32, 'elastic_bf16_vs_ref_fp32'),
    ]
    with open(ROOT / 'exp_opt/exp_opt167/results/diag_vision2_167.json', 'w') as f:
        json.dump(res, f, indent=2)

if __name__ == '__main__':
    main()
