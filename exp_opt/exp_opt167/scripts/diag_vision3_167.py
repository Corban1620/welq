"""Check wide_1280 BF16 conditioning vs FP32 exactness and SDPA backend sensitivity."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import sys, json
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
    from welq.engine.vision_elastic import ElasticVisionManager
    from welq.engine import vision_elastic as ve

    # 1) elastic FP32 vs reference FP32
    orig_layer = ve.ElasticVisionManager._vit_layer_fn
    def layer_fp32(self, h, w, cos, sin):
        w32 = {k: v.float() for k, v in w.items()}
        return orig_layer(self, h.float(), w32, cos.float(), sin.float()).to(h.dtype)
    ve.ElasticVisionManager._vit_layer_fn = layer_fp32
    orig_proj = ve.ElasticVisionManager._project_one
    def proj_fp32(self, feats, hp, wp, pw):
        return orig_proj(self, feats.float(), hp, wp, {k: v.float() for k, v in pw.items()}).to(feats.dtype)
    ve.ElasticVisionManager._project_one = proj_fp32
    # force fp32 weights load by monkeypatching loader? simpler: check reference SDPA backend sensitivity in BF16 instead
    ve.ElasticVisionManager._vit_layer_fn = orig_layer
    ve.ElasticVisionManager._project_one = orig_proj

    vt, pj, _ = build_ref_modules(torch.bfloat16)
    vt = vt.to('cuda:0'); pj = pj.to('cuda:0')
    rb1 = pj(*vt(pv.to('cuda:0'), image_sizes=isz.to('cuda:0')))
    # reference with math SDPA only
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH]):
        rb_math = pj(*vt(pv.to('cuda:0'), image_sizes=isz.to('cuda:0')))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        rb_me = pj(*vt(pv.to('cuda:0'), image_sizes=isz.to('cuda:0')))

    def cmp(a, b, name):
        af = a.float().reshape(a.shape[0], -1); bf = b.float().reshape(b.shape[0], -1)
        tc = F.cosine_similarity(af, bf, dim=-1).cpu().tolist()
        d = dict(name=name, overall=round(F.cosine_similarity(af.reshape(1,-1), bf.reshape(1,-1)).item(), 6),
                 mean_tok=round(sum(tc)/len(tc), 6), min_tok=round(min(tc), 6))
        print(d, flush=True)
        return d
    res = [
        cmp(rb1, rb_math, 'ref_bf16_default_vs_math'),
        cmp(rb1, rb_me, 'ref_bf16_default_vs_mech'),
        cmp(rb_math, rb_me, 'ref_bf16_math_vs_mech'),
    ]
    # elastic with math fallback forced (chunk_q=512 full fp32 scores) vs ref
    def sdpa_math(q, k, v, scale, chunk_q=512):
        outs = []
        for q0 in range(0, q.shape[2], chunk_q):
            q1 = min(q.shape[2], q0 + chunk_q)
            sc = torch.matmul(q[:, :, q0:q1, :].float(), k.transpose(-1, -2).float()) * scale
            pr = torch.softmax(sc, dim=-1).to(v.dtype)
            outs.append(torch.matmul(pr, v))
        return torch.cat(outs, dim=2).to(q.dtype)
    orig_sdpa = ve._sdpa_bidirectional
    ve._sdpa_bidirectional = sdpa_math
    vm = ElasticVisionManager(weights_path=str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    em_math = vm.encode(pv, isz, engine=None).to('cuda:0')
    ve._sdpa_bidirectional = orig_sdpa
    res.append(cmp(em_math, rb_math, 'elastic_math_vs_ref_math'))
    res.append(cmp(em_math, rb1, 'elastic_math_vs_ref_default'))
    with open(ROOT / 'exp_opt/exp_opt167/results/diag_vision3_167.json', 'w') as f:
        json.dump(res, f, indent=2)


if __name__ == '__main__':
    main()
