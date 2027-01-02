"""exp167 vision parity diagnosis: BF16 chaos vs FP32 exactness across all test images."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from vision_ref167 import build_ref_modules, make_test_images, VDIR, preprocess

OUT = ROOT / 'exp_opt/exp_opt167/results/diag_vision4_167.json'


def tok_stats(a, b, label, image):
    af = a.float().reshape(a.shape[0], -1)
    bf = b.float().reshape(b.shape[0], -1)
    tc = F.cosine_similarity(af, bf, dim=-1)
    oc = F.cosine_similarity(af.reshape(1, -1), bf.reshape(1, -1)).item()
    vals = tc.cpu().numpy().tolist()
    return dict(pair=label, image=image, shape=a.shape, overall_cos=round(oc, 7),
                mean_tok_cos=round(sum(vals) / len(vals), 7), min_tok_cos=round(min(vals), 7),
                n_below_9999=sum(1 for v in vals if v < 0.9999))


def elastic_fp32_math(vm, pv, isz, dev='cuda:0'):
    """Run same elastic math functions (patch conv, _vit_layer_fn, _project_one) with FP32 weights."""
    sd = load_file(str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    vcfg = vm.vcfg
    # small weights fp32
    pc_w = sd['model.vision_tower.patch_conv.weight'].to(dev, torch.float32)
    ln_pre = sd['model.vision_tower.ln_pre.weight'].to(dev, torch.float32)
    pj_norm = sd['model.multi_modal_projector.pre_mm_projector_norm.weight'].to(dev, torch.float32)
    pm_w = sd['model.multi_modal_projector.patch_merger.weight'].to(dev, torch.float32)
    w_in_w = sd['model.multi_modal_projector.w_in.weight'].to(dev, torch.float32)
    w_in_b = sd['model.multi_modal_projector.w_in.bias'].to(dev, torch.float32) if 'model.multi_modal_projector.w_in.bias' in sd else None
    w_out_w = sd['model.multi_modal_projector.w_out.weight'].to(dev, torch.float32)
    w_out_b = sd['model.multi_modal_projector.w_out.bias'].to(dev, torch.float32) if 'model.multi_modal_projector.w_out.bias' in sd else None
    nimg = int(pv.shape[0])
    hiddens = []; grids = []
    with torch.no_grad():
        for i in range(nimg):
            hp_px, wp_px = int(isz[i, 0]), int(isz[i, 1])
            img = pv[i][:, :hp_px, :wp_px].to(dev, torch.float32)
            feat = F.conv2d(img.unsqueeze(0), pc_w, stride=int(vcfg['patch_size']), padding=0)
            _, _d, hp, wp = feat.shape
            grids.append((int(hp), int(wp)))
            flat = feat.flatten(2).transpose(1, 2).contiguous()
            from welq.engine.vision_elastic import _rmsnorm, _compute_2d_rope
            hiddens.append(_rmsnorm(flat, ln_pre, vm.eps))
        ropes = _compute_2d_rope(vcfg, grids, dev)
        for L, (spec, tot) in enumerate(vm._layer_specs):
            w = {}
            for short, key, shp, n, off in spec:
                w[short] = sd[key].to(dev, torch.float32)
            for i in range(nimg):
                hiddens[i] = vm._vit_layer_fn(hiddens[i], w, ropes[i][0], ropes[i][1])
            del w
            if (L + 1) % 6 == 0:
                gc.collect(); torch.cuda.empty_cache()
        pw = dict()
        pw['pre_mm_projector_norm.weight'] = pj_norm
        pw['patch_merger.weight'] = pm_w
        pw['w_in.weight'] = w_in_w
        if w_in_b is not None: pw['w_in.bias'] = w_in_b
        pw['w_out.weight'] = w_out_w
        if w_out_b is not None: pw['w_out.bias'] = w_out_b
        embs = [vm._project_one(hiddens[i], grids[i][0], grids[i][1], pw) for i in range(nimg)]
        out = torch.cat(embs, 0).detach().float().cpu()
    del hiddens, embs, pc_w, ln_pre, pj_norm, pm_w, w_in_w, w_out_w, sd
    gc.collect(); torch.cuda.empty_cache()
    return out


@torch.no_grad()
def main():
    from welq.engine.vision_elastic import ElasticVisionManager, _sdpa_bidirectional
    from welq.engine import vision_elastic as ve
    paths = make_test_images()
    res = []
    # reference FP32 modules (GPU, ~6.2 GiB)
    vt32, pj32, _ = build_ref_modules(torch.float32)
    vt32 = vt32.to('cuda:0'); pj32 = pj32.to('cuda:0')
    ref32 = {}
    ref_meta = {}
    for p in paths:
        im = Image.open(p).convert('RGB')
        pv, isz = preprocess([im])
        e = pj32(*vt32(pv.to('cuda:0'), image_sizes=isz.to('cuda:0'))).float().cpu()
        ref32[p.stem] = e
        ref_meta[p.stem] = (pv, isz)
    del vt32, pj32
    gc.collect(); torch.cuda.empty_cache()
    # reference BF16 modules
    vt, pj, _ = build_ref_modules(torch.bfloat16)
    vt = vt.to('cuda:0'); pj = pj.to('cuda:0')
    ref16 = {}
    for p in paths:
        pv, isz = ref_meta[p.stem]
        e = pj(*vt(pv.to('cuda:0'), image_sizes=isz.to('cuda:0'))).float().cpu()
        ref16[p.stem] = e
        r = tok_stats(e, ref32[p.stem], 'ref_bf16_vs_ref_fp32', p.stem)
        res.append(r); print('[diag4]', r, flush=True)
    del vt, pj
    gc.collect(); torch.cuda.empty_cache()

    # elastic fp32 math path vs ref fp32
    vm = ElasticVisionManager(weights_path=str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    for p in paths:
        pv, isz = ref_meta[p.stem]
        emy = elastic_fp32_math(vm, pv, isz)
        r = tok_stats(emy, ref32[p.stem], 'elastic_fp32math_vs_ref_fp32', p.stem)
        r['shape_match'] = bool(emy.shape == ref32[p.stem].shape)
        res.append(r); print('[diag4]', r, flush=True)

    # elastic bf16 (production) vs ref bf16, and plain-SDPA bf16 variant
    for variant in ('prod_sdpa', 'plain_sdpa'):
        orig = ve._sdpa_bidirectional
        if variant == 'plain_sdpa':
            def plain(q, k, v, scale, chunk_q=1024):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=None, scale=scale)
            ve._sdpa_bidirectional = plain
        for p in paths:
            pv, isz = ref_meta[p.stem]
            emy = vm.encode(pv, isz, engine=None).float().cpu()
            r = tok_stats(emy, ref16[p.stem], f'elastic_bf16_{variant}_vs_ref_bf16', p.stem)
            r['shape_match'] = bool(emy.shape == ref16[p.stem].shape)
            res.append(r); print('[diag4]', r, flush=True)
        ve._sdpa_bidirectional = orig

    OUT.write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
