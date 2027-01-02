"""Quick GPU layer-by-layer diagnostic for wide_1280 vision parity."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
import torch.nn.functional as F
from PIL import Image
from vision_ref167 import build_ref_modules, make_test_images, VDIR, preprocess

@torch.no_grad()
def main():
    paths = make_test_images()
    p = paths[1]
    im = Image.open(p).convert('RGB')
    pv, isz = preprocess([im])
    vt, pj, cfg = build_ref_modules(torch.bfloat16)
    vt = vt.to('cuda:0'); pj = pj.to('cuda:0')
    # reference full forward hooks capturing layer outputs
    ref_layer_outs = {}
    hooks = []
    for L in range(len(vt.layers)):
        def mk(l=L):
            def h(mod, inp, out): ref_layer_outs[l] = out.detach().float().cpu()
            return h
        hooks.append(vt.layers[L].register_forward_hook(mk()))
    rfeats, rghw = vt(pixel_values=pv.to('cuda:0'), image_sizes=isz.to('cuda:0'))
    remb = pj(rfeats, rghw)
    for h in hooks: h.remove()

    from welq.engine.vision_elastic import ElasticVisionManager, _rmsnorm, _compute_2d_rope
    vm = ElasticVisionManager(weights_path=str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    got_emb = []
    orig_proj = vm._project_one
    def cap_proj(feats, hp, wp, pw):
        got_emb.append(feats.detach().float().cpu())
        return orig_proj(feats, hp, wp, pw)
    vm._project_one = cap_proj
    out_cpu = vm.encode(pv, isz, engine=None)
    c = F.cosine_similarity(got_emb[0].reshape(1, -1), rfeats.float().cpu().reshape(1, -1)).item()
    print('wide feature final cos', c, 'emb cos', F.cosine_similarity(out_cpu.float().reshape(1,-1), remb.float().cpu().reshape(1,-1)).item(), flush=True)
    # compare layer 0 output directly on reference patch input using reference weights on GPU
    img = pv[0]
    hp_px, wp_px = int(isz[0,0]), int(isz[0,1])
    img_c = img[:, :hp_px, :wp_px]
    f0 = vt.patch_conv(img_c.unsqueeze(0).to('cuda:0', dtype=torch.bfloat16))
    _, d, hp, wp = f0.shape
    print('grid hp,wp', hp, wp, 'got hp wp from vm? isz', isz.tolist(), flush=True)
    h0 = _rmsnorm(f0.flatten(2).transpose(1, 2).contiguous(), vt.ln_pre.weight.cuda(), 1e-5)
    print('h0 diff', (h0.float().cpu().reshape(1,-1) - torch.nn.functional.layer_norm(h0.float().cpu(), (2048,), None, None, 1e-5).reshape(1,-1)).abs().mean().item(), flush=True)
    ropes = _compute_2d_rope(vm.vcfg, [(hp, wp)], torch.device('cuda:0'))
    for L in range(4):
        # build w dict from vm _layer_specs using reference vt weights (direct on GPU)
        lay = vt.layers[L]
        w = {
            'attention_norm.weight': lay.attention_norm.weight.cuda(),
            'attention.q_proj.weight': lay.attention.q_proj.weight.cuda(),
            'attention.k_proj.weight': lay.attention.k_proj.weight.cuda(),
            'attention.v_proj.weight': lay.attention.v_proj.weight.cuda(),
            'attention.o_proj.weight': lay.attention.o_proj.weight.cuda(),
            'ffn_norm.weight': lay.ffn_norm.weight.cuda(),
            'ffn.w1.weight': lay.feed_forward.w1.weight.cuda(),
            'ffn.w3.weight': lay.feed_forward.w3.weight.cuda(),
            'ffn.w2.weight': lay.feed_forward.w2.weight.cuda(),
        }
        h_my = vm._vit_layer_fn(h0, w, ropes[0][0], ropes[0][1])
        ref_h = ref_layer_outs[L].to('cuda:0')
        cos = F.cosine_similarity(h_my.float().reshape(1,-1), ref_h.reshape(1,-1)).item()
        # also reference layer call on h0 directly
        with torch.no_grad():
            ref_direct = lay(h0, ropes[0][0], ropes[0][1], None)
        cos_d = F.cosine_similarity(h_my.float().reshape(1,-1), ref_direct.float().reshape(1,-1)).item()
        print(f'layer {L}: cos_vs_ref_full={cos:.7f} cos_vs_ref_layer_direct={cos_d:.7f} maxdiff_direct={(h_my-ref_direct).abs().max().item():.5f}', flush=True)
        h0 = h_my

if __name__ == '__main__':
    main()
