"""exp168 Elastic Vision gates: 0 idle VRAM delta, >=0.9999 cos vs BF16 reference."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import common168 as C
import gates168_lib as G


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    args = ap.parse_args()
    out = C.RES / f'step4_vision168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    from PIL import Image
    from welq.engine.sage_vision import (load_sage_processor, processor_expand,
                                         compute_mrope_positions, ElasticSageVision)
    from welq.chat.sage_a15 import render_sage_text
    ckpt = C.CKPT[args.tier]
    tok = G.load_tokenizer(args.tier)
    eng = G.make_engine(args.tier, max_ctx=2048, kv_dtype='int4', load_mtp=True)
    eng.capture_graph(); eng.reset_state()
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    t0 = time.time()
    vm = eng.load_vision()
    torch.cuda.synchronize()
    after_load = torch.cuda.memory_allocated()
    delta_load = after_load - base_alloc
    print(f'[vision168] loaded vision CPU {time.time()-t0:.2f}s delta_alloc={delta_load} '
          f'({delta_load/2**20:.3f} MiB)', flush=True)
    # build deterministic test image
    rng = np.random.default_rng(168)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :, 0] = 200; img[32:96, 32:96, 1] = 180; img[48:80, 48:80, 2] = 230
    img[0:16, :, :] = rng.integers(0, 255, size=(16, 128, 3), dtype=np.uint8)
    pil = Image.fromarray(img)
    proc = load_sage_processor(ckpt)
    msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': pil},
                                          {'type': 'text', 'text': 'Describe the image briefly.'}]}]
    text = render_sage_text(tok, msgs, add_generation_prompt=True, enable_thinking=False)
    exp = processor_expand(proc, [], [pil], text=text)
    pv = exp['pixel_values'].to('cuda:0', dtype=torch.bfloat16)
    grid = exp['image_grid_thw'].to('cuda:0', dtype=torch.long)
    t1 = time.time()
    el_feats = vm.encode_features(exp['pixel_values'], exp['image_grid_thw'])
    torch.cuda.synchronize()
    enc_s = time.time() - t1
    after_enc = torch.cuda.memory_allocated()
    delta_enc = after_enc - base_alloc
    print(f'[vision168] elastic encode {enc_s:.2f}s nfeat={[tuple(f.shape) for f in el_feats]} '
          f'delta_alloc={delta_enc} ({delta_enc/2**20:.3f} MiB)', flush=True)
    # BF16 reference model on GPU
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel
    cfg = Qwen3_5MoeVisionConfig(**vm.cfg_dict)
    state = {}
    from safetensors.torch import load_file
    raw = load_file(str(ckpt / 'vision.safetensors'))
    ref = Qwen3_5MoeVisionModel(cfg)
    ref.load_state_dict({k: v.to(torch.bfloat16) for k, v in raw.items()}, strict=True)
    ref = ref.to('cuda:0', dtype=torch.bfloat16).eval()
    with torch.no_grad():
        out_ref = ref(exp['pixel_values'].to('cuda:0', dtype=torch.bfloat16), grid_thw=grid)
    pool = out_ref.pooler_output
    sizes = (grid.prod(-1) // (vm.spatial_merge_size ** 2)).tolist()
    ref_feats = [f.to('cpu', dtype=torch.bfloat16).contiguous() for f in torch.split(pool, sizes)]
    # cosine / max abs compare
    min_cos = 1.0; max_abs = 0.0
    for a, b in zip(el_feats, ref_feats):
        af = a.float().reshape(-1); bf = b.float().reshape(-1)
        cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
        min_cos = min(min_cos, cos)
        max_abs = max(max_abs, float((af - bf).abs().max().item()))
    # mRoPE sanity: compute positions and check shape/delta
    pos, delta = compute_mrope_positions(exp['ids'], exp['mm_token_type_ids'], exp['image_grid_thw'],
                                         spatial_merge_size=2)
    rec = dict(kind='vision168', tier=args.tier, n_tensors=len(raw), vision_bytes=int((ckpt/'vision.safetensors').stat().st_size),
               idle_delta_bytes=int(delta_load), idle_delta_mib=round(delta_load/2**20, 4),
               encode_ms=round(enc_s*1000, 2), after_encode_delta_bytes=int(delta_enc),
               min_feature_cos=min_cos, max_abs_bf16=max_abs,
               n_feats=sum(int(f.numel()) for f in el_feats),
               mrope_shape=list(pos.shape), mrope_delta=int(delta),
               pass_idle=bool(delta_load == 0 and delta_enc <= 1024*1024),
               pass_cos=bool(min_cos >= 0.9999))
    C.append(out, rec)
    print('[vision168]', json.dumps({k: rec[k] for k in ('idle_delta_bytes', 'after_encode_delta_bytes',
          'min_feature_cos', 'max_abs_bf16', 'pass_idle', 'pass_cos')}, sort_keys=True), flush=True)
    ok = rec['pass_idle'] and rec['pass_cos']
    C.append(out, dict(kind='vision168_summary', tier=args.tier, pass_all=bool(ok)))
    del ref, raw; gc.collect(); torch.cuda.empty_cache()
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
