"""exp167 Step 0 naive NemoChonk vision baseline (low RAM, no engine loaded)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
import sys, json, time, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
from safetensors.torch import load_file, save_file
from vision_ref167 import build_ref_modules, make_test_images, VDIR, preprocess
from PIL import Image

OUT = ROOT / 'exp_opt/exp_opt167/results/step0_profile167.jsonl'

def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')

@torch.no_grad()
def run_gpu():
    torch.set_num_threads(4)
    paths = make_test_images()
    dev = torch.device('cuda:0')
    vt_cpu, pj_cpu, _ = build_ref_modules(torch.bfloat16)
    v_sd = {k: v for k, v in vt_cpu.state_dict().items()}
    p_sd = {k: v for k, v in pj_cpu.state_dict().items()}
    vt_g = build_ref_modules(torch.bfloat16)[0].to(device=dev)
    pj_g = build_ref_modules(torch.bfloat16)[1].to(device=dev)
    # precompute input tensors on CPU to avoid preprocess timing noise inside encode timing
    inputs = {}
    for p in paths:
        im = Image.open(p).convert('RGB')
        pv, isz = preprocess([im])
        inputs[p.stem] = (pv.to(dev), isz.to(dev))
    for p in paths:
        tag = p.stem
        pv, isz = inputs[tag]
        for mode in ('cold_reload', 'warm_cpu_reload'):
            times = []; load_ts = []; fwd_ts = []; peaks = []
            nruns = 2 if mode == 'cold_reload' else 3
            for r in range(nruns):
                torch.cuda.synchronize()
                base_alloc = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                if mode == 'cold_reload':
                    s2 = load_file(str(VDIR / 'nemochonk_vision_bf16.safetensors'))
                    vs = {k[len('model.vision_tower.'):]: v for k, v in s2.items() if k.startswith('model.vision_tower.')}
                    ps = {k[len('model.multi_modal_projector.'):]: v for k, v in s2.items() if k.startswith('model.multi_modal_projector.')}
                    vt_g.load_state_dict(vs, assign=True)
                    pj_g.load_state_dict(ps, assign=True)
                    vt_g = vt_g.to(device=dev, dtype=torch.bfloat16)
                    pj_g = pj_g.to(device=dev, dtype=torch.bfloat16)
                    del s2, vs, ps
                else:
                    vt_g.load_state_dict(v_sd, assign=True)
                    pj_g.load_state_dict(p_sd, assign=True)
                    vt_g = vt_g.to(device=dev, dtype=torch.bfloat16)
                    pj_g = pj_g.to(device=dev, dtype=torch.bfloat16)
                torch.cuda.synchronize()
                tl = time.perf_counter() - t0
                t1 = time.perf_counter()
                feats, ghw = vt_g(pv, image_sizes=isz)
                emb = pj_g(feats, ghw)
                torch.cuda.synchronize()
                tf = time.perf_counter() - t1
                dt = time.perf_counter() - t0
                peak_borrow = (torch.cuda.max_memory_allocated() - base_alloc) / 2**30
                # count weight bytes transferred as borrowed footprint (fresh weights loaded on GPU)
                wbytes = sum(v.numel() * v.element_size() for v in vt_g.state_dict().values()) + sum(v.numel() * v.element_size() for v in pj_g.state_dict().values())
                borrowed_incl_weights = (peak_borrow + wbytes / 2**30)
                if mode == 'cold_reload' and r == 0:
                    continue  # discard first cold page-cache load
                times.append(dt); load_ts.append(tl); fwd_ts.append(tf); peaks.append(borrowed_incl_weights)
                append(dict(kind='step0_vision167', image=tag, mode=mode, run=r,
                            total_s=round(dt, 4), load_s=round(tl, 4), fwd_s=round(tf, 4),
                            borrowed_activation_peak_gib=round(peak_borrow, 4),
                            vision_weights_gib=round(wbytes / 2**30, 4),
                            borrowed_peak_gib=round(borrowed_incl_weights, 4),
                            out_tokens=int(emb.shape[0]), n_patches=int(feats.shape[0]),
                            peak_reserved_total_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4)))
                del feats, emb
            append(dict(kind='step0_vision_summary167', image=tag, mode=mode,
                        mean_total_s=round(sum(times)/len(times), 4),
                        mean_load_s=round(sum(load_ts)/len(load_ts), 4),
                        mean_fwd_s=round(sum(fwd_ts)/len(fwd_ts), 4),
                        mean_borrowed_gib=round(sum(peaks)/len(peaks), 4)))
            print(f'[step0 vision] {tag} {mode} total={sum(times)/len(times):.3f}s fwd={sum(fwd_ts)/len(fwd_ts):.3f}s borrow={peaks[-1]:.3f} GiB', flush=True)
            torch.cuda.empty_cache()

@torch.no_grad()
def run_cpu_ref():
    torch.set_num_threads(4)
    paths = make_test_images()
    vt32, pj32, _ = build_ref_modules(torch.float32)
    im = Image.open(paths[2]).convert('RGB')
    pv, isz = preprocess([im])
    feats, ghw = vt32(pv, image_sizes=isz)
    emb = pj32(feats, ghw)
    save_file({'features': feats.contiguous(), 'embeds': emb.contiguous(),
               'image_sizes': isz.contiguous()}, str(VDIR / 'ref_small448_fp32.safetensors'))
    append(dict(kind='step0_vision_ref_fp32_167', image=paths[2].stem,
                features_shape=list(feats.shape), embeds_shape=list(emb.shape),
                embeds_norm=float(emb.float().norm().item())))
    print('CPU FP32 ref saved', emb.shape, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', choices=['gpu', 'cpu'], default='gpu')
    a = ap.parse_args()
    if a.part == 'gpu': run_gpu()
    else: run_cpu_ref()
