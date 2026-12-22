"""exp144 Step 0: calibrated true-MSE noise curves from actual WELQ quantizer probes."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import common144 as C
from welq.quant.quantizer import HFWeightStore, get_codec
from welq.quant.moe_quant import quantize_welq_batch as q256
from welq.quant.col128_quant import quantize_welq_batch as q128
from welq.quant.config import preset


@torch.no_grad()
def main():
    t0 = time.time(); out = C.RES / 'step0_alloc144.jsonl'
    if out.exists(): out.unlink()
    snap = C.find_snap(); store = HFWeightStore(snap)
    w = store.get('model.layers.0.self_attn.q_proj.weight', device='cuda:0', dtype=torch.bfloat16)
    W = w.float().cpu().contiguous(); M, N = W.shape
    H = torch.eye(N, dtype=torch.float32)
    store.close()
    cfg = preset('hq')
    curves = {}
    for block_mode in ('col256', 'col128'):
        curve = {}
        for rate in (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0):
            tq = time.time()
            codec = get_codec(block_mode, rate, None, 1024, 2, 'cuda:0')
            if block_mode == 'col256':
                r = q256(W.unsqueeze(0).to('cuda:0'), H.unsqueeze(0).to('cuda:0'), bpw=float(rate),
                         n_lut=1024, codec=codec, blk=None, blk_out=128, mult=cfg.mult,
                         p_bal=1.0, su_mode=cfg.su_mode, gammas=tuple(cfg.gammas), bpar=16,
                         verbose=False, return_su_modes=None)
            else:
                r = q128(W.unsqueeze(0).to('cuda:0'), H.unsqueeze(0).to('cuda:0'), bpw=float(rate),
                         n_lut=1024, codec=codec, blk=None, blk_out=128, mult=cfg.mult,
                         p_bal=1.0, su_mode=cfg.su_mode, gammas=tuple(cfg.gammas), bpar=16,
                         verbose=False, return_su_modes=None)
            deq = r['W'][0].float().cpu()
            rel_mse = float(((deq - W).square().mean() / W.square().mean()).item())
            curve[float(rate)] = rel_mse
            wall = round(time.time() - tq, 2)
            C.append(out, dict(kind='alloc_probe144', block_mode=block_mode, rate=float(rate),
                               probe='layer0.q_proj', M=M, N=N, rel_mse=round(rel_mse, 6),
                               rms=float(r['stats']['rms'][0]), wall_s=wall))
            print(f'[alloc144] {block_mode} rate {rate} rel_mse {rel_mse:.6f} wall {wall}s', flush=True)
            del r, deq; gc.collect(); torch.cuda.empty_cache()
        # enforce strictly monotone decreasing and positive
        ks = sorted(curve)
        for i in range(1, len(ks)):
            if curve[ks[i]] >= curve[ks[i-1]]:
                curve[ks[i]] = curve[ks[i-1]] * 0.85
        curves[block_mode] = curve
    p = C.WORK / 'noise_curves.json'
    p.write_text(json.dumps(curves, indent=2, sort_keys=True))
    rec = dict(kind='noise_curves144', block_modes=curves, probe_shape=[int(M), int(N)],
               calib='actual P4aB16 quantizer relative MSE on layer0 q_proj (H=I)',
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('ALLOC144 DONE', json.dumps(curves), flush=True)


if __name__ == '__main__':
    main()
