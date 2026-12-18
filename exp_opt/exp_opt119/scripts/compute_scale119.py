"""exp119: compute zero-byte post-hoc Delta scale correction for every packed v118 matrix
(per-expert gate_up/down and dense WELQ matrices) minimizing unweighted weight MSE against
the base BF16 weights: alpha = <W_ref, W_q> / <W_q, W_q>. Writes a compact JSON sidecar."""
from __future__ import annotations
import sys, os, json, time, gc, argparse, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
import numpy as np, torch
from safetensors import safe_open
from packed118 import CKPT, BASE, decode_welq_packed_to_bf16, decode_int8_packed
from forensic119_lib import decode_layer_state_lowmem

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'exp_opt/exp_opt119/work/delta_scale_unweighted.json'))
    ap.add_argument('--layers', default='0-39')
    args = ap.parse_args()
    layers = []
    for p in args.layers.split(','):
        if '-' in p:
            a, b = p.split('-'); layers.extend(range(int(a), int(b) + 1))
        else: layers.append(int(p))
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    spec = dict(kind='delta_scale_unweighted119', dense={}, experts={})
    t0 = time.time()
    for L in layers:
        ld = torch.load(str(CKPT / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        sd = decode_layer_state_lowmem(ld, device='cuda:0', exp_bs=8)
        dense = {}
        for rel, e in ld['tensors'].items():
            if e['kind'] != 'welq': continue
            ref = None
            k = f'model.language_model.layers.{L}.{rel}'
            with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
                ref = fh.get_tensor(k).float()
            wq = sd[rel].float()
            if wq.shape[0] == 1 and tuple(wq.shape[1:]) == tuple(ref.shape): wq = wq[0]
            assert tuple(wq.shape) == tuple(ref.shape), (rel, wq.shape, ref.shape)
            num = float((ref * wq).sum()); den = float((wq * wq).sum())
            alpha = num / max(den, 1e-30)
            dense[rel] = round(float(alpha), 7)
            del ref, wq
        spec['dense'][str(L)] = dense
        # experts
        gu_ref = None; dn_ref = None
        exp_spec = {}
        for rel, key, shp in [('gateup', 'mlp.experts.gate_up_proj', (256, 1024, 2048)),
                              ('down', 'mlp.experts.down_proj', (256, 2048, 512))]:
            k = f'model.language_model.layers.{L}.{key}'
            with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
                ref = fh.get_tensor(k).float()  # [256,...]
            wq = sd[key].float()
            alphas = []
            for e in range(256):
                num = float((ref[e] * wq[e]).sum()); den = float((wq[e] * wq[e]).sum())
                alphas.append(round(num / max(den, 1e-30), 7))
            exp_spec[rel] = alphas
            del ref, wq
        spec['experts'][str(L)] = {'gateup': exp_spec['gateup'], 'down': exp_spec['down']}
        print('layer', L, 'dense_alpha', {k: round(v, 5) for k, v in dense.items()},
              'gu mean/min/max', round(float(np.mean(exp_spec['gateup'])),5), round(min(exp_spec['gateup']),5), round(max(exp_spec['gateup']),5),
              'dn mean/min/max', round(float(np.mean(exp_spec['down'])),5), round(min(exp_spec['down']),5), round(max(exp_spec['down']),5),
              'elapsed %.0fs' % (time.time() - t0), flush=True)
        del sd, ld
        gc.collect(); torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(spec, sort_keys=True))
    print('wrote', args.out, 'bytes', Path(args.out).stat().st_size, flush=True)

if __name__ == '__main__':
    main()
