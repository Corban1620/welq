"""exp138 Step 1a: per-matrix Hessian sensitivity tr(W H W^T) on cal_bal_muse.

Fast L0+L26-style spread check generalized to all 52 layers on a stratified 4x4=16
window (32,768-token) subset of cal_bal_muse; each layer loads BF16 weights once,
propagates hidden states through all 16 windows and accumulates the four dense Hessians
(x1 for q/k/v/attn_gate, o_in for o, x2 for mlp gate/up, d_in for mlp down).
Writes per-matrix records; allocation is computed by allocate138.py.
"""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import numpy as np, torch
import common138 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, load_bf16_layer, layer_forward,
    rms_norm_weightless, EMBED_KEY, NORM_KEYS, PROJ_KEYS)

SHAPES = {  # [M, N] row-major HF linear weight
    'q': (4096, 6656), 'k': (256, 6656), 'v': (256, 6656), 'agate': (4096, 6656),
    'o': (6656, 4096), 'mgate': (19968, 6656), 'mup': (19968, 6656), 'mdown': (6656, 19968),
}
HKEY = {'q': 'x1', 'k': 'x1', 'v': 'x1', 'agate': 'x1', 'o': 'o_in',
        'mgate': 'x2', 'mup': 'x2', 'mdown': 'd_in'}


def main():
    out = C.RES / 'step1_sens138.jsonl'
    if out.exists():
        out.unlink()
    snap = C.find_snap(C.BF16_SNAP)
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    cal = np.load(C.CAL / 'cal_bal_muse.npz')['tokens']  # [4,32,2048]
    # 4 windows per bucket = 16 windows = 32768 tokens
    sel = [(b, w) for b in range(4) for w in range(4)]
    seqs = [torch.from_numpy(cal[b, w].astype(np.int64)) for (b, w) in sel]
    st = MuseHFStore(snap, device=dev)
    emb = st.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    hidden = []
    for sq in seqs:
        x = torch.nn.functional.embedding(sq.to(dev), emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps)
        hidden.append(x)
    del emb
    pos = torch.arange(2048, device=dev, dtype=torch.long)
    t_all = time.time()
    with open(out, 'w') as fout:
        for L in range(cfg.n_layers):
            t0 = time.time()
            w = load_bf16_layer(st, L, device=dev, dtype=None)
            w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
            acc = {
                'x1': torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
                'o_in': torch.zeros(4096, 4096, dtype=torch.float32, device=dev),
                'x2': torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
                'd_in': torch.zeros(19968, 19968, dtype=torch.float32, device=dev),
            }
            new_hidden = []
            for i, x in enumerate(hidden):
                y = layer_forward(x, w, cfg, L, pos, accum=acc)
                new_hidden.append(y)
            hidden = new_hidden
            # compute trace(W H W^T) for each matrix
            for name in SHAPES:
                W = w[name]
                H = acc[HKEY[name]]
                Wf = W.float()
                tmp = torch.mm(Wf, H)
                S = float((tmp * Wf).sum().item())
                del tmp, Wf
                rec = dict(kind='sens138', layer=L, matrix=name, M=W.shape[0], N=W.shape[1],
                           params=int(W.shape[0] * W.shape[1]), sensitivity=S,
                           traceW2=float((W.float().square().sum()).item()),
                           layer_type=cfg.layer_types[L],
                           phi=float(f'{(S / max(1.0, (W.float().square().sum().item()))):.9g}'))
                fout.write(json.dumps(rec, sort_keys=True) + '\n')
                fout.flush()
            del w, acc, new_hidden
            gc.collect(); torch.cuda.empty_cache()
            print(f'[sens138] L{L:02d} wall {time.time()-t0:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    del st, hidden
    C.append(out, dict(kind='sens_summary138', layers=cfg.n_layers, windows=len(sel),
                       tokens=len(sel) * 2048, wall_s=round(time.time() - t_all, 1),
                       cal_subset='4 windows/bucket (4 buckets x 4 x 2048 = 32,768 tokens)'))
    print('SENS138 DONE', round(time.time() - t_all, 1), flush=True)


if __name__ == '__main__':
    main()
