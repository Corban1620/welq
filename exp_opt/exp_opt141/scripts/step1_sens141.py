"""exp141 Step 1a: 4-bucket sensitivity on cal_sc512_nemotron (exact forward ||W x||^2).

Spine/shared: BF16-stream forward-energy tr(W H_b W^T). Routed experts: per-expert routed-token
Hessian sensitivities for BOTH up and down (fixing exp140's global-H up vs routed-H down mismatch).
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common141 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS)


def fwd_sens(W, X):
    Wf = W.float(); Xf = X.float()
    Y = Xf @ Wf.T
    s = float(Y.square().sum().item())
    tr = float(Wf.square().sum().item())
    return s, tr


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win-per-bucket', type=int, default=8)
    ap.add_argument('--out', default=str(C.RES / 'step1_sens141.jsonl'))
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists(): out_path.unlink()
    t_all = time.time(); cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    cal = np.load(C.CAL / 'cal_mix_nemotron.npz')['tokens']
    wpb = int(args.win_per_bucket); assert 1 <= wpb <= 55
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    nwin = len(sel); store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    X = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=dev)
    for i, (b, w) in enumerate(sel):
        ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(dev)
        X[i] = F.embedding(ids, emb).to(torch.bfloat16)
    del emb; store.close_files(); torch.cuda.empty_cache()
    print(f'[sens141] selected {nwin} windows = {nwin*2048} tokens', flush=True)
    with open(out_path, 'w') as fout:
        def emit(rec): fout.write(json.dumps(rec, sort_keys=True) + '\n')
        for L in range(cfg.n_layers):
            tl = time.time(); raw = store.load_layer(L, device=dev); w = canonical_from_raw(raw, L); del raw
            typ = cfg.layer_types[L]
            if typ == 'mamba':
                s_in = [0.0]*4; s_out = [0.0]*4; tr_in = tr_out = 0.0
                for i, (b, _) in enumerate(sel):
                    x = X[i]; h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                    hf = h.float()
                    Y = hf @ w['in_proj'][:10240].float().T
                    s_in[b] += float(Y.square().sum().item())
                    scan = mamba_ssd_scan(h, w, cfg); sf = scan.float()
                    Yo = sf @ w['out_proj'].float().T
                    s_out[b] += float(Yo.square().sum().item())
                    out = F.linear(scan, w['out_proj']); X[i] = x + out
                    del h, hf, Y, scan, sf, Yo, out
                tr_in = float(w['in_proj'][:10240].float().square().sum().item())
                tr_out = float(w['out_proj'].float().square().sum().item())
                emit(dict(kind='sens141', layer=L, type=typ, matrix='mamba_in_proj', M=10240, N=HIDDEN,
                          params=10240*HIDDEN, sensitivity=s_in, traceW2=tr_in))
                emit(dict(kind='sens141', layer=L, type=typ, matrix='mamba_out_proj', M=HIDDEN, N=MAMBA_DIM,
                          params=HIDDEN*MAMBA_DIM, sensitivity=s_out, traceW2=tr_out))
                del w
            elif typ == 'attention':
                s_map = {nm: [0.0]*4 for nm in ('q_proj','k_proj','v_proj','o_proj')}
                for i, (b, _) in enumerate(sel):
                    x = X[i]; h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps); hf = h.float()
                    for nm in ('q_proj','k_proj','v_proj'):
                        Y = hf @ w[nm].float().T; s_map[nm][b] += float(Y.square().sum().item())
                    o = attention_o_input(h, w, cfg); of = o.float()
                    Yo = of @ w['o_proj'].float().T; s_map['o_proj'][b] += float(Yo.square().sum().item())
                    out = F.linear(o, w['o_proj']); X[i] = x + out
                    del h, hf, o, of, Yo, out
                dims = {'q_proj':(4096,HIDDEN),'k_proj':(256,HIDDEN),'v_proj':(256,HIDDEN),'o_proj':(HIDDEN,4096)}
                for nm in ('q_proj','k_proj','v_proj','o_proj'):
                    M_,N_ = dims[nm]; tr = float(w[nm].float().square().sum().item())
                    emit(dict(kind='sens141', layer=L, type=typ, matrix=f'attn_{nm}', M=M_, N=N_,
                              params=M_*N_, sensitivity=s_map[nm], traceW2=tr))
                del w
            elif typ == 'moe':
                h_b = [None]*4; ti = [None]*4; tw = [None]*4; shared_out = [None]*4; out_flat = [None]*4
                s_su = [0.0]*4; s_sd = [0.0]*4
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb)
                    xb = X[sl].reshape(-1, HIDDEN)
                    hb = rms_norm(xb, w['block_norm'], cfg.rms_norm_eps); hf = hb.float()
                    Ysu = hf @ w['shared_up'].float().T; s_su[b] = float(Ysu.square().sum().item())
                    ti_b, tw_b = router_topk(hb, w['gate_w'], w['gate_b'], cfg)
                    ti[b] = ti_b; tw[b] = tw_b
                    a_s = F.relu(Ysu).square()
                    Ysd = a_s @ w['shared_down'].float().T; s_sd[b] = float(Ysd.square().sum().item())
                    ys = Ysd.to(torch.bfloat16); shared_out[b] = ys
                    out_flat[b] = torch.zeros(xb.shape[0], HIDDEN, dtype=torch.float32, device=dev)
                    h_b[b] = hb
                    del xb, hf, Ysu, a_s, Ysd
                emit(dict(kind='sens141', layer=L, type=typ, matrix='shared_up', M=SHARED_INTER, N=HIDDEN,
                          params=SHARED_INTER*HIDDEN, sensitivity=s_su,
                          traceW2=float(w['shared_up'].float().square().sum().item())))
                emit(dict(kind='sens141', layer=L, type=typ, matrix='shared_down', M=HIDDEN, N=SHARED_INTER,
                          params=HIDDEN*SHARED_INTER, sensitivity=s_sd,
                          traceW2=float(w['shared_down'].float().square().sum().item())))
                for e in range(N_EXPERTS):
                    Wu = w['expert_up'][e]; Wd = w['expert_down'][e]
                    Wuf = Wu.float(); Wdf = Wd.float()
                    s_up = [0.0]*4; s_dn = [0.0]*4
                    for b in range(4):
                        rows, ranks = torch.where(ti[b] == e)
                        if rows.numel() == 0: continue
                        he = h_b[b].index_select(0, rows).float()
                        yu = he @ Wuf.T
                        s_up[b] = float(yu.square().sum().item())
                        a = F.relu(yu).square()
                        yd = a @ Wdf.T
                        s_dn[b] = float(yd.square().sum().item())
                        ew = tw[b][rows, ranks].unsqueeze(1)
                        out_flat[b].index_add_(0, rows, yd * ew)
                        del he, yu, a, yd, ew
                    emit(dict(kind='sens141', layer=L, type=typ, matrix=f'expert_up.{e}',
                              M=1920, N=HIDDEN, params=1920*HIDDEN, active_M=MOE_INTER,
                              sensitivity=s_up, traceW2=float(Wuf.square().sum().item())))
                    emit(dict(kind='sens141', layer=L, type=typ, matrix=f'expert_down.{e}',
                              M=HIDDEN, N=1920, params=HIDDEN*1920, active_N=MOE_INTER,
                              sensitivity=s_dn, traceW2=float(Wdf.square().sum().item())))
                    if e % 32 == 31:
                        print(f'[sens141] L{L:02d} experts {e+1}/128 wall {time.time()-tl:.1f}s', flush=True)
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb)
                    xb = X[sl].reshape(-1, HIDDEN)
                    out = out_flat[b].to(torch.bfloat16) + shared_out[b]
                    X[sl] = (xb + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
                    del xb, out
                del h_b, ti, tw, shared_out, out_flat, w
            else:
                raise ValueError(typ)
            store.close_files(); gc.collect(); torch.cuda.empty_cache()
            print(f'[sens141] L{L:02d} {typ:9s} wall {time.time()-tl:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    rec = dict(kind='sens_summary141', layers=cfg.n_layers, win_per_bucket=wpb, windows=nwin,
               tokens=nwin*2048, buckets=4, cal='cal_mix_nemotron', wall_s=round(time.time()-t_all, 1))
    C.append(out_path, rec)
    print('SENS141 DONE', round(time.time()-t_all, 1), flush=True)

if __name__ == '__main__':
    main()
