"""exp151 Step 1a: BF16 calibration sensitivity + true-MSE energy + H_head.

Uses zero-leakage cal_sc_cascade3 (4 buckets x 8 windows x 2048 = 65,536 tokens).
For every spine/shared matrix and every one of 5,888 routed expert matrices:
  trH = sum_t ||x_t||^2 (input Hessian trace over routed tokens for experts)
  meanW2 = mean(W.bf16^2)
  S_true_mse = meanW2 * trH   (isotropic-error expected output MSE energy)
Also records exact BF16 forward output energy and saves final H_head for lm_head build.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common151 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win-per-bucket', type=int, default=8)
    args = ap.parse_args()
    out = C.RES / 'step1_sens151.jsonl'
    if out.exists(): out.unlink()
    t_all = time.time(); dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None, 'BF16 pull not complete'
    cal = np.load(C.CAL_NPZ)['tokens']
    wpb = int(args.win_per_bucket); assert 1 <= wpb <= 63
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    nwin = len(sel); store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    X = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=dev)
    for i, (b, w) in enumerate(sel):
        ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(dev)
        X[i] = F.embedding(ids, emb).to(torch.bfloat16)
    del emb; store.close_files(); torch.cuda.empty_cache()
    print(f'[sens151] {nwin} windows tokens {nwin*2048}', flush=True)
    H_head = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev)
    with open(out, 'w') as fout:
        def emit(rec): fout.write(json.dumps(rec, sort_keys=True) + '\n')
        for L in range(cfg.n_layers):
            tl = time.time(); raw = store.load_layer(L, device=dev)
            w = canonical_from_raw(raw, L); del raw
            typ = cfg.layer_types[L]
            if typ == 'mamba':
                s_in = [0.0]*4; s_out = [0.0]*4; tr_h = [0.0]*4; tr_scan = [0.0]*4
                for i, (b, _) in enumerate(sel):
                    x = X[i]; h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps); hf = h.float()
                    tr_h[b] += float(hf.square().sum().item())
                    Y = hf @ w['in_proj'][:10240].float().T
                    s_in[b] += float(Y.square().sum().item())
                    scan = mamba_ssd_scan(h, w, cfg); sf = scan.float()
                    tr_scan[b] += float(sf.square().sum().item())
                    Yo = sf @ w['out_proj'].float().T
                    s_out[b] += float(Yo.square().sum().item())
                    outy = F.linear(scan, w['out_proj']); X[i] = x + outy
                    del h, hf, Y, scan, sf, Yo, outy
                for nm, M_, N_, trs, sens in (
                        ('mamba_in_proj', 10240, HIDDEN, tr_h, s_in),
                        ('mamba_out_proj', HIDDEN, 4096, tr_scan, s_out)):
                    Wf = (w['in_proj'][:10240] if nm == 'mamba_in_proj' else w['out_proj']).float()
                    meanW2 = float(Wf.square().mean().item())
                    tr_total = float(sum(trs))
                    emit(dict(kind='sens151_matrix', layer=L, type=typ, name=nm, M=M_, N=N_, params=M_*N_,
                              group='spine', meanW2=meanW2, trH_buckets=trs, trH=tr_total,
                              true_mse=meanW2 * tr_total, exact_out_energy_buckets=sens,
                              exact_out_energy=float(sum(sens)), traceW2=float(Wf.square().sum().item())))
                    del Wf
                del w
            elif typ == 'attention':
                tr_h = [0.0]*4; tr_o = [0.0]*4
                s_map = {nm: [0.0]*4 for nm in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}
                for i, (b, _) in enumerate(sel):
                    x = X[i]; h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps); hf = h.float()
                    tr_h[b] += float(hf.square().sum().item())
                    for nm in ('q_proj', 'k_proj', 'v_proj'):
                        Y = hf @ w[nm].float().T; s_map[nm][b] += float(Y.square().sum().item())
                    o = attention_o_input(h, w, cfg); of = o.float()
                    tr_o[b] += float(of.square().sum().item())
                    Yo = of @ w['o_proj'].float().T; s_map['o_proj'][b] += float(Yo.square().sum().item())
                    outy = F.linear(o, w['o_proj']); X[i] = x + outy
                    del h, hf, o, of, Yo, outy
                dims = {'q_proj': (4096, HIDDEN), 'k_proj': (256, HIDDEN), 'v_proj': (256, HIDDEN),
                        'o_proj': (HIDDEN, 4096)}
                for nm in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                    M_, N_ = dims[nm]; Wf = w[nm].float(); meanW2 = float(Wf.square().mean().item())
                    trs = tr_o if nm == 'o_proj' else tr_h
                    tr_total = float(sum(trs))
                    emit(dict(kind='sens151_matrix', layer=L, type=typ, name='attn_' + nm,
                              M=M_, N=N_, params=M_*N_, group='spine', meanW2=meanW2,
                              trH_buckets=trs, trH=tr_total, true_mse=meanW2 * tr_total,
                              exact_out_energy_buckets=s_map[nm],
                              exact_out_energy=float(sum(s_map[nm])),
                              traceW2=float(Wf.square().sum().item())))
                    del Wf
                del w
            elif typ == 'moe':
                tr_h = [0.0]*4; tr_su = [0.0]*4; tr_su_out = [0.0]*4
                s_su = [0.0]*4; s_sd = [0.0]*4
                h_b = [None]*4; ti = [None]*4; tw = [None]*4
                shared_out = [None]*4; out_flat = [None]*4
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb); xb = X[sl].reshape(-1, HIDDEN)
                    hb = rms_norm(xb, w['block_norm'], cfg.rms_norm_eps); hf = hb.float()
                    tr_h[b] = float(hf.square().sum().item())
                    Ysu = hf @ w['shared_up'].float().T; s_su[b] = float(Ysu.square().sum().item())
                    ti_b, tw_b = router_topk(hb, w['gate_w'], w['gate_b'], cfg)
                    ti[b] = ti_b; tw[b] = tw_b
                    a_s = F.relu(Ysu).square(); af = a_s.float()
                    tr_su[b] = float(af.square().sum().item())
                    Ysd = af @ w['shared_down'].float().T; s_sd[b] = float(Ysd.square().sum().item())
                    shared_out[b] = Ysd.to(torch.bfloat16)
                    out_flat[b] = torch.zeros(xb.shape[0], HIDDEN, dtype=torch.float32, device=dev)
                    h_b[b] = hb
                    del xb, hf, Ysu, a_s, af, Ysd
                for nm, M_, N_, trs, sens, Wmat in (
                        ('shared_up', SHARED_INTER, HIDDEN, tr_h, s_su, w['shared_up']),
                        ('shared_down', HIDDEN, SHARED_INTER, tr_su, s_sd, w['shared_down'])):
                    Wf = Wmat.float(); meanW2 = float(Wf.square().mean().item()); tr_total = float(sum(trs))
                    emit(dict(kind='sens151_matrix', layer=L, type=typ, name=nm, M=M_, N=N_, params=M_*N_,
                              group='spine', meanW2=meanW2, trH_buckets=trs, trH=tr_total,
                              true_mse=meanW2 * tr_total, exact_out_energy_buckets=sens,
                              exact_out_energy=float(sum(sens)), traceW2=float(Wf.square().sum().item())))
                    del Wf
                # routed experts: per-expert routed Hessian traces for up and down
                for e in range(N_EXPERTS):
                    Wu = w['expert_up'][e]; Wd = w['expert_down'][e]
                    Wuf = Wu.float(); Wdf = Wd.float()
                    tr_up = [0.0]*4; tr_dn = [0.0]*4; s_up = [0.0]*4; s_dn = [0.0]*4
                    for b in range(4):
                        rows, ranks = torch.where(ti[b] == e)
                        if rows.numel() == 0:
                            continue
                        he = h_b[b].index_select(0, rows); hef = he.float()
                        tr_up[b] = float(hef.square().sum().item())
                        yu = hef @ Wuf.T; s_up[b] = float(yu.square().sum().item())
                        a = F.relu(yu).square(); tr_dn[b] = float(a.square().sum().item())
                        yd = a @ Wdf.T; s_dn[b] = float(yd.square().sum().item())
                        ew = tw[b][rows, ranks].unsqueeze(1)
                        out_flat[b].index_add_(0, rows, yd * ew)
                        del he, hef, yu, a, yd, ew
                    WmeanU = float(Wuf.square().mean().item()); WmeanD = float(Wdf.square().mean().item())
                    emit(dict(kind='sens151_matrix', layer=L, type=typ, name=f'expert_up.{e}',
                              M=1920, N=HIDDEN, params=1920*HIDDEN, group='expert', expert=e, direction='up',
                              active_M=MOE_INTER, meanW2=WmeanU, trH_buckets=tr_up, trH=float(sum(tr_up)),
                              true_mse=WmeanU * float(sum(tr_up)), exact_out_energy_buckets=s_up,
                              exact_out_energy=float(sum(s_up)), traceW2=float(Wuf.square().sum().item())))
                    emit(dict(kind='sens151_matrix', layer=L, type=typ, name=f'expert_down.{e}',
                              M=HIDDEN, N=1920, params=HIDDEN*1920, group='expert', expert=e, direction='down',
                              active_N=MOE_INTER, meanW2=WmeanD, trH_buckets=tr_dn, trH=float(sum(tr_dn)),
                              true_mse=WmeanD * float(sum(tr_dn)), exact_out_energy_buckets=s_dn,
                              exact_out_energy=float(sum(s_dn)), traceW2=float(Wdf.square().sum().item())))
                    del Wuf, Wdf
                    if e % 32 == 31:
                        print(f'[sens151] L{L:02d} experts {e+1}/128 wall {time.time()-tl:.1f}s', flush=True)
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb); xb = X[sl].reshape(-1, HIDDEN)
                    outy = out_flat[b].to(torch.bfloat16) + shared_out[b]
                    X[sl] = (xb + outy).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
                    del xb, outy
                del h_b, ti, tw, shared_out, out_flat, w
                gc.collect(); torch.cuda.empty_cache()
            else:
                raise ValueError(typ)
            store.close_files(); gc.collect(); torch.cuda.empty_cache()
            print(f'[sens151] L{L:02d} {typ:9s} wall {time.time()-tl:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    # H_head from BF16 final_norm normalized last hidden states
    fn = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
    for i in range(nwin):
        hn = rms_norm(X[i], fn, cfg.rms_norm_eps).float()
        H_head.addmm_(hn.T, hn); del hn
    H_head = 0.5 * (H_head + H_head.T)
    torch.save(dict(H=H_head.cpu(), tokens=int(nwin*2048), windows=int(nwin),
                    win_per_bucket=int(wpb), cal_tokens_sha256=C.cal_manifest().get('tokens_sha256')),
               str(C.WORK / 'H_head151.pt'))
    rec = dict(kind='sens_summary151', layers=cfg.n_layers, windows=int(nwin), tokens=int(nwin*2048),
               win_per_bucket=int(wpb), cal='cal_sc_cascade3', H_head_file='H_head151.pt',
               H_head_trace=float(H_head.trace().item()), wall_s=round(time.time() - t_all, 1))
    C.append(out, rec)
    print('SENS151 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
