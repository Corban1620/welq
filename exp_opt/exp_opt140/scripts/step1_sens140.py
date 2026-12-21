"""exp140 Step 1a: equal 4-bucket Hessian sensitivity pass on cal_sc_nemotron subset (fixed mamba scan).

Streams BF16 hidden states through all 52 layers (4 buckets x WIN_PER_BUCKET windows x
2048 tokens) and computes per-matrix, per-bucket sensitivity tr(W H_b W^T) for every
quantized matrix: 23 Mamba in_proj (gate+BC rows)/out_proj, 6 attention q/k/v/o,
23 shared up/down, and all 23x128 routed expert up/down matrices.  Used by the
min-max domain-fairness allocator under the exact Honkware 3.0bpw layer byte ceiling.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common140 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS,
                                    IN_PROJ_OUT, DT_ROWS, TOP_K, MAMBA_DIM)


def sens_from_H(W, Hlist):
    """W bf16/float [M,N], Hlist list of [N,N] float32 -> list tr(W H_b W^T)."""
    Wf = W.float()
    G = Wf.T @ Wf
    out = [float((G * H).sum().item()) for H in Hlist]
    tr = float(Wf.square().sum().item())
    del Wf, G
    return out, tr


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win-per-bucket', type=int, default=8)
    ap.add_argument('--out', default=str(C.RES / 'step1_sens140.jsonl'))
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    t_all = time.time()
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    cal = np.load(C.CAL / 'cal_sc_nemotron.npz')['tokens']
    wpb = int(args.win_per_bucket)
    assert 1 <= wpb <= 48
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    nwin = len(sel)
    store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    X = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=dev)
    for i, (b, w) in enumerate(sel):
        ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(dev)
        X[i] = F.embedding(ids, emb).to(torch.bfloat16)
    del emb
    store.close_files()
    torch.cuda.empty_cache()
    print(f'[sens139] selected {nwin} windows = {nwin*2048} tokens', flush=True)
    with open(out_path, 'w') as fout:
        def emit(rec):
            fout.write(json.dumps(rec, sort_keys=True) + '\n')
        for L in range(cfg.n_layers):
            tl = time.time()
            raw = store.load_layer(L, device=dev)
            w = canonical_from_raw(raw, L)
            del raw
            typ = cfg.layer_types[L]
            if typ == 'mamba':
                H_in = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev) for _ in range(4)]
                H_out = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=dev) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X[i]
                    h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                    hf = h.float()
                    H_in[b].addmm_(hf.T, hf)
                    scan = mamba_ssd_scan(h, w, cfg)
                    sf = scan.float()
                    H_out[b].addmm_(sf.T, sf)
                    out = F.linear(scan, w['out_proj'])
                    X[i] = x + out
                    del h, hf, scan, sf, out
                W_in = w['in_proj'][:10240]
                s_in, tr_in = sens_from_H(W_in, H_in)
                s_out, tr_out = sens_from_H(w['out_proj'], H_out)
                emit(dict(kind='sens140', layer=L, type=typ, matrix='mamba_in_proj',
                          M=10240, N=HIDDEN, params=10240 * HIDDEN, sensitivity=s_in, traceW2=tr_in))
                emit(dict(kind='sens140', layer=L, type=typ, matrix='mamba_out_proj',
                          M=HIDDEN, N=MAMBA_DIM, params=HIDDEN * MAMBA_DIM, sensitivity=s_out, traceW2=tr_out))
                del H_in, H_out, W_in
            elif typ == 'attention':
                H_in = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev) for _ in range(4)]
                H_o = [torch.zeros(4096, 4096, dtype=torch.float32, device=dev) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X[i]
                    h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                    hf = h.float()
                    H_in[b].addmm_(hf.T, hf)
                    o = attention_o_input(h, w, cfg)
                    of = o.float()
                    H_o[b].addmm_(of.T, of)
                    out = F.linear(o, w['o_proj'])
                    X[i] = x + out
                    del h, hf, o, of, out
                for name, Wm, Hl, M_, N_ in [
                    ('q_proj', w['q_proj'], H_in, 4096, HIDDEN),
                    ('k_proj', w['k_proj'], H_in, 256, HIDDEN),
                    ('v_proj', w['v_proj'], H_in, 256, HIDDEN),
                    ('o_proj', w['o_proj'], H_o, HIDDEN, 4096),
                ]:
                    s, tr = sens_from_H(Wm, Hl)
                    emit(dict(kind='sens140', layer=L, type=typ, matrix=f'attn_{name}',
                              M=M_, N=N_, params=M_ * N_, sensitivity=s, traceW2=tr))
                del H_in, H_o
            elif typ == 'moe':
                H_in = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev) for _ in range(4)]
                H_sd = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=dev) for _ in range(4)]
                h_b = [None] * 4
                topk_idx = [None] * 4
                topk_w = [None] * 4
                shared_out = [None] * 4
                out_flat = [None] * 4
                for b in range(4):
                    idxs = [i for i, (bb, _) in enumerate(sel) if bb == b]
                    xb = X[idxs].reshape(-1, HIDDEN)
                    hb = rms_norm(xb, w['block_norm'], cfg.rms_norm_eps)
                    hf = hb.float()
                    H_in[b].addmm_(hf.T, hf)
                    ti, tw = router_topk(hb, w['gate_w'], w['gate_b'], cfg)
                    topk_idx[b] = ti; topk_w[b] = tw
                    a_s = F.relu(F.linear(hb, w['shared_up'])).square()
                    af = a_s.float()
                    H_sd[b].addmm_(af.T, af)
                    ys = F.linear(a_s, w['shared_down'])
                    shared_out[b] = ys
                    out_flat[b] = torch.zeros(xb.shape[0], HIDDEN, dtype=torch.float32, device=dev)
                    h_b[b] = hb
                    del xb, hf, a_s, af
                # shared sensitivities
                s_su, tr_su = sens_from_H(w['shared_up'], H_in)
                s_sd, tr_sd = sens_from_H(w['shared_down'], H_sd)
                emit(dict(kind='sens140', layer=L, type=typ, matrix='shared_up',
                          M=SHARED_INTER, N=HIDDEN, params=SHARED_INTER * HIDDEN,
                          sensitivity=s_su, traceW2=tr_su))
                emit(dict(kind='sens140', layer=L, type=typ, matrix='shared_down',
                          M=HIDDEN, N=SHARED_INTER, params=HIDDEN * SHARED_INTER,
                          sensitivity=s_sd, traceW2=tr_sd))
                H_down = [torch.zeros(MOE_INTER, MOE_INTER, dtype=torch.float32, device=dev) for _ in range(4)]
                for e in range(N_EXPERTS):
                    Wu = w['expert_up'][e]
                    Wd = w['expert_down'][e]
                    s_up, tr_up = sens_from_H(Wu, H_in)
                    Wdf = Wd.float()
                    Gd = Wdf.T @ Wdf
                    tr_dn = float(Wdf.square().sum().item())
                    del Wdf
                    for b in range(4):
                        H_down[b].zero_()
                        mask = (topk_idx[b] == e)
                        rows, ranks = torch.where(mask)
                        if rows.numel() == 0:
                            continue
                        he = h_b[b].index_select(0, rows)
                        a = F.relu(F.linear(he, Wu)).square()
                        af = a.float()
                        H_down[b].addmm_(af.T, af)
                        ye = F.linear(a, Wd)
                        ew = topk_w[b][rows, ranks].unsqueeze(1)
                        out_flat[b].index_add_(0, rows, ye.float() * ew)
                        del he, a, af, ye, ew
                    s_dn = [float((Gd * H_down[b]).sum().item()) for b in range(4)]
                    del Gd
                    emit(dict(kind='sens140', layer=L, type=typ, matrix=f'expert_up.{e}',
                              M=1920, N=HIDDEN, params=1920 * HIDDEN, active_M=MOE_INTER,
                              sensitivity=s_up, traceW2=tr_up))
                    emit(dict(kind='sens140', layer=L, type=typ, matrix=f'expert_down.{e}',
                              M=HIDDEN, N=1920, params=HIDDEN * 1920, active_N=MOE_INTER,
                              sensitivity=s_dn, traceW2=tr_dn))
                    if e % 32 == 31:
                        print(f'[sens139] L{L:02d} experts {e+1}/128 wall {time.time()-tl:.1f}s', flush=True)
                # update X through BF16 MoE layer
                for b in range(4):
                    idxs = [i for i, (bb, _) in enumerate(sel) if bb == b]
                    xb = X[idxs].reshape(-1, HIDDEN)
                    out = out_flat[b].to(torch.bfloat16) + shared_out[b]
                    X[idxs] = (xb + out).reshape(len(idxs), 2048, HIDDEN)
                    del xb, out
                del H_in, H_sd, H_down, h_b, topk_idx, topk_w, shared_out, out_flat
            else:
                raise ValueError(typ)
            del w
            store.close_files()
            gc.collect(); torch.cuda.empty_cache()
            print(f'[sens139] L{L:02d} {typ:9s} wall {time.time()-tl:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    rec = dict(kind='sens_summary140', layers=cfg.n_layers, win_per_bucket=wpb,
               windows=nwin, tokens=nwin * 2048, buckets=4,
               cal='cal_sc_nemotron', wall_s=round(time.time() - t_all, 1))
    C.append(out_path, rec)
    print('SENS140 DONE', round(time.time() - t_all, 1), flush=True)


if __name__ == '__main__':
    main()
