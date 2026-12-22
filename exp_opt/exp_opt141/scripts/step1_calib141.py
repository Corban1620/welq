"""exp141 Step 1b: calibrate per-rate H-weighted relative MSE on cal_sc512_nemotron samples."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common141 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    layer_forward, HIDDEN, MOE_INTER, SHARED_INTER, N_EXPERTS)
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0
from welq.quant.nemotron_packed import pack_int6_rows, unpack_int6_rows

RATES = (2.25, 2.5, 2.75, 3.0, 3.5)


def hrel(W_hat, W, H):
    E = (W_hat.float() - W.float()).to(H.device)
    num = torch.sum((E @ H) * E).item()
    den = torch.sum((W.float().to(H.device) @ H) * W.float().to(H.device)).item()
    return float(num / max(den, 1e-30))


def int8_rows_cpu(W):
    Wf = W.float(); amax = Wf.abs().amax(dim=1, keepdim=True)
    sc = (amax / 127.0).clamp_min(1e-12).half()
    q = torch.round(Wf / sc.float().clamp_min(1e-12)).clamp(-127, 127).to(torch.int8)
    deq = (q.float() * sc.float()).to(torch.bfloat16)
    return deq


@torch.no_grad()
def main():
    out = C.RES / 'step1_calib141.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time(); torch.set_grad_enabled(False)
    dev = torch.device('cuda:0'); cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL / 'cal_sc512_nemotron.npz')['tokens']
    wpb = 4; nwin = 16
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    X = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=dev)
    for i, (b, w) in enumerate(sel):
        ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(dev)
        X[i] = F.embedding(ids, emb).to(torch.bfloat16)
    del emb; store.close_files(); torch.cuda.empty_cache()
    samples = {}
    # layer 0 mamba in_proj Hessian
    raw = store.load_layer(0, device=dev); w = canonical_from_raw(raw, 0); del raw
    H_in = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev)
    for i in range(nwin):
        x = X[i]; h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps); hf = h.float()
        H_in.addmm_(hf.T, hf)
        scan = mamba_ssd_scan(h, w, cfg); X[i] = x + F.linear(scan, w['out_proj'])
        del h, hf, scan
    samples['mamba_in_proj_L0'] = (w['in_proj'][:10240].float().cpu(), H_in.cpu(), 'spine')
    store.close_files(); del w; gc.collect(); torch.cuda.empty_cache()
    # layer 1 MoE expert 0 H_up/H_down + full BF16 update
    raw = store.load_layer(1, device=dev); w = canonical_from_raw(raw, 1); del raw
    H_up = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev)
    H_dn = torch.zeros(MOE_INTER, MOE_INTER, dtype=torch.float32, device=dev)
    H_su = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev)
    for b in range(4):
        sl = slice(b*wpb, (b+1)*wpb)
        xb = X[sl].reshape(-1, HIDDEN); hb = rms_norm(xb, w['block_norm'], cfg.rms_norm_eps)
        hf = hb.float(); H_su.addmm_(hf.T, hf)
        ti, tw = router_topk(hb, w['gate_w'], w['gate_b'], cfg)
        rows, ranks = torch.where(ti == 0)
        if rows.numel():
            he = hb.index_select(0, rows).float(); H_up.addmm_(he.T, he)
            yu = he @ w['expert_up'][0].float().T
            a = F.relu(yu).square(); H_dn.addmm_(a.T, a)
            del he, yu, a
        # full BF16 MoE update for X
        out_flat = torch.zeros(xb.shape[0], HIDDEN, dtype=torch.float32, device=dev)
        for e in range(N_EXPERTS):
            re, rk = torch.where(ti == e)
            if re.numel() == 0: continue
            he = hb.index_select(0, re)
            a = F.relu(F.linear(he, w['expert_up'][e])).square()
            ye = F.linear(a, w['expert_down'][e])
            ew = tw[re, rk].unsqueeze(1)
            out_flat.index_add_(0, re, ye.float() * ew)
            del he, a, ye, ew
        a_s = F.relu(F.linear(hb, w['shared_up'])).square()
        ys = F.linear(a_s, w['shared_down'])
        X[sl] = (xb + out_flat.to(torch.bfloat16) + ys).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
        del xb, hb, hf, ti, tw, out_flat, a_s, ys
    Wu_pad = torch.zeros(1920, HIDDEN, dtype=torch.float32)
    Wu_pad[:MOE_INTER] = w['expert_up'][0].float().cpu()
    Wd_pad = torch.zeros(HIDDEN, 1920, dtype=torch.float32)
    Wd_pad[:, :MOE_INTER] = w['expert_down'][0].float().cpu()
    H_dn_pad = torch.zeros(1920, 1920, dtype=torch.float32)
    H_dn_pad[:MOE_INTER, :MOE_INTER] = H_dn.cpu()
    dmean = H_dn.diagonal().mean().clamp_min(1e-12).cpu()
    H_dn_pad[MOE_INTER:, MOE_INTER:] = torch.eye(64) * (dmean * 1e-2)
    samples['expert_up_L1_e0'] = (Wu_pad, H_up.cpu(), 'expert')
    samples['expert_down_L1_e0'] = (Wd_pad, H_dn_pad, 'expert')
    samples['shared_up_L1'] = (w['shared_up'].float().cpu(), H_su.cpu(), 'spine')
    store.close_files(); del w; gc.collect(); torch.cuda.empty_cache()
    # layers 2..4 update, layer 5 attention q Hessian
    for L in range(2, 5):
        raw = store.load_layer(L, device=dev); w = canonical_from_raw(raw, L); del raw
        for i in range(nwin): X[i] = layer_forward(X[i], w, cfg, L)
        store.close_files(); del w; gc.collect(); torch.cuda.empty_cache()
    raw = store.load_layer(5, device=dev); w = canonical_from_raw(raw, 5); del raw
    H_q = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=dev)
    for i in range(nwin):
        x = X[i]; h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps); hf = h.float()
        H_q.addmm_(hf.T, hf)
        o = attention_o_input(h, w, cfg); X[i] = x + F.linear(o, w['o_proj'])
        del h, hf, o
    samples['attn_q_L5'] = (w['q_proj'].float().cpu(), H_q.cpu(), 'spine')
    store.close_files(); del w; gc.collect(); torch.cuda.empty_cache()
    codecs = {}
    recs = []
    for name, (Wcpu, Hcpu, cat) in samples.items():
        M, N = Wcpu.shape; W = Wcpu.unsqueeze(0).to(dev).contiguous(); H = Hcpu.unsqueeze(0).to(dev).contiguous()
        per = {}
        for r in RATES:
            if r not in codecs:
                codecs[r] = Col128Codec(r, None, n_lut=1024, device=str(dev), build_dir=str(C.WORK / 'extbuild_viterbi141'), tb_mode=2)
            tq = time.time()
            res = quantize_welq_batch(W, H, bpw=float(r), n_lut=1024, codec=codecs[r], mult=1.04,
                                      gammas=GAM_R0, bpar=16, su_mode='blend05', blk=128, blk_out=128)
            rel = hrel(res['W'][0], Wcpu, Hcpu.to(dev))
            st = res['stats']; rms = float(st['rms'][0]); wall = round(time.time()-tq, 2)
            per[str(r)] = dict(rel_mse=rel, rms=rms, wall_s=wall)
            recs.append(dict(kind='calib_rate141', matrix=name, category=cat, M=M, N=N, rate=r,
                             rel_mse=rel, rms=rms, wall_s=wall))
            print(f'[calib141] {name} rate {r} rel_mse {rel:.5f} rms {rms:.4f} wall {wall}s', flush=True)
            del res; gc.collect(); torch.cuda.empty_cache()
        # spine int6/int8 sample
        if cat == 'spine' and name in ('mamba_in_proj_L0','attn_q_L5'):
            Wc = Wcpu.to(torch.bfloat16)
            p6, s6, _ = pack_int6_rows(Wc)
            deq6 = unpack_int6_rows(p6, s6).float()
            rel6 = hrel(deq6, Wcpu, Hcpu.to(dev))
            deq8 = int8_rows_cpu(Wc).float()
            rel8 = hrel(deq8, Wcpu, Hcpu.to(dev))
            per['int6_rel_mse'] = rel6; per['int8_rel_mse'] = rel8
            recs.append(dict(kind='calib_spine141', matrix=name, category='spine', M=M, N=N,
                             int6_rel_mse=rel6, int8_rel_mse=rel8))
            print(f'[calib141] {name} int6 {rel6:.5f} int8 {rel8:.5f}', flush=True)
        del W, H
    # aggregate per-rate median relMSE over matrices
    agg = {}
    for r in RATES:
        vals = [x['rel_mse'] for x in recs if x.get('kind') == 'calib_rate141' and float(x['rate']) == r]
        agg[str(r)] = dict(median=float(np.median(vals)), mean=float(np.mean(vals)),
                           max=float(np.max(vals)), n=len(vals))
    rec = dict(kind='calib_summary141', rates=list(RATES), noise_model=agg, wall_s=round(time.time()-t0, 1))
    C.append(out, rec)
    print('CALIB141 DONE', json.dumps(agg), flush=True)

if __name__ == '__main__':
    main()
