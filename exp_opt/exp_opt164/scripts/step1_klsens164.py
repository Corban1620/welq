"""exp164 Step 1: KL-weighted sensitivity per Cascade-3 trunk layer and expert direction.

Method (honest, zero-leakage calibration only): on cal_sc_cascade3 window 13 x first 128
tokens per bucket (4 x 128 = 512 tokens, disjoint from exp151 build/H windows 0-7,
Stage3 windows 8-9/11-12, and all evaluation/WT2), compute exact BF16 teacher logprobs;
for each layer L=0..51 replace ONLY BF16 layer L by the exp151 quantized layer L
(dequantized with the exact checkpoint decoder), propagate through BF16 suffix layers
L+1..51, and measure mean next-token KL(teacher||student) plus layer output diag-MSE.
Layer KL weights are distributed to spine matrices and expert directions by true_mse
share; allocator combines them with per-matrix true-MSE sensitivity.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    layer_forward, rms_norm, HIDDEN, VOCAB)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta
from welq.io.checkpoint import load_struct_safetensors

DEV = 'cuda:0'


def unpack_layer(store, L):
    raw = store.load_layer(L, device=DEV, dtype=torch.bfloat16)
    w = canonical_from_raw(raw, L); del raw
    return w


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--win', type=int, default=13)
    ap.add_argument('--tokens-per-bucket', type=int, default=128)
    ap.add_argument('--max-layers', type=int, default=52)
    args = ap.parse_args()
    t0 = time.time(); dev = torch.device(DEV); torch.set_grad_enabled(False)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(); assert snap is not None, 'BF16 source missing'
    cal = np.load(C.CAL_NPZ)['tokens']
    T = int(args.tokens_per_bucket)
    ids_list = [torch.from_numpy(cal[b, args.win, :T].astype(np.int64)).to(dev) for b in range(4)]
    store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    X0 = [F.embedding(ids, emb).to(torch.bfloat16) for ids in ids_list]
    del emb; store.close_files(); torch.cuda.empty_cache()
    # BF16 forward: save input hidden per layer + teacher logprobs (positions 0..T-2)
    h_in = [None] * cfg.n_layers
    X = X0
    for L in range(cfg.n_layers):
        h_in[L] = [x.detach().cpu() for x in X]
        w = unpack_layer(store, L); store.close_files()
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in X]
            y = layer_forward(torch.cat(X, 0), w, cfg, L)
            X = [y[sum(lens[:i]):sum(lens[:i+1])].to(torch.bfloat16).contiguous() for i in range(len(X))]
            del y
        else:
            X = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in X]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[klsens164] bf16 forward L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    fn = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
    head = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
    store.close_files()
    teacher_lp = []
    for x in X:
        hn = rms_norm(x, fn, cfg.rms_norm_eps)
        lg = F.linear(hn.to(head.dtype), head).float()
        teacher_lp.append(torch.log_softmax(lg[:-1], -1).to(torch.float16).cpu())
        del hn, lg
    del X, fn; torch.cuda.empty_cache()
    print(f'[klsens164] teacher logprobs ready wall {time.time()-t0:.1f}s', flush=True)
    # cached BF16 outputs per layer for diag-MSE (compute during swap pass or precompute delta)
    rows_out = C.RES / 'step1_klsens164.jsonl'
    if rows_out.exists(): rows_out.unlink()
    base_row = dict(kind='klsens164_meta', cal_tokens=int(T * 4), win=args.win,
                    per_bucket_tokens=T, bf16_snapshot=str(snap), h_in_bytes=int(sum(
                        sum(x.numel()*x.element_size() for x in h) for h in h_in)),
                    zero_leakage=True, teacher_source='BF16 exact')
    C.append(rows_out, base_row)
    # prepare exp151 exp ckpt meta
    for L in range(int(args.max_layers)):
        tl = time.time()
        ck = C.OLD_CKPT['2.0']
        wcfg = json.load(open(ck / 'welq_config.json')); set_layer_meta(wcfg)
        ld = load_struct_safetensors(ck / f'layer_{L:02d}.safetensors')
        wq = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(C.VBUILD)); del ld
        # quantized layer output on cached BF16 input (input prefix identical BF16)
        Xh = [x.to(dev) for x in h_in[L]]
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in Xh]
            yq_all = layer_forward(torch.cat(Xh, 0), wq, cfg, L)
            Yq = [yq_all[sum(lens[:i]):sum(lens[:i+1])].to(torch.bfloat16).contiguous() for i in range(len(Xh))]
            del yq_all
        else:
            Yq = [layer_forward(x, wq, cfg, L).to(torch.bfloat16).contiguous() for x in Xh]
        del wq
        # BF16 layer output on same input for diag MSE (compute directly; also need suffix start)
        # suffix: BF16 layers L+1..51 with store (stream)
        Xq = Yq
        for LL in range(L + 1, cfg.n_layers):
            raw = store.load_layer(LL, device=dev, dtype=torch.bfloat16); store.close_files()
            ws = canonical_from_raw(raw, LL); del raw
            if cfg.layer_types[LL] == 'moe':
                lens = [x.shape[0] for x in Xq]
                y = layer_forward(torch.cat(Xq, 0), ws, cfg, LL)
                Xq = [y[sum(lens[:i]):sum(lens[:i+1])].to(torch.bfloat16).contiguous() for i in range(len(Xq))]
                del y
            else:
                Xq = [layer_forward(x, ws, cfg, LL).to(torch.bfloat16).contiguous() for x in Xq]
            del ws
            if LL % 12 == 0: torch.cuda.empty_cache()
        # final norm + head logits KL
        fn2 = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
        head2 = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
        store.close_files()
        kl_sum = 0.0; ntok = 0
        for wi, x in enumerate(Xq):
            hn = rms_norm(x, fn2, cfg.rms_norm_eps)
            lg = F.linear(hn.to(head2.dtype), head2).float()[:-1]
            ql = torch.log_softmax(lg, -1)
            tl_lp = teacher_lp[wi].to(dev).float()
            kl = (tl_lp.exp() * (tl_lp - ql)).sum(-1)
            kl_sum += float(kl.sum().item()); ntok += kl.numel()
            del hn, lg, ql, tl_lp, kl
        # diag MSE vs BF16 layer output: compute BF16 layer output on h_in[L]
        wbf = unpack_layer(store, L)
        Xh = [x.to(dev) for x in h_in[L]]
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in Xh]
            yb = layer_forward(torch.cat(Xh, 0), wbf, cfg, L)
            Yb = [yb[sum(lens[:i]):sum(lens[:i+1])].to(torch.bfloat16).contiguous() for i in range(len(Xh))]
            del yb
        else:
            Yb = [layer_forward(x, wbf, cfg, L).to(torch.bfloat16).contiguous() for x in Xh]
        del wbf
        mse = sum(float((a.float() - b.float()).square().sum().item()) for a, b in zip(Yq, Yb))
        n_el = sum(int(a.numel()) for a in Yq)
        rec = dict(kind='kl_layer164', layer=int(L), type=cfg.layer_types[L],
                   kl=float(kl_sum / max(1, ntok)), tokens=int(ntok),
                   diag_mse=float(mse / max(1, n_el)),
                   wall_s=round(time.time() - tl, 1))
        C.append(rows_out, rec)
        print(f'[klsens164] L{L:02d} {cfg.layer_types[L]} KL {rec["kl"]:.6f} diagMSE {rec["diag_mse"]:.6g} wall {rec["wall_s"]}s', flush=True)
        del Xq, Yq, Yb, Xh, fn2, head2
        gc.collect(); torch.cuda.empty_cache()
    # summary + derived weights per matrix
    rr = [r for r in C.rows(rows_out) if r.get('kind') == 'kl_layer164']
    kl_vals = np.array([r['kl'] for r in rr], dtype=np.float64)
    mean_kl = float(kl_vals.mean()); med_kl = float(np.median(kl_vals))
    for r in rr:
        r['kl_weight_norm'] = float(max(r['kl'], 1e-12) / max(mean_kl, 1e-12))
        r['kl_share'] = float(r['kl'] / max(kl_vals.sum(), 1e-12))
    # rewrite file with weights included
    with open(rows_out, 'w') as f:
        f.write(json.dumps(base_row, sort_keys=True) + '\n')
        for r in rr: f.write(json.dumps(r, sort_keys=True) + '\n')
        summ = dict(kind='klsens_summary164', layers=len(rr), tokens=int(T * 4),
                    mean_layer_kl=mean_kl, median_layer_kl=med_kl,
                    max_layer_kl=float(kl_vals.max()), min_layer_kl=float(kl_vals.min()),
                    total_layer_kl_sum=float(kl_vals.sum()),
                    zero_leakage=True, wall_s=round(time.time() - t0, 1))
        f.write(json.dumps(summ, sort_keys=True) + '\n')
    C.append(C.RES / 'step1_klsens164_summary.jsonl', summ)
    store.close_files()
    print('KLSENS164 DONE', json.dumps(summ, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
