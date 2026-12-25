"""exp150 Step 2 Stage3a: propagated 128-row block-scale tuning (`W_unit * s` su tuning).

For each layer sequentially on disjoint cal_sc_muse train/val windows:
  * decode the packed quantized layer to BF16; load BF16 teacher layer for the same layer;
  * accumulate per-matrix, per-128-output-row-block LS alphas a = <yq,yt>/<yq,yq> on
    train windows (8 windows x 1024 tokens; yq uses current propagated Xq input);
  * clamp alpha to [0.75,1.25], ignore |a-1|<0.002; absorb a into the existing fp16
    per-output-row `su` tensor (ambiguous byte count unchanged; multiplication commutes
    with the 128-row WHT), save atomically, reload zero-pickle safetensors and revalidate;
  * accept only when full-layer output MSE vs BF16 teacher on disjoint validation windows
    improves by >1e-5 relative; otherwise restore exact original file;
  * propagate Xq through the accepted quantized layer for the next layer.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, os as _os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common150 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, load_bf16_layer, layer_forward,
    rms_norm_weightless, centered_rms_norm, attention_core, EMBED_KEY, NORM_KEYS, PROJ_KEYS)
from welq.quant.muse_packed import dequantize_layer
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file, compare_structs

MATS = ['q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown']
TIER_SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
SEG = 1024
TRAIN_W = (40, 41)
VAL_W = (38,)


def init_stats():
    return {nm: None for nm in MATS}


def add_block_stats(stats, nm, yq, yt):
    out = yq.shape[-1]
    nb = out // 128
    a = yq.reshape(-1, out).float().reshape(-1, nb, 128)
    b = yt.reshape(-1, out).float().reshape(-1, nb, 128)
    num = (a * b).sum(dim=(0, 2)).double()
    den = (a * a).sum(dim=(0, 2)).double()
    if stats[nm] is None:
        stats[nm] = [num, den]
    else:
        stats[nm][0] += num; stats[nm][1] += den


@torch.no_grad()
def forward_stats(x, wq, wt, cfg, L, pos, stats):
    residual = x
    h = centered_rms_norm(x, wq['input_ln'], cfg.rms_norm_eps)
    def lin(nm, inp):
        yq = F.linear(inp, wq[nm])
        yt = F.linear(inp, wt[nm])
        add_block_stats(stats, nm, yq, yt)
        del yt
        return yq
    q = lin('q', h).reshape(-1, cfg.n_heads, cfg.head_dim)
    k = lin('k', h).reshape(-1, cfg.n_kv, cfg.head_dim)
    v = lin('v', h).reshape(-1, cfg.n_kv, cfg.head_dim)
    gate = lin('agate', h)
    attn = attention_core(q, k, v, cfg, cfg.layer_types[L], pos, x.dtype)
    attn = attn * torch.sigmoid(gate)
    attn = lin('o', attn)
    attn = centered_rms_norm(attn, wq['post_attn_ln'], cfg.post_norm_eps)
    x1 = residual + attn
    residual = x1
    h2 = centered_rms_norm(x1, wq['pre_ffn_ln'], cfg.rms_norm_eps)
    mg = lin('mgate', h2)
    mu = lin('mup', h2)
    act = F.silu(mg) * mu
    out = lin('mdown', act)
    out = centered_rms_norm(out, wq['post_ffn_ln'], cfg.post_norm_eps)
    return residual + out


@torch.no_grad()
def val_mse(Xv, Wq, Wt, cfg, L, pos):
    tot = 0.0; ne = 0
    for i in range(len(Xv)):
        x = Xv[i]
        yq = layer_forward(x, Wq, cfg, L, pos)
        yt = layer_forward(x, Wt, cfg, L, pos)
        tot += float((yq.float() - yt.float()).square().sum().item())
        ne += int(yq.numel())
        del yq, yt
    return tot / max(1, ne)


def scaled_weights(wq, alphas):
    out = dict(wq)
    for nm, a in alphas.items():
        if a is None: continue
        aa = torch.as_tensor(a, dtype=torch.float32)
        if bool((aa != 1.0).any()):
            af = aa.repeat_interleave(128).to(device=wq[nm].device, dtype=torch.float32)
            out[nm] = (wq[nm].float() * af[:, None]).to(torch.bfloat16).contiguous()
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0'], required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--alpha-clamp', type=float, default=0.25)
    args = ap.parse_args()
    tier = args.tier; tag, ckpt = TIER_SPECS[tier]
    t0 = time.time(); dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    cfg = MuseConfig.from_model_dir(snap)
    out_jsonl = C.RES / f'step3_scales_{tag}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    cal = np.load(C.CAL_NPZ)['tokens']
    # train 2 windows x 4 buckets = 8; val 1 x 4 = 4; all disjoint from build H subset
    tr_ids = [(b, w) for b in range(4) for w in TRAIN_W]
    va_ids = [(b, w) for b in range(4) for w in VAL_W]
    sel = tr_ids + va_ids
    st = MuseHFStore(snap, device=dev)
    emb = st.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    X = []
    for (b, w) in sel:
        ids = torch.tensor(cal[b, w, :SEG].astype(np.int64), device=dev)
        x = F.embedding(ids, emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps).contiguous()
        X.append(x)
    del emb, st
    Xtr = X[:len(tr_ids)]; Xva = X[len(tr_ids):]
    pos = torch.arange(SEG, device=dev, dtype=torch.long)
    print(f'[stage3_scales150] tier {tier} train {len(Xtr)}x{SEG} val {len(Xva)}x{SEG}', flush=True)
    recs = []
    for L in range(cfg.n_layers):
        tl = time.time(); torch.cuda.empty_cache()
        p = ckpt / f'layer_{L:02d}.safetensors'
        ld = load_struct_safetensors(p)
        wq = dequantize_layer(ld, device=dev, build_dir=str(C.VBUILD))
        stt = MuseHFStore(snap, device=dev)
        wt = load_bf16_layer(stt, L, device=dev, dtype=None)
        wt = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in wt.items()}
        del stt
        # baseline validation mse on current incoming Xva
        Xv = [x for x in Xva]
        mse_before = val_mse(Xv, wq, wt, cfg, L, pos)
        # accumulate stats on train windows
        stats = init_stats()
        for x in Xtr:
            y = forward_stats(x, wq, wt, cfg, L, pos, stats)
            del y
        lo = 1.0 - float(args.alpha_clamp); hi = 1.0 + float(args.alpha_clamp)
        alphas = {}
        blocks_changed = 0; mats_changed = 0
        for nm in MATS:
            if stats[nm] is None:
                alphas[nm] = None; continue
            num = stats[nm][0].cpu().numpy(); den = stats[nm][1].cpu().numpy()
            with np.errstate(divide='ignore', invalid='ignore'):
                a = np.where(den > 1e-30, num / np.maximum(den, 1e-30), 1.0)
            a = np.clip(a, lo, hi)
            a = np.where(np.abs(a - 1.0) < 0.002, 1.0, a)
            alphas[nm] = a
            nc = int((np.abs(a - 1.0) >= 1e-12).sum())
            blocks_changed += nc
            if nc: mats_changed += 1
        # predicted updated in-memory weights and validation mse
        wq_new = scaled_weights(wq, alphas)
        mse_pred = val_mse(Xv, wq_new, wt, cfg, L, pos)
        accepted = False; saved = False; mse_final = mse_before; reload_mse = None
        if blocks_changed > 0 and mse_pred < mse_before * (1.0 - 1e-5) and not args.dry_run:
            # absorb alpha into fp16 su of ld
            for nm in MATS:
                a = alphas[nm]
                if a is None: continue
                aa = torch.from_numpy(np.asarray(a, dtype=np.float32))
                if not bool((aa != 1.0).any()): continue
                su_orig = ld['matrices'][nm]['su'].float().reshape(-1)
                M = int(ld['matrices'][nm]['M'])
                assert su_orig.numel() == M, (nm, su_orig.shape, M)
                mul = aa.repeat_interleave(128).to(su_orig.dtype)
                su_new = (su_orig * mul).to(torch.float16).reshape(ld['matrices'][nm]['su'].shape)
                ld['matrices'][nm]['su'] = su_new.contiguous()
            ld['meta']['stage3_scales'] = dict(train_windows=len(tr_ids), val_windows=len(va_ids),
                                               seg=SEG, clamp=[lo, hi], blocks_changed=blocks_changed,
                                               matrices_changed=mats_changed, mse_before=mse_before,
                                               mse_pred=mse_pred)
            bak = p.parent / f'.layer_{L:02d}.orig.bak'
            if bak.exists(): bak.unlink()
            _os.link(p, bak)
            tmp = p.parent / f'.layer_{L:02d}.safetensors.tmp'
            save_struct_safetensors(tmp, ld, metadata={'layer': str(L), 'model_family': 'muse_glimmer_dense'})
            os.replace(tmp, p)
            ld2 = load_struct_safetensors(p)
            wq2 = dequantize_layer(ld2, device=dev, build_dir=str(C.VBUILD))
            reload_mse = val_mse(Xv, wq2, wt, cfg, L, pos)
            if reload_mse < mse_before * (1.0 - 1e-5):
                accepted = True; saved = True; mse_final = reload_mse
                wq = wq2; ld = ld2
                bak.unlink()
            else:
                # revert exact original file
                os.replace(bak, p)
                ld = load_struct_safetensors(p)
                wq = dequantize_layer(ld, device=dev, build_dir=str(C.VBUILD))
                mse_final = mse_before
            del ld2, wq2
        elif blocks_changed > 0 and not args.dry_run:
            # predicted invalid; keep original file untouched
            pass
        # propagate X through accepted/current quantized layer for next layer
        for i in range(len(X)):
            y = layer_forward(X[i], wq, cfg, L, pos).to(torch.bfloat16).contiguous()
            X[i] = y
        wall = time.time() - tl
        rec = dict(kind='block_scale_layer150', tier=tier, layer=L,
                   train_windows=len(tr_ids), val_windows=len(va_ids), seg=SEG,
                   mse_before=float(mse_before), mse_pred=float(mse_pred),
                   mse_reload=float(reload_mse) if reload_mse is not None else None,
                   mse_final=float(mse_final),
                   mse_reduction_pct=float(100.0 * (1.0 - mse_final / max(mse_before, 1e-30))),
                   accepted=bool(accepted), saved=bool(saved), blocks_changed=int(blocks_changed),
                   matrices_changed=int(mats_changed), clamp=[lo, hi], wall_s=round(wall, 1),
                   file_bytes=int(p.stat().st_size), file_sha256=_sha256_file(p))
        C.append(out_jsonl, rec); recs.append(rec)
        print(f'[stage3_scales150:{tag}] L{L:02d} mse {mse_before:.6g}->{mse_final:.6g} '
              f'red {rec["mse_reduction_pct"]:.3f}% acc={accepted} blocks={blocks_changed} wall={wall:.1f}s', flush=True)
        del wq, wt, ld, Xv
        gc.collect(); torch.cuda.empty_cache()
    summ = dict(kind='block_scale_summary150', tier=tier, layers=len(recs),
                accepted_layers=int(sum(r['accepted'] for r in recs)),
                saved_layers=int(sum(r['saved'] for r in recs)),
                changed_layers=int(sum(1 for r in recs if r['blocks_changed'] > 0)),
                total_blocks_changed=int(sum(r['blocks_changed'] for r in recs)),
                mean_layer_mse_reduction_pct=float(np.mean([r['mse_reduction_pct'] for r in recs])),
                max_layer_mse_reduction_pct=float(np.max([r['mse_reduction_pct'] for r in recs])),
                wall_s=round(time.time() - t0, 1),
                method='propagated 128-row block LS alpha absorbed into existing fp16 su; reload+val gate')
    C.append(out_jsonl, summ)
    print('[stage3_scales150] DONE', json.dumps(summ, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
