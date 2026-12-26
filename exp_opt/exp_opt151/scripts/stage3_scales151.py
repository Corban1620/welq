"""exp151 Stage3a: propagated block-scale tuning (W_unit * s) absorbed into fp16 scales.

Train/val calibration windows are disjoint from build/sens windows (w8 train, w9 val).
For each layer sequentially:
  * decode current quantized layer; load BF16 teacher layer;
  * accumulate per-matrix, per-128-output-row-block LS alphas on propagated quantized path;
  * clamp alphas to [0.75,1.25], ignore |a-1|<0.002, absorb into existing fp16
    row scale (int8 `scale`) or Col128 `su`; evaluate predicted full-layer MSE on val;
  * write atomically, reload, evaluate reload val MSE; accept only >1e-5 relative gain over
    baseline; otherwise restore exact original file;
  * propagate X through accepted/current quantized layer for the next layer.
Covers all spine/shared matrices and all 5,888 routed expert matrices.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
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
                                    layer_forward, HIDDEN, MOE_INTER, SHARED_INTER, N_EXPERTS)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file

SEG = 1024
TRAIN_W = 8
VAL_W = 9
DEV = 'cuda:0'
SPINE_KEYS = ('in_proj_q', 'out_proj', 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'shared_up', 'shared_down')


def add_stats(stats, key, yq, yt, M):
    nb = (M + 127) // 128
    pad = nb * 128 - M
    a = yq.float().reshape(-1, M)
    b = yt.float().reshape(-1, M)
    if pad:
        a = F.pad(a, (0, pad)); b = F.pad(b, (0, pad))
    a = a.reshape(-1, nb, 128); b = b.reshape(-1, nb, 128)
    num = (a * b).sum(dim=(0, 2)).double()
    den = (a * a).sum(dim=(0, 2)).double()
    if key not in stats:
        stats[key] = [num.cpu().numpy(), den.cpu().numpy()]
    else:
        stats[key][0] += num.cpu().numpy(); stats[key][1] += den.cpu().numpy()


@torch.no_grad()
def forward_stats(x, wq, wt, cfg, L, stats):
    typ = cfg.layer_types[L]
    h = rms_norm(x, wq['block_norm'], cfg.rms_norm_eps)
    if typ == 'mamba':
        add_stats(stats, 'in_proj_q', F.linear(h, wq['in_proj_q']),
                  F.linear(h, wt['in_proj'][:10240]), 10240)
        scan = mamba_ssd_scan(h, wq, cfg)
        yq = F.linear(scan, wq['out_proj']); yt = F.linear(scan, wt['out_proj'])
        add_stats(stats, 'out_proj', yq, yt, HIDDEN)
        return x + yq
    if typ == 'attention':
        for nm in ('q_proj', 'k_proj', 'v_proj'):
            add_stats(stats, nm, F.linear(h, wq[nm]), F.linear(h, wt[nm]), int(wq[nm].shape[0]))
        o = attention_o_input(h, wq, cfg)
        yq = F.linear(o, wq['o_proj']); yt = F.linear(o, wt['o_proj'])
        add_stats(stats, 'o_proj', yq, yt, HIDDEN)
        return x + yq
    if typ == 'moe':
        yu_q = F.linear(h, wq['shared_up']); yu_t = F.linear(h, wt['shared_up'])
        add_stats(stats, 'shared_up', yu_q, yu_t, SHARED_INTER)
        aq = F.relu(yu_q).square()
        at = F.relu(yu_t).square()
        yd_q = F.linear(aq, wq['shared_down']); yd_t = F.linear(at, wt['shared_down'])
        add_stats(stats, 'shared_down', yd_q, yd_t, HIDDEN)
        ti, tw = router_topk(h, wq['gate_w'], wq['gate_b'], cfg)
        out_flat = torch.zeros(h.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
        for e in range(N_EXPERTS):
            rows, ranks = torch.where(ti == e)
            if rows.numel() == 0:
                continue
            he = h.index_select(0, rows)
            yuq_e = F.linear(he, wq['expert_up'][e])
            yut_e = F.linear(he, wt['expert_up'][e])
            add_stats(stats, f'up.{e}', yuq_e, yut_e, MOE_INTER)
            aq_e = F.relu(yuq_e[:, :MOE_INTER]).square()
            at_e = F.relu(yut_e[:, :MOE_INTER]).square()
            yq_e = F.linear(aq_e, wq['expert_down'][e])
            yt_e = F.linear(at_e, wt['expert_down'][e])
            add_stats(stats, f'down.{e}', yq_e, yt_e, HIDDEN)
            ew = tw[rows, ranks].unsqueeze(1)
            out_flat.index_add_(0, rows, yq_e.float() * ew)
            del he, yuq_e, yut_e, aq_e, yq_e, yt_e, ew
        out = out_flat.to(torch.bfloat16) + yd_q
        return x + out
    raise ValueError(typ)


@torch.no_grad()
def val_mse(Xv, wq, wt, cfg, L):
    if cfg.layer_types[L] == 'moe':
        x = torch.cat(Xv, 0)
        yq = layer_forward(x, wq, cfg, L); yt = layer_forward(x, wt, cfg, L)
        v = float((yq.float() - yt.float()).square().mean().item())
        del x, yq, yt
        return v
    tot = 0.0; ne = 0
    for x in Xv:
        yq = layer_forward(x, wq, cfg, L)
        yt = layer_forward(x, wt, cfg, L)
        tot += float((yq.float() - yt.float()).square().sum().item())
        ne += int(yq.numel()); del yq, yt
    return tot / max(1, ne)


def compute_alphas(stats, clamp=0.25):
    lo, hi = 1.0 - clamp, 1.0 + clamp
    out = {}
    for key, (num, den) in stats.items():
        with np.errstate(divide='ignore', invalid='ignore'):
            a = np.where(den > 1e-30, num / np.maximum(den, 1e-30), 1.0)
        a = np.clip(a, lo, hi)
        a = np.where(np.abs(a - 1.0) < 0.002, 1.0, a)
        out[key] = a.astype(np.float32)
    return out


def scale_bf16_rows(W, alpha):
    if alpha is None or np.all(alpha == 1.0):
        return W
    M = int(W.shape[0])
    af = torch.from_numpy(alpha).to(W.device, dtype=torch.float32).repeat_interleave(128)[:M]
    return (W.float() * af[:, None]).to(torch.bfloat16).contiguous()


def scale_wq(wq, alphas, typ):
    # spine matrices
    names = {'mamba': ('in_proj_q', 'out_proj'), 'attention': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
             'moe': ('shared_up', 'shared_down')}[typ]
    for nm in names:
        a = alphas.get(nm)
        if a is not None and not np.all(a == 1.0):
            wq[nm] = scale_bf16_rows(wq[nm], a)
    if typ == 'moe':
        up = list(wq['expert_up']); dn = list(wq['expert_down'])
        for e in range(N_EXPERTS):
            au = alphas.get(f'up.{e}'); ad = alphas.get(f'down.{e}')
            if au is not None and not np.all(au == 1.0): up[e] = scale_bf16_rows(up[e], au)
            if ad is not None and not np.all(ad == 1.0): dn[e] = scale_bf16_rows(dn[e], ad)
        wq['expert_up'] = up; wq['expert_down'] = dn
    return wq


def mutate_ld_scales(ld, alphas, typ):
    names = {'mamba': ('in_proj_q', 'out_proj'), 'attention': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
             'moe': ('shared_up', 'shared_down')}[typ]
    changed = 0; blocks_changed = 0
    def do_ent(ent, alpha, M):
        nonlocal changed, blocks_changed
        if alpha is None or np.all(alpha == 1.0): return
        sc = ent['scale'] if 'scale' in ent else ent['su']
        assert sc.dtype == torch.float16 and tuple(sc.shape) == (M,), (sc.shape, M)
        mul = torch.from_numpy(alpha).float().repeat_interleave(128)[:M]
        ent['scale' if 'scale' in ent else 'su'] = (sc.float() * mul).to(torch.float16).contiguous()
        changed += 1; blocks_changed += int(np.sum(np.abs(alpha - 1.0) >= 1e-12))
    for nm in names:
        if nm in ld.get('int8', {}): do_ent(ld['int8'][nm], alphas.get(nm), int(ld['int8'][nm]['scale'].shape[0]))
        elif nm in ld.get('welq_spine', {}):
            M = int(ld['welq_spine'][nm]['packed'].shape[0]) * 128
            do_ent(ld['welq_spine'][nm], alphas.get(nm), M)
    if typ == 'moe':
        for e in range(N_EXPERTS):
            do_ent(ld['welq']['expert_up'][str(e)], alphas.get(f'up.{e}'), 1920)
            do_ent(ld['welq']['expert_down'][str(e)], alphas.get(f'down.{e}'), HIDDEN)
    return changed, blocks_changed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--clamp', type=float, default=0.25)
    ap.add_argument('--only-layers', default='')
    args = ap.parse_args(); tier = args.tier; ckpt = C.CKPT[tier]
    only_layers = {int(x) for x in args.only_layers.split(',') if x.strip()}
    t0 = time.time(); torch.set_grad_enabled(False); dev = torch.device(DEV)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    out_jsonl = C.RES / f'step3_scales_{tier}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    # expert metadata from build_meta
    exp_all = {}
    for L in range(cfg.n_layers):
        bm = json.load(open(C.WORK / f'build_meta151_{tier}' / f'layer_{L:02d}.json'))
        if bm['type'] == 'moe': exp_all[str(L)] = bm['expert_meta']
    set_layer_meta({'expert_meta': exp_all})
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL_NPZ)['tokens']
    # build initial hidden windows
    emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
    def embed_window(b, w):
        ids = torch.from_numpy(cal[b, w, :SEG].astype(np.int64)).to(dev)
        return F.embedding(ids, emb).to(torch.bfloat16)
    Xtr = [embed_window(b, TRAIN_W) for b in range(4)]
    Xva = [embed_window(b, VAL_W) for b in range(4)]
    del emb; torch.cuda.empty_cache()
    print(f'[stage3_scales151:{tier}] train {len(Xtr)}x{SEG} val {len(Xva)}x{SEG}', flush=True)
    recs = []
    for L in range(cfg.n_layers):
        tl = time.time(); torch.cuda.empty_cache()
        p = ckpt / f'layer_{L:02d}.safetensors'
        ld = load_struct_safetensors(p)
        wq = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(C.VBUILD))
        raw_t = store.load_layer(L, device=DEV, dtype=torch.bfloat16)
        store.close_files()
        wt = canonical_from_raw(raw_t, L); del raw_t
        typ = cfg.layer_types[L]
        mse_before = val_mse(Xva, wq, wt, cfg, L)
        if only_layers and L not in only_layers:
            rec = dict(kind='block_scale_layer151', tier=tier, layer=L, type=typ,
                       train_windows=4, val_windows=4, seg=SEG,
                       mse_before=float(mse_before), mse_pred=float(mse_before),
                       mse_reload=None, mse_final=float(mse_before), mse_reduction_pct=0.0,
                       accepted=False, saved=False, matrices_changed=0, blocks_changed=0,
                       clamp=[1.0 - args.clamp, 1.0 + args.clamp],
                       stats_wall_s=0.0, wall_s=round(time.time() - tl, 1),
                       file_bytes=int(p.stat().st_size), file_sha256=_sha256_file(p))
            if typ == 'moe':
                lens_tr = [x.shape[0] for x in Xtr]; lens_va = [x.shape[0] for x in Xva]
                yall = layer_forward(torch.cat(Xtr + Xva, 0), wq, cfg, L).to(torch.bfloat16).contiguous()
                Xtr_new = []; off = 0
                for n in lens_tr:
                    Xtr_new.append(yall[off:off + n].contiguous()); off += n
                Xva_new = []
                for n in lens_va:
                    Xva_new.append(yall[off:off + n].contiguous()); off += n
                Xtr, Xva = Xtr_new, Xva_new; del yall
            else:
                Xtr = [layer_forward(x, wq, cfg, L).to(torch.bfloat16).contiguous() for x in Xtr]
                Xva = [layer_forward(x, wq, cfg, L).to(torch.bfloat16).contiguous() for x in Xva]
            C.append(out_jsonl, rec); recs.append(rec)
            print(f'[stage3_scales151:{tier}] L{L:02d} {typ} skipped (only-layers) wall={rec["wall_s"]}s', flush=True)
            del wq, wt, ld; torch.cuda.empty_cache(); gc.collect(); continue
        stats = {}
        tstats = time.time()
        if typ == 'moe':
            y = forward_stats(torch.cat(Xtr, 0), wq, wt, cfg, L, stats); del y
        else:
            for x in Xtr:
                y = forward_stats(x, wq, wt, cfg, L, stats); del y
        torch.cuda.empty_cache()
        alphas = compute_alphas(stats, clamp=args.clamp)
        # snapshot original wq tensors that may be scaled, for rollback
        orig_wq = dict(wq)
        if typ == 'moe':
            orig_wq['expert_up'] = list(wq['expert_up']); orig_wq['expert_down'] = list(wq['expert_down'])
        changed = 0; blocks_changed = 0
        for a in alphas.values():
            if not np.all(a == 1.0):
                changed += 1; blocks_changed += int(np.sum(np.abs(a - 1.0) >= 1e-12))
        wq_pred = scale_wq(wq, alphas, typ)
        del wq; torch.cuda.empty_cache()
        mse_pred = val_mse(Xva, wq_pred, wt, cfg, L)
        accepted = False; saved = False; reload_mse = None; mse_final = mse_before
        if changed > 0 and mse_pred < mse_before * (1.0 - 1e-5):
            cchg, bchg = mutate_ld_scales(ld, alphas, typ)
            ld['meta'] = ld.get('meta', {})
            ld['meta']['stage3_scales'] = dict(train_w=TRAIN_W, val_w=VAL_W, seg=SEG,
                                              clamp=args.clamp, blocks_changed=bchg,
                                              matrices_changed=cchg, mse_before=mse_before,
                                              mse_pred=mse_pred)
            bak = p.parent / f'.layer_{L:02d}.orig.bak'
            if bak.exists(): bak.unlink()
            os.link(p, bak)
            tmp = p.parent / f'.layer_{L:02d}.safetensors.tmp'
            save_struct_safetensors(tmp, ld, metadata={'layer': str(L), 'model_family': 'nemotron_h'})
            os.replace(tmp, p)
            ld2 = load_struct_safetensors(p)
            wq2 = dequantize_layer(ld2, L, cfg, device=dev, build_dir=str(C.VBUILD))
            reload_mse = val_mse(Xva, wq2, wt, cfg, L)
            if reload_mse < mse_before * (1.0 - 1e-5):
                accepted = True; saved = True; mse_final = reload_mse
                ld = ld2; wq_final = wq2
                bak.unlink()
            else:
                os.replace(bak, p)
                ld = load_struct_safetensors(p)
                wq_final = orig_wq
                del ld2, wq2
        else:
            wq_final = orig_wq
        del wq_pred, orig_wq, wt, ld
        torch.cuda.empty_cache(); gc.collect()
        # propagate all train/val windows through accepted/current quantized layer
        if typ == 'moe':
            lens_tr = [x.shape[0] for x in Xtr]; lens_va = [x.shape[0] for x in Xva]
            yall = layer_forward(torch.cat(Xtr + Xva, 0), wq_final, cfg, L).to(torch.bfloat16).contiguous()
            Xtr_new = []; off = 0
            for n in lens_tr:
                Xtr_new.append(yall[off:off + n].contiguous()); off += n
            Xva_new = []
            for n in lens_va:
                Xva_new.append(yall[off:off + n].contiguous()); off += n
            Xtr, Xva = Xtr_new, Xva_new; del yall
        else:
            Xtr = [layer_forward(x, wq_final, cfg, L).to(torch.bfloat16).contiguous() for x in Xtr]
            Xva = [layer_forward(x, wq_final, cfg, L).to(torch.bfloat16).contiguous() for x in Xva]
        rec = dict(kind='block_scale_layer151', tier=tier, layer=L, type=typ,
                   train_windows=4, val_windows=4, seg=SEG,
                   mse_before=float(mse_before), mse_pred=float(mse_pred),
                   mse_reload=float(reload_mse) if reload_mse is not None else None,
                   mse_final=float(mse_final),
                   mse_reduction_pct=float(100.0 * (1.0 - mse_final / max(mse_before, 1e-30))),
                   accepted=bool(accepted), saved=bool(saved),
                   matrices_changed=int(changed), blocks_changed=int(blocks_changed),
                   clamp=[1.0 - args.clamp, 1.0 + args.clamp],
                   stats_wall_s=round(tstats - tl, 1), wall_s=round(time.time() - tl, 1),
                   file_bytes=int(p.stat().st_size), file_sha256=_sha256_file(p))
        C.append(out_jsonl, rec); recs.append(rec)
        print(f'[stage3_scales151:{tier}] L{L:02d} {typ} mse {mse_before:.6g}->{mse_final:.6g} '
              f'red {rec["mse_reduction_pct"]:.3f}% acc={accepted} mats={changed} blocks={blocks_changed} '
              f'wall={rec["wall_s"]}s', flush=True)
        del wq_final; torch.cuda.empty_cache()
    summ = dict(kind='block_scale_summary151', tier=tier, layers=len(recs),
                accepted_layers=int(sum(r['accepted'] for r in recs)),
                saved_layers=int(sum(r['saved'] for r in recs)),
                changed_layers=int(sum(1 for r in recs if r['blocks_changed'] > 0)),
                total_blocks_changed=int(sum(r['blocks_changed'] for r in recs)),
                total_matrices_changed=int(sum(r['matrices_changed'] for r in recs)),
                mean_layer_mse_reduction_pct=float(np.mean([r['mse_reduction_pct'] for r in recs])),
                max_layer_mse_reduction_pct=float(np.max([r['mse_reduction_pct'] for r in recs])),
                wall_s=round(time.time() - t0, 1),
                method='propagated 128-row block LS alpha absorbed into fp16 scale/su; reload+val gate; all spine+experts')
    C.append(out_jsonl, summ)
    print('STAGE3_SCALES151 DONE', tier, json.dumps(summ, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
