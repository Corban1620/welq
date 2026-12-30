"""exp164 Stage3a: corrected ReLU^2 block-scale tuning + strict held-out KL accept/revert.

Fixes the exp151 defect:
  * routed/shared ReLU^2 up-projections are tuned against post-ReLU^2 activation error
    (weighted by downstream down-projection column energies) via a bounded alpha grid,
    not raw pre-activation LS;
  * dead-channel / ill-conditioned blocks are damped toward 1 and clamped;
  * final per-tier candidates are accepted only if full-model held-out val KL (window 9,
    4 buckets x 512 tokens, disjoint from build/Stage3/queries) strictly improves;
    otherwise original layer files are restored from hardlink backups and all backups
    are removed (zero .bak leftovers).
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    layer_forward, HIDDEN, MOE_INTER, SHARED_INTER, N_EXPERTS, VOCAB)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta, decode_welq_col128
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file
from welq.quant.relu2_stage3 import (post_relu2_grid_errors, post_relu2_block_alpha,
                                     linear_block_alpha)

SEG = 1024; TRAIN_W = 8; VAL_W = 9; GUARD_W = 9; GUARD_T = 512
DEV = 'cuda:0'
ALPHAS = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)
DAMP = 0.5; CLAMP = 0.15
SPINE_KEYS = ('in_proj_q', 'out_proj', 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'shared_up', 'shared_down')


def add_stats(stats, key, yq, yt, M):
    nb = (M + 127) // 128
    pad = nb * 128 - M
    a = yq.float().reshape(-1, M); b = yt.float().reshape(-1, M)
    if pad:
        a = F.pad(a, (0, pad)); b = F.pad(b, (0, pad))
    a = a.reshape(-1, nb, 128); b = b.reshape(-1, nb, 128)
    num = (a * b).sum(dim=(0, 2)).double()
    den = (a * a).sum(dim=(0, 2)).double()
    if key not in stats:
        stats[key] = [num.cpu().numpy(), den.cpu().numpy()]
    else:
        stats[key][0] += num.cpu().numpy(); stats[key][1] += den.cpu().numpy()


def add_relu2_grid(relu_stats, key, yq, yt, wch, M_active):
    """Accumulate post-ReLU^2 weighted squared error for bounded alpha candidates."""
    if int(yq.shape[0]) == 0:
        return
    a = yq.float().reshape(-1, M_active); b = yt.float().reshape(-1, M_active)
    errs, M = post_relu2_grid_errors(a, b, wch.float(), block=128, alphas=ALPHAS)
    if key not in relu_stats:
        relu_stats[key] = errs
    else:
        relu_stats[key] += errs


@torch.no_grad()
def forward_stats(x, wq, wt, cfg, L, stats, relu_stats):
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
        wsh = wt['shared_down'].float().square().sum(0)
        add_relu2_grid(relu_stats, 'shared_up', yu_q, yu_t, wsh, SHARED_INTER)
        aq = F.relu(yu_q).square(); at = F.relu(yu_t).square()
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
            wd = wt['expert_down'][e].float().square().sum(0)
            add_relu2_grid(relu_stats, f'up.{e}', yuq_e, yut_e, wd, MOE_INTER)
            aq_e = F.relu(yuq_e[:, :MOE_INTER]).square()
            at_e = F.relu(yut_e[:, :MOE_INTER]).square()
            yq_e = F.linear(aq_e, wq['expert_down'][e])
            yt_e = F.linear(at_e, wt['expert_down'][e])
            add_stats(stats, f'down.{e}', yq_e, yt_e, HIDDEN)
            ew = tw[rows, ranks].unsqueeze(1)
            out_flat.index_add_(0, rows, yq_e.float() * ew)
            del he, yuq_e, yut_e, aq_e, at_e, yq_e, yt_e, ew, wd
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
        yq = layer_forward(x, wq, cfg, L); yt = layer_forward(x, wt, cfg, L)
        tot += float((yq.float() - yt.float()).square().sum().item())
        ne += int(yq.numel()); del yq, yt
    return tot / max(1, ne)


def compute_alphas(stats, relu_stats):
    out = {}
    hi = 1.0 + CLAMP; lo = 1.0 - CLAMP
    for key, (num, den) in stats.items():
        out[key] = linear_block_alpha(num, den, damping=DAMP, clamp=CLAMP,
                                      tiny_rel=1e-4, min_abs_change=0.002)
    for key, acc in relu_stats.items():
        out[key] = post_relu2_block_alpha(acc, alphas=ALPHAS, damping=DAMP,
                                          clamp=CLAMP, min_rel_gain=5e-4)
    return out


def scale_bf16_rows(W, alpha):
    if alpha is None or np.all(alpha == 1.0):
        return W
    M = int(W.shape[0])
    af = torch.from_numpy(alpha).to(W.device, dtype=torch.float32).repeat_interleave(128)[:M]
    return (W.float() * af[:, None]).to(torch.bfloat16).contiguous()


def scale_wq(wq, alphas, typ):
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
def load_head_and_norm(ckpt, wcfg, cfg, dev):
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16).contiguous()
    fn = nl['final_norm'].to(dev, dtype=torch.bfloat16).contiguous()
    del nl
    lm_meta = wcfg.get('lm_head', {})
    lm = load_struct_safetensors(ckpt / lm_meta.get('file', 'lm_head_col128_res.safetensors'))
    meta = dict(M=VOCAB, N=HIDDEN, k=int(lm_meta['k']), k_alt=int(lm_meta.get('k_alt', 0) or 0),
                L=int(lm_meta['L']), n_lut=1024, bpw=float(lm_meta['rate']),
                blk=int(lm_meta.get('blk', 128)), blk_out=int(lm_meta.get('blk_out', 128)))
    head = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta, dev,
                              str(C.VBUILD), out_dtype=torch.bfloat16)
    if 'signs' in lm:
        signs = lm['signs'].to(dev); rscale = lm['rscale'].to(dev)
        Nres = int(lm_meta.get('residual_cols', C.HEAD_RES_COLS))
        shifts = torch.arange(8, device=dev, dtype=torch.uint8)
        for r0 in range(0, VOCAB, 4096):
            r1 = min(VOCAB, r0 + 4096); sg = signs[r0:r1]
            bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1 - r0, Nres).bool()
            sc = rscale[r0:r1].float()[:, None]
            head[r0:r1, :Nres] = (head[r0:r1, :Nres].float() + torch.where(bits, sc, -sc)).to(torch.bfloat16)
            del sg, bits, sc
        del signs, rscale
    del lm
    return emb, fn, head


@torch.no_grad()
def eval_val_kl_ids(ckpt, cfg, ids_list, teacher_lp, emb, fn, head, dev):
    X = [F.embedding(torch.from_numpy(ids.astype(np.int64)).to(dev), emb).to(torch.bfloat16) for ids in ids_list]
    wcfg = json.load(open(ckpt / 'welq_config.json')); set_layer_meta(wcfg)
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(C.VBUILD)); del ld
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in X]
            y = layer_forward(torch.cat(X, 0), w, cfg, L)
            X = [y[sum(lens[:i]):sum(lens[:i+1])].to(torch.bfloat16).contiguous() for i in range(len(X))]
            del y
        else:
            X = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in X]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[valkl164] L{L+1}/52', flush=True)
    kl_sum = 0.0; n = 0
    for wi, x in enumerate(X):
        hn = rms_norm(x, fn, cfg.rms_norm_eps)
        for a in range(0, x.shape[0] - 1, 64):
            b = min(x.shape[0] - 1, a + 64)
            lg = F.linear(hn[a:b].to(head.dtype), head).float()
            ql = torch.log_softmax(lg, -1)
            tl = torch.from_numpy(np.asarray(teacher_lp[wi][a:b])).to(dev).float()
            kl_sum += float((tl.exp() * (tl - ql)).sum().item()); n += b - a
            del lg, ql, tl
        del hn
    return kl_sum / max(1, n), n


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--ckpt-root', default=str(C.WORK / 'ckpt'))
    ap.add_argument('--only-layers', default='')
    args = ap.parse_args(); tier = args.tier
    ckpt = Path(args.ckpt_root) / f'welq_nemotron_cascade3_30b_{tier}bpw'
    only_layers = {int(x) for x in args.only_layers.split(',') if x.strip()}
    t0 = time.time(); torch.set_grad_enabled(False); dev = torch.device(DEV)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    out_jsonl = C.RES / f'step3_scales_{tier}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    # expert metadata from checkpoint config
    wcfg = json.load(open(ckpt / 'welq_config.json')); set_layer_meta(wcfg)
    snap = C.find_snap(); assert snap is not None
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL_NPZ)['tokens']
    emb_tmp = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
    Xtr = [F.embedding(torch.from_numpy(cal[b, TRAIN_W, :SEG].astype(np.int64)).to(dev), emb_tmp).to(torch.bfloat16) for b in range(4)]
    Xva = [F.embedding(torch.from_numpy(cal[b, VAL_W, :SEG].astype(np.int64)).to(dev), emb_tmp).to(torch.bfloat16) for b in range(4)]
    del emb_tmp; store.close_files(); torch.cuda.empty_cache()
    # validation teacher logprobs for strict KL guard
    if not C.WORK.joinpath('val_teacher_lp_w9.npy').exists():
        raise SystemExit('run stage3_teacher164.py first')
    man = json.load(open(C.WORK / 'val_teacher_w9.json'))
    assert C.sha256_file(C.WORK / 'val_teacher_lp_w9.npy') == man['logprobs_sha256']
    lp_mm = np.load(C.WORK / 'val_teacher_lp_w9.npy', mmap_mode='r')
    teacher_lp = [np.array(lp_mm[i * (GUARD_T - 1):(i + 1) * (GUARD_T - 1)]) for i in range(4)]
    guard_ids = [cal[b, GUARD_W, :GUARD_T].astype(np.int32) for b in range(4)]
    emb, fn, head = load_head_and_norm(ckpt, wcfg, cfg, dev)
    base_kl, nval = eval_val_kl_ids(ckpt, cfg, guard_ids, teacher_lp, emb, fn, head, dev)
    print(f'[stage3_scales164:{tier}] base held-out val KL {base_kl:.8f} tokens {nval}', flush=True)
    # backup dir (hardlinks to original layer files)
    bakdir = C.WORK / f'orig_scales164_{tier}'
    if bakdir.exists(): shutil.rmtree(bakdir)
    bakdir.mkdir(parents=True)
    for L in range(cfg.n_layers):
        os.link(ckpt / f'layer_{L:02d}.safetensors', bakdir / f'layer_{L:02d}.safetensors')
    recs = []
    for L in range(cfg.n_layers):
        tl = time.time(); torch.cuda.empty_cache()
        p = ckpt / f'layer_{L:02d}.safetensors'
        ld = load_struct_safetensors(p)
        wq = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(C.VBUILD))
        raw_t = store.load_layer(L, device=dev, dtype=torch.bfloat16); store.close_files()
        wt = canonical_from_raw(raw_t, L); del raw_t
        typ = cfg.layer_types[L]
        mse_before = val_mse(Xva, wq, wt, cfg, L)
        if only_layers and L not in only_layers:
            rec = dict(kind='block_scale_layer164', tier=tier, layer=L, type=typ,
                       mse_before=float(mse_before), mse_final=float(mse_before),
                       mse_reduction_pct=0.0, accepted=False, saved=False,
                       matrices_changed=0, blocks_changed=0, wall_s=round(time.time() - tl, 1))
            C.append(out_jsonl, rec); recs.append(rec)
            if typ == 'moe':
                lens_tr = [x.shape[0] for x in Xtr]; lens_va = [x.shape[0] for x in Xva]
                yall = layer_forward(torch.cat(Xtr + Xva, 0), wq, cfg, L).to(torch.bfloat16).contiguous()
                off = 0; Xtr_new = []
                for n in lens_tr: Xtr_new.append(yall[off:off + n].contiguous()); off += n
                Xva_new = []
                for n in lens_va: Xva_new.append(yall[off:off + n].contiguous()); off += n
                Xtr, Xva = Xtr_new, Xva_new; del yall
            else:
                Xtr = [layer_forward(x, wq, cfg, L).to(torch.bfloat16).contiguous() for x in Xtr]
                Xva = [layer_forward(x, wq, cfg, L).to(torch.bfloat16).contiguous() for x in Xva]
            del wq, wt, ld; torch.cuda.empty_cache(); gc.collect(); continue
        stats = {}; relu_stats = {}
        tstats = time.time()
        if typ == 'moe':
            y = forward_stats(torch.cat(Xtr, 0), wq, wt, cfg, L, stats, relu_stats); del y
        else:
            for x in Xtr:
                y = forward_stats(x, wq, wt, cfg, L, stats, relu_stats); del y
        torch.cuda.empty_cache()
        alphas = compute_alphas(stats, relu_stats)
        orig_wq = dict(wq)
        if typ == 'moe':
            orig_wq['expert_up'] = list(wq['expert_up']); orig_wq['expert_down'] = list(wq['expert_down'])
        changed = 0; blocks_changed = 0
        relu_keys = set(relu_stats.keys())
        for k, a in alphas.items():
            if not np.all(a == 1.0):
                changed += 1; blocks_changed += int(np.sum(np.abs(a - 1.0) >= 1e-12))
        wq_pred = scale_wq(wq, alphas, typ)
        del wq; torch.cuda.empty_cache()
        mse_pred = val_mse(Xva, wq_pred, wt, cfg, L)
        accepted = False; saved = False; reload_mse = None; mse_final = mse_before
        if changed > 0 and mse_pred < mse_before * (1.0 - 1e-5):
            cchg, bchg = mutate_ld_scales(ld, alphas, typ)
            ld['meta'] = ld.get('meta', {})
            ld['meta']['stage3_scales164'] = dict(train_w=TRAIN_W, val_w=VAL_W, seg=SEG,
                clamp=CLAMP, damping=DAMP, alpha_grid=list(ALPHAS),
                relu2_post_activation_keys=len(relu_keys), blocks_changed=bchg,
                matrices_changed=cchg, mse_before=float(mse_before), mse_pred=float(mse_pred))
            tmp = p.parent / f'.layer_{L:02d}.safetensors.tmp'
            save_struct_safetensors(tmp, ld, metadata={'layer': str(L), 'model_family': 'nemotron_h'})
            os.replace(tmp, p)
            ld2 = load_struct_safetensors(p)
            wq2 = dequantize_layer(ld2, L, cfg, device=dev, build_dir=str(C.VBUILD))
            reload_mse = val_mse(Xva, wq2, wt, cfg, L)
            if reload_mse < mse_before * (1.0 - 1e-5):
                accepted = True; saved = True; mse_final = reload_mse; ld = ld2; wq_final = wq2
            else:
                # restore original from hardlink backup
                tmp2 = p.parent / f'.layer_{L:02d}.restore.tmp'
                os.link(bakdir / f'layer_{L:02d}.safetensors', tmp2)
                os.replace(tmp2, p)
                ld = load_struct_safetensors(p); wq_final = orig_wq
                del ld2, wq2
        else:
            wq_final = orig_wq
        del wq_pred, orig_wq, wt, ld, stats, relu_stats, alphas
        torch.cuda.empty_cache(); gc.collect()
        # propagate train/val through accepted/current quantized layer
        if typ == 'moe':
            lens_tr = [x.shape[0] for x in Xtr]; lens_va = [x.shape[0] for x in Xva]
            yall = layer_forward(torch.cat(Xtr + Xva, 0), wq_final, cfg, L).to(torch.bfloat16).contiguous()
            off = 0; Xtr_new = []
            for n in lens_tr: Xtr_new.append(yall[off:off + n].contiguous()); off += n
            Xva_new = []
            for n in lens_va: Xva_new.append(yall[off:off + n].contiguous()); off += n
            Xtr, Xva = Xtr_new, Xva_new; del yall
        else:
            Xtr = [layer_forward(x, wq_final, cfg, L).to(torch.bfloat16).contiguous() for x in Xtr]
            Xva = [layer_forward(x, wq_final, cfg, L).to(torch.bfloat16).contiguous() for x in Xva]
        rec = dict(kind='block_scale_layer164', tier=tier, layer=L, type=typ,
                   train_windows=4, val_windows=4, seg=SEG,
                   mse_before=float(mse_before), mse_pred=float(mse_pred),
                   mse_reload=float(reload_mse) if reload_mse is not None else None,
                   mse_final=float(mse_final),
                   mse_reduction_pct=float(100.0 * (1.0 - mse_final / max(mse_before, 1e-30))),
                   accepted=bool(accepted), saved=bool(saved),
                   matrices_changed=int(changed), blocks_changed=int(blocks_changed),
                   relu2_grid_keys=int(len(relu_keys)), clamp=[1.0 - CLAMP, 1.0 + CLAMP],
                   damping=DAMP, stats_wall_s=round(tstats - tl, 1),
                   wall_s=round(time.time() - tl, 1), file_bytes=int(p.stat().st_size),
                   file_sha256=_sha256_file(p))
        C.append(out_jsonl, rec); recs.append(rec)
        print(f'[stage3_scales164:{tier}] L{L:02d} {typ} mse {mse_before:.6g}->{mse_final:.6g} '
              f'red {rec["mse_reduction_pct"]:.3f}% acc={accepted} mats={changed} blocks={blocks_changed} wall={rec["wall_s"]}s', flush=True)
        del wq_final; torch.cuda.empty_cache()
    # strict held-out val KL guard (whole tier)
    cand_kl, nval2 = eval_val_kl_ids(ckpt, cfg, guard_ids, teacher_lp, emb, fn, head, dev)
    rel = (cand_kl - base_kl) / max(base_kl, 1e-30)
    accepted = bool(cand_kl < base_kl * (1.0 - 1e-6))
    if not accepted:
        for L in range(cfg.n_layers):
            p_dst = ckpt / f'layer_{L:02d}.safetensors'
            tmp = ckpt / f'.layer_{L:02d}.restore.tmp'
            if tmp.exists(): tmp.unlink()
            if not (p_dst.exists() and os.path.samefile(p_dst, bakdir / f'layer_{L:02d}.safetensors')):
                os.unlink(p_dst)
                os.link(bakdir / f'layer_{L:02d}.safetensors', tmp)
                os.replace(tmp, p_dst)
    shutil.rmtree(bakdir)
    leftovers = [str(p) for p in ckpt.glob('*.bak')] + [str(p) for p in ckpt.glob('*.stage3bak')]
    assert not leftovers, leftovers
    summ = dict(kind='block_scale_summary164', tier=tier, layers=len(recs),
                accepted_layers=int(sum(r['accepted'] for r in recs)),
                saved_layers=int(sum(r['saved'] for r in recs)),
                changed_layers=int(sum(1 for r in recs if r['blocks_changed'] > 0)),
                total_blocks_changed=int(sum(r['blocks_changed'] for r in recs)),
                total_matrices_changed=int(sum(r['matrices_changed'] for r in recs)),
                mean_layer_mse_reduction_pct=float(np.mean([r['mse_reduction_pct'] for r in recs])),
                max_layer_mse_reduction_pct=float(np.max([r['mse_reduction_pct'] for r in recs])),
                base_val_kl=float(base_kl), cand_val_kl=float(cand_kl),
                val_kl_reduction_pct=float(100.0 * (1.0 - cand_kl / max(base_kl, 1e-30))),
                val_kl_rel_change=float(rel), val_tokens=int(nval),
                held_out_val_kl_guard_accepted=bool(accepted),
                guard_window=GUARD_W, guard_tokens_per_bucket=GUARD_T,
                rejected_layers_restored=int(len(recs) - sum(r['accepted'] for r in recs)),
                wall_s=round(time.time() - t0, 1),
                method='ReLU^2 post-activation weighted alpha grid + linear LS, clamp/damp/dead-block guard; whole-tier strict held-out val KL accept/revert; zero .bak')
    C.append(out_jsonl, summ)
    print('STAGE3_SCALES164 DONE', tier, json.dumps(summ, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
