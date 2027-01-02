"""exp168 Stage3 dual-val guard gate: final_norm polish + lm_head H refit scales.

No WT2 peeking: selection uses held-out guard-train (5 chat x512 + 5 prose x512);
the strict dual-val gate uses held-out guard-val (5 chat x256 + 5 prose x256).
Candidates are rejected/reverted without `.bak` files; accepted files replace the
checkpoint atomically and SHA256SUMS/checkpoint_meta are refreshed.
"""
from __future__ import annotations
import os, sys, json, math, time, gc, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from safetensors import safe_open
import common168 as C
from step2_eval168 import QuantSageRunner
from sage_quant_ref import load_layer_from_ckpt

DEV = torch.device('cuda:0')
GROUPS = [('tr_chat', 'guard_chat_tr', 512), ('tr_prose', 'guard_prose_tr', 512),
          ('va_chat', 'guard_chat_va', 256), ('va_prose', 'guard_prose_va', 256)]


@torch.no_grad()
def propagate_guards(ckpt, runner, hidden_in, verbose=True):
    out = {g[0]: hidden_in[g[0]].clone() for g in GROUPS}
    t0 = time.time()
    for L in range(C.N_LAYERS):
        tl = time.time()
        layer = load_layer_from_ckpt(ckpt, L, device=str(DEV), dtype=torch.bfloat16, config=runner.config)
        for gname, _gn, T in GROUPS:
            x = out[gname].to(DEV)
            geom = runner.make_geom(x, torch.ones((5, T), dtype=torch.long, device=DEV))
            y = runner.forward_layer(layer, x, geom, L)
            out[gname] = y.to('cpu', dtype=torch.bfloat16)
            del x, geom, y
        del layer; gc.collect(); torch.cuda.empty_cache()
        if verbose: print(f'[stage3] {ckpt.name} layer {L} wall={time.time()-tl:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
    return out


def _norm_bf16(rows_bf16, norm_w_bf16, eps=1e-6):
    xf = rows_bf16.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + norm_w_bf16.float())
    return y.to(torch.bfloat16)


def _lm_bfloat16(q, s):
    return (q.float() * s.float()[:, None]).to(torch.bfloat16)


@torch.no_grad()
def eval_guard_kl(hidden, norm_w, lm_q, lm_s, group_names, chunk=64, verbose=False):
    """Mean KL per group (teacher guard logprobs vs current final norm + lm_head)."""
    V = int(C.VOCAB)
    W = _lm_bfloat16(lm_q.to(DEV), lm_s.to(DEV))
    res = {}
    for gname in group_names:
        hid = hidden[gname]  # [5,T,2048] bf16 cpu
        nseq, T, _ = hid.shape
        gkey = {g[0]: g[1] for g in GROUPS}[gname]
        tpath = C.TEACHER / 'guards' / f'{gkey}.f16.npy'
        tmm = np.lib.format.open_memmap(str(tpath), mode='r', dtype=np.float16)
        assert tuple(tmm.shape) == (nseq, T - 1, V), (gname, tmm.shape)
        tot = 0.0; cnt = 0
        for s in range(nseq):
            rows = hid[s, :T - 1]
            for a in range(0, T - 1, chunk):
                b = min(T - 1, a + chunk)
                hb = _norm_bf16(rows[a:b].to(DEV), norm_w)
                lg = torch.matmul(hb, W.t()).float()
                qlp = torch.log_softmax(lg, dim=-1)
                t = torch.from_numpy(np.array(tmm[s, a:b], dtype=np.float32)).to(DEV)
                kl = (torch.exp(t) * (t - qlp)).sum(-1)
                tot += float(kl.sum().item()); cnt += b - a
                del hb, lg, qlp, t, kl
        res[gname] = tot / max(cnt, 1)
        del tmm
        if verbose: print(f'[stage3] eval {gname}: KL={res[gname]:.6f} n={cnt}', flush=True)
    del W; torch.cuda.empty_cache()
    return res


def dual_gate(bc, bp, cc, cp):
    geo_b = math.sqrt(max(bc, 1e-30) * max(bp, 1e-30))
    geo_c = math.sqrt(max(cc, 1e-30) * max(cp, 1e-30))
    rel_c = (cc - bc) / max(bc, 1e-30); rel_p = (cp - bp) / max(bp, 1e-30)
    imp_c = cc < bc; imp_p = cp < bp
    both = bool(imp_c and imp_p)
    reg = rel_p if imp_c else rel_c
    one = bool((imp_c != imp_p) and reg < 0.005 and geo_c < geo_b)
    return bool((both or one) and geo_c < geo_b), dict(
        base_geo=geo_b, cand_geo=geo_c, rel_chat=rel_c, rel_prose=rel_p,
        improve_chat=bool(imp_c), improve_prose=bool(imp_p), both_improve=both,
        one_clean_small_regress=one)


def refresh_manifest(d: Path, tier: str):
    meta_p = d / 'checkpoint_meta.json'
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    files = sorted([f for f in d.iterdir() if f.is_file() and f.name != 'SHA256SUMS'])
    text_bytes = sum(int(f.stat().st_size) for f in files if f.name != 'vision.safetensors')
    total_bytes = sum(int(f.stat().st_size) for f in files)
    meta['text_bytes'] = text_bytes
    meta['total_with_vision_bytes'] = total_bytes
    meta['vision_bytes'] = int((d / 'vision.safetensors').stat().st_size) if (d / 'vision.safetensors').exists() else 0
    q = C.Q2K_BYTES if tier == '2.25' else C.Q3KS_BYTES
    meta['competitor_file_bytes'] = q
    meta['text_margin_bytes'] = int(q - text_bytes)
    meta['text_under_competitor'] = bool(text_bytes < q)
    meta['sha256sums_entries'] = len(files) + 1
    meta_p.write_text(json.dumps(meta, indent=2, sort_keys=True))
    files = sorted([f for f in d.iterdir() if f.is_file() and f.name != 'SHA256SUMS'])
    lines = []
    for f in files:
        h = hashlib.sha256()
        with open(f, 'rb') as fh:
            while True:
                b = fh.read(32 * 2**20)
                if not b: break
                h.update(b)
        lines.append(f'{h.hexdigest()}  {f.name}')
    (d / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.25,3.00')
    args = ap.parse_args()
    t0 = time.time()
    out_all = C.RES / 'step3_stage168.jsonl'
    out_all.unlink(missing_ok=True)
    for t in args.tiers.split(','):
        (C.RES / f'step3_stage168_{t}.jsonl').unlink(missing_ok=True)
    # sanity: guard teacher logprobs must be valid normalized logprob rows
    for gname in ('guard_chat_tr', 'guard_chat_va', 'guard_prose_tr', 'guard_prose_va'):
        gp = C.TEACHER / 'guards' / f'{gname}.f16.npy'
        gm = np.load(str(gp), mmap_mode='r')
        row = np.asarray(gm[0, 0], dtype=np.float32)
        mass = float(np.exp(row).sum())
        assert 0.99 < mass < 1.01 and float(np.abs(row).max()) > 0.1, (gname, mass)
    z = np.load(C.CAL_NPZ)
    # source lm_head BF16 for scale refit
    wm = json.load(open(C.SRC / 'model.safetensors.index.json'))['weight_map']
    with safe_open(str(C.SRC / wm['lm_head.weight']), framework='pt', device='cpu') as fh:
        Wsrc = fh.get_tensor('lm_head.weight').to('cpu', dtype=torch.bfloat16).contiguous()
    for tier in args.tiers.split(','):
        d = C.CKPT[tier]
        runner = QuantSageRunner(d)
        embed = load_file(str(d / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(torch.bfloat16)
        hidden_in = {}
        for gname, gkey, T in GROUPS:
            arr = torch.from_numpy(np.ascontiguousarray(z[gkey]).astype(np.int64))
            hidden_in[gname] = F.embedding(arr, embed).to(torch.bfloat16).contiguous()
        del embed; gc.collect(); torch.cuda.empty_cache()
        hidden = propagate_guards(d, runner, hidden_in)
        del hidden_in; gc.collect()
        # unpack hidden rows T-1 for eval: hidden[g] has T positions; but guard targets are from position t->t+1
        # eval_guard_kl slices :T-1 already.
        fin = load_file(str(d / 'final.safetensors'))['norm.weight'].to(DEV, dtype=torch.bfloat16).contiguous()
        lm = load_file(str(d / 'lm_head.safetensors'))
        lm_q = lm['lm_head.weight'].contiguous(); lm_s = lm['lm_head.scales'].to(torch.float16).contiguous()
        # ---------------- Stage3a final_norm ----------------
        val_base = eval_guard_kl(hidden, fin, lm_q, lm_s, ['va_chat', 'va_prose'], verbose=True)
        train_base = eval_guard_kl(hidden, fin, lm_q, lm_s, ['tr_chat', 'tr_prose'])
        best_alpha = 1.0; best_tr = math.sqrt(train_base['tr_chat'] * train_base['tr_prose'])
        alpha_recs = []
        for alpha in (0.98, 0.99, 1.01, 1.02):
            w_cand = ((float(alpha) * (1.0 + fin.float())) - 1.0).to(torch.bfloat16)
            tr = eval_guard_kl(hidden, w_cand, lm_q, lm_s, ['tr_chat', 'tr_prose'])
            g = math.sqrt(tr['tr_chat'] * tr['tr_prose'])
            alpha_recs.append(dict(alpha=alpha, tr_chat=tr['tr_chat'], tr_prose=tr['tr_prose'], geo=g))
            if g < best_tr:
                best_tr = g; best_alpha = alpha
            del w_cand
        acc_fn = False; fn_rec = dict(kind='stage3_final_norm', tier=tier, base_val=val_base,
                                      base_train=train_base, candidates=alpha_recs,
                                      chosen_alpha=best_alpha, accepted=False)
        if best_alpha != 1.0:
            fin_cand = ((float(best_alpha) * (1.0 + fin.float())) - 1.0).to(torch.bfloat16).contiguous()
            val_c = eval_guard_kl(hidden, fin_cand, lm_q, lm_s, ['va_chat', 'va_prose'], verbose=True)
            ok, ginfo = dual_gate(val_base['va_chat'], val_base['va_prose'],
                                  val_c['va_chat'], val_c['va_prose'])
            fn_rec.update(candidate_val=val_c, gate=ginfo)
            if ok:
                tmp = C.WORK / 'stage3_final.safetensors'
                save_file({'norm.weight': fin_cand.cpu()}, str(tmp),
                          metadata={'format': 'welq_sage_a15_final_v1'})
                os.replace(tmp, d / 'final.safetensors')
                fin = fin_cand; acc_fn = True; fn_rec['accepted'] = True
                val_base = val_c
            del fin_cand
        print('[stage3]', json.dumps({k: v for k, v in fn_rec.items() if k != 'candidates'}, default=str)[:500], flush=True)
        C.append(C.RES / f'step3_stage168_{tier}.jsonl', fn_rec)
        # ---------------- Stage3b lm_head H-refit scales ----------------
        # train input second moment of normalized hidden rows (current accepted final norm)
        H = torch.zeros((C.HIDDEN, C.HIDDEN), dtype=torch.float32, device=DEV)
        ntok = 0
        for gname in ('tr_chat', 'tr_prose'):
            hid = hidden[gname]
            for s in range(hid.shape[0]):
                for a in range(0, 512, 64):
                    b = min(512, a + 64)
                    hb = _norm_bf16(hid[s, a:b].to(DEV), fin).float()
                    H.add_(hb.T @ hb); ntok += b - a
        H /= float(max(ntok, 1))
        V = int(C.VOCAB); N = int(C.HIDDEN)
        s_new = torch.empty(V, dtype=torch.float16)
        t0s = time.time()
        for a in range(0, V, 4096):
            b = min(V, a + 4096)
            q = lm_q[a:b].to(DEV).float()
            qH = q @ H
            Wc = Wsrc[a:b].to(DEV).float()
            num = (qH * Wc).sum(1)
            den = (qH * q).sum(1).clamp_min(1e-30)
            sc = (num / den).clamp(1e-6, 1.0).to(torch.float16).cpu()
            s_new[a:b] = sc
            del q, qH, Wc, num, den, sc
            if (a // 4096) % 16 == 0:
                print(f'[stage3] {tier} lm scale refit {b}/{V} wall={time.time()-t0s:.0f}s', flush=True)
        # compare base (currently lm_s) vs candidate on val groups
        val_lm_base = eval_guard_kl(hidden, fin, lm_q, lm_s, ['va_chat', 'va_prose'])
        val_lm_cand = eval_guard_kl(hidden, fin, lm_q, s_new, ['va_chat', 'va_prose'], verbose=True)
        ok, ginfo = dual_gate(val_lm_base['va_chat'], val_lm_base['va_prose'],
                              val_lm_cand['va_chat'], val_lm_cand['va_prose'])
        lm_rec = dict(kind='stage3_lm_scales', tier=tier, base_val=val_lm_base,
                      candidate_val=val_lm_cand, gate=ginfo, accepted=False,
                      refit_tokens=int(ntok), scale_delta_max=float((s_new.float() - lm_s.float()).abs().max()),
                      scale_ratio_min=float((s_new.float() / lm_s.float().clamp_min(1e-12)).min()),
                      scale_ratio_max=float((s_new.float() / lm_s.float().clamp_min(1e-12)).max()))
        if ok:
            tmp = C.WORK / 'stage3_lm_head.safetensors'
            save_file({'lm_head.weight': lm_q, 'lm_head.scales': s_new},
                      str(tmp), metadata={'format': 'welq_sage_a15_lm_head_int8_v1',
                                          'rows': str(V), 'cols': str(N),
                                          'quant_recipe': 'LDLQ2_BCD2_hweighted'})
            os.replace(tmp, d / 'lm_head.safetensors')
            lm_s = s_new; lm_rec['accepted'] = True
        print('[stage3]', json.dumps(lm_rec, default=str)[:500], flush=True)
        C.append(C.RES / f'step3_stage168_{tier}.jsonl', lm_rec)
        refresh_manifest(d, tier)
        rec_all = dict(kind='stage3_summary168', tier=tier, final_norm_accepted=bool(acc_fn),
                       lm_scales_accepted=bool(lm_rec['accepted']),
                       final_norm_gate=fn_rec.get('gate'), lm_scales_gate=lm_rec.get('gate'),
                       wall_s=round(time.time() - t0, 1), disk_free_gib=C.disk_free_gib())
        C.append(out_all, rec_all)
        del hidden, runner, fin, lm_q, lm_s, s_new
        gc.collect(); torch.cuda.empty_cache()
    print('STAGE3_168 DONE', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
