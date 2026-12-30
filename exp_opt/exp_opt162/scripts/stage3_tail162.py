"""exp162 Stage3b: dual-domain KL-guarded final_norm polish.

Train on 5 held-out chat guard windows (5x512) + 5 held-out FineWeb-Edu prose
guard windows (5x512); evaluate held-out val on 5 chat (5x256) + 5 prose
(5x256) disjoint splits. Optimize only final_norm fp32 master -> BF16 (same
6150-byte final.safetensors). Accept only under the strict dual-val gate:
both splits improve, or one improves cleanly and the other regresses <0.5%
with geometric mean KL strictly improving.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common162 as C
from safetensors.torch import load_file, save_file
from welq.models.nemochonk import (NemoChonkTextConfig, rms_norm, wide_read, decoder_layer_forward)
from welq.quant.nemochonk_packed import read_layer_file, decode_layer_state, decode_int8_packed

DEV = torch.device('cuda:0')


@torch.no_grad()
def propagate_guard_set(ckpt, cfg, ids_np, valid_len):
    emb = load_file(str(ckpt / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(DEV, dtype=torch.bfloat16)
    x = F.embedding(torch.from_numpy(ids_np.astype(np.int64)).to(DEV), emb).to(torch.bfloat16)
    Tpad = 512
    if x.shape[1] < Tpad:
        xp = torch.zeros((x.shape[0], Tpad, x.shape[2]), dtype=torch.bfloat16, device=DEV)
        xp[:, :x.shape[1]] = x; x = xp
    x = x.unsqueeze(2).expand(x.shape[0], Tpad, 3, x.shape[2]).contiguous()
    del emb
    for L in range(C.N_LAYERS):
        raw, dense, exp, info = read_layer_file(ckpt / f'layer_{L:02d}.safetensors')
        w = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=True)
        x = decoder_layer_forward(x, w, cfg, cfg.layer_specs[L]).to(torch.bfloat16).contiguous()
        del w, raw, dense, exp, info
        torch.cuda.empty_cache()
        if (L + 1) % 8 == 0:
            print(f'[tail162] packed hidden L{L+1}/40', flush=True)
    fin = load_file(str(ckpt / 'final.safetensors'))
    rl = fin['wide_residual_readout.read_logit'].to(DEV, dtype=torch.bfloat16).contiguous()
    g0 = fin['norm.weight'].to(DEV, dtype=torch.bfloat16).contiguous()
    pre = wide_read(x, rl)
    del x, rl, fin
    return pre[:, :valid_len].contiguous(), g0


def load_teacher_guard():
    def load(fn, nseq, T):
        a = np.load(C.TEACHER / fn, mmap_mode='r')
        a = np.array(a, dtype=np.uint16).reshape(nseq, T, C.HIDDEN)
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).contiguous()
    ttr = torch.cat([load('cal_tr_chat_pre.npy', 5, 512), load('cal_tr_prose_pre.npy', 5, 512)], 0)[:, :511]
    tva = torch.cat([load('cal_val_chat_pre.npy', 5, 256), load('cal_val_prose_pre.npy', 5, 256)], 0)[:, :255]
    return ttr, tva


@torch.no_grad()
def teacher_logprobs(ttr, tva, teacher_norm, W_t_f32, cfg, chunk=64):
    outs = []
    for name, t in (('train', ttr), ('val', tva)):
        h = rms_norm(t.reshape(-1, C.HIDDEN).to(DEV), teacher_norm, cfg.rms_norm_eps).float()
        n = h.shape[0]; out = torch.empty((n, C.VOCAB), dtype=torch.float16, device=DEV)
        t0 = time.time()
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            lg = F.linear(h[a:b], W_t_f32)
            lp = torch.log_softmax(lg.float(), dim=-1)
            out[a:b] = lp.to(torch.float16)
            del lg, lp
            if (a // chunk) % 8 == 0:
                print(f'[tail162] teacher logp {name} {b}/{n} wall={time.time()-t0:.1f}s', flush=True)
        del h
        outs.append(out)
    return outs[0], outs[1]


def dual_gate(bc, bp, cc, cp):
    geo_b = math.sqrt(max(bc, 1e-30) * max(bp, 1e-30))
    geo_c = math.sqrt(max(cc, 1e-30) * max(cp, 1e-30))
    rel_c = (cc - bc) / max(bc, 1e-30); rel_p = (cp - bp) / max(bp, 1e-30)
    imp_c = cc < bc; imp_p = cp < bp
    both = bool(imp_c and imp_p)
    reg = rel_p if imp_c else rel_c
    one = bool((imp_c != imp_p) and reg < 0.005 and geo_c < geo_b)
    return bool((both or one) and geo_c < geo_b), dict(
        base_geo=geo_b, cand_geo=geo_c, rel_c=rel_c, rel_p=rel_p,
        improve_chat=bool(imp_c), improve_prose=bool(imp_p),
        both_improve=both, one_clean_small_regress=one)


@torch.no_grad()
def eval_val_dual(pre_va, g_bf, lp_va, W_q_f32, cfg, chunk=64):
    # pre_va [10,255,H]: first 5 chat, next 5 prose; lp_va [10*255,V]
    res = {}
    flat_lp = lp_va.reshape(-1, C.VOCAB)
    for name, sl in (('chat', slice(0, 5)), ('prose', slice(5, 10))):
        pv = pre_va[sl].reshape(-1, C.HIDDEN)
        lp = flat_lp[sl.start * 255:sl.stop * 255]
        xf = pv.float()
        xr = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
        hb = (xr * g_bf.float()).to(torch.bfloat16)
        n = hb.shape[0]; tot = 0.0; cnt = 0
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            lg = F.linear(hb[a:b].float(), W_q_f32)
            ql = torch.log_softmax(lg, dim=-1)
            tl = lp[a:b].float()
            p = tl.exp()
            kl = (p * (tl - ql)).sum(-1)
            tot += float(kl.sum().item()); cnt += b - a
            del lg, ql, tl, p, kl
        res[name] = (tot / max(1, cnt), cnt)
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    t0 = time.time(); tier = args.tier; tag = C.TAG[tier]; ckpt = C.CKPT[tier]
    out = C.RES / f'step3_tail162_{tag}.jsonl'; out.unlink(missing_ok=True)
    cfg = NemoChonkTextConfig.from_json(ckpt / 'config.json')
    cal = C.load_cal_v2()
    tr_chat = cal['guard_chat_tr']; tr_prose = cal['guard_prose_tr']
    va_chat = cal['guard_chat_va']; va_prose = cal['guard_prose_va']
    tr_ids = np.concatenate([tr_chat, tr_prose], axis=0)      # [10,512]
    va_ids = np.concatenate([va_chat, va_prose], axis=0)      # [10,256]
    ttr, tva = load_teacher_guard()
    pre_tr, g0_bf = propagate_guard_set(ckpt, cfg, tr_ids, 511)
    pre_va, _ = propagate_guard_set(ckpt, cfg, va_ids, 255)
    print(f'[tail162:{tier}] propagated packed hidden; train={tuple(pre_tr.shape)} val={tuple(pre_va.shape)}', flush=True)
    from safetensors import safe_open
    with safe_open(str(C.TEACHER / 'lm_head_bf16.safetensors'), framework='pt', device='cpu') as f:
        W_t = f.get_tensor('lm_head.weight').to(DEV, dtype=torch.float32).contiguous()
        keys = set(f.keys())
        teacher_norm = (f.get_tensor('norm.weight').to(DEV, dtype=torch.bfloat16).contiguous()
                        if 'norm.weight' in keys else g0_bf.clone())
    lp_tr, lp_va = teacher_logprobs(ttr, tva, teacher_norm, W_t, cfg, args.chunk)
    del W_t, ttr, tva
    torch.cuda.empty_cache()
    lm = load_file(str(ckpt / 'lm_head.safetensors'))
    W_q = decode_int8_packed(lm['lm_head.weight'], lm['lm_head.scales'], out_device='cpu').to(DEV, dtype=torch.float32).contiguous()
    del lm
    torch.cuda.empty_cache()
    base = eval_val_dual(pre_va, g0_bf, lp_va, W_q, cfg, args.chunk)
    bc, bcn = base['chat']; bp, bpn = base['prose']
    print(f'[tail162:{tier}] BASE val_KL chat={bc:.8f} prose={bp:.8f} tokens={bcn}/{bpn}', flush=True)
    # optimization on combined held-out train chat+prose token KL
    xr_all = pre_tr.reshape(-1, C.HIDDEN)
    xf = xr_all.float()
    xr = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    N = xr.shape[0]
    g = g0_bf.float().clone().detach()
    m1 = torch.zeros_like(g); v2 = torch.zeros_like(g)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []; best = None
    for step in range(args.steps):
        ts = time.time(); grad = torch.zeros_like(g); loss_sum = 0.0
        for a in range(0, N, args.chunk):
            b = min(N, a + args.chunk)
            hb = (xr[a:b] * g).to(torch.bfloat16)
            lg = F.linear(hb.float(), W_q)
            ql = torch.log_softmax(lg, dim=-1)
            tl = lp_tr[a:b].float(); p = tl.exp()
            kl = (p * (tl - ql)).sum(-1)
            loss_sum += float(kl.sum().item())
            diff = (ql.exp() - p) / float(N)
            gh = torch.matmul(diff, W_q)
            grad += (gh * xr[a:b]).sum(0)
            del hb, lg, ql, tl, p, kl, diff, gh
        grad += 1e-5 * (g - g0_bf.float())
        m1 = b1 * m1 + (1 - b1) * grad
        v2 = b2 * v2 + (1 - b2) * grad * grad
        mh = m1 / (1 - b1 ** (step + 1)); vh = v2 / (1 - b2 ** (step + 1))
        g = g0_bf.float() + ((g - g0_bf.float()) - args.lr * mh / (vh.sqrt() + eps)).clamp(-0.05, 0.05)
        if (step + 1) % 2 == 0 or step == args.steps - 1 or step == 0:
            gb = g.to(torch.bfloat16).to(DEV).contiguous()
            vv = eval_val_dual(pre_va, gb, lp_va, W_q, cfg, args.chunk)
            vc, vcn = vv['chat']; vp, vpn = vv['prose']
            ok, dg = dual_gate(bc, bp, vc, vp)
            hist.append(dict(step=step + 1, train_kl=float(loss_sum / N),
                             val_kl_chat=float(vc), val_kl_prose=float(vp),
                             cand_geo_kl=float(dg['cand_geo']), gate_pass=bool(ok),
                             delta_mean=float((g - g0_bf.float()).abs().mean().item())))
            print(f'[tail162:{tier}] step {step+1}/{args.steps} train_kl {loss_sum/N:.6f} '
                  f'val chat {vc:.8f} prose {vp:.8f} geo {dg["cand_geo"]:.8f} gate={ok} '
                  f'delta {float((g-g0_bf.float()).abs().mean()):.4f} wall={time.time()-ts:.1f}s', flush=True)
            if ok and (best is None or dg['cand_geo'] < best['geo']):
                best = dict(geo=dg['cand_geo'], chat=float(vc), prose=float(vp),
                            g=gb.clone(), step=step + 1, diag=dg)
            del gb; torch.cuda.empty_cache()
    accepted = bool(best is not None and not args.dry_run)
    final_chat, final_prose = bc, bp
    final_geo = math.sqrt(bc * bp)
    if accepted:
        best_g = best['g']
        fin = load_file(str(ckpt / 'final.safetensors'))
        orig_fin = {k: v.clone() for k, v in fin.items()}
        fin['norm.weight'] = best_g.to('cpu', dtype=torch.bfloat16).contiguous()
        tmp = ckpt / '.final.tmp.safetensors'
        save_file({k: v.contiguous().cpu() for k, v in fin.items()}, str(tmp),
                  metadata={'welq_format': 'nemochonk146'})
        os.replace(tmp, ckpt / 'final.safetensors')
        re = load_file(str(ckpt / 'final.safetensors'))
        got_b = sum(int(v.numel() * v.element_size()) for v in re.values())
        assert got_b == C.FINAL_BYTES, got_b
        g_chk = re['norm.weight'].to(DEV, dtype=torch.bfloat16)
        vv_reload = eval_val_dual(pre_va, g_chk, lp_va, W_q, cfg, args.chunk)
        rc, _ = vv_reload['chat']; rp, _ = vv_reload['prose']
        ok_reload, dg_reload = dual_gate(bc, bp, rc, rp)
        if ok_reload:
            final_chat, final_prose = float(rc), float(rp)
            final_geo = float(dg_reload['cand_geo'])
        else:
            save_file({k: v.contiguous().cpu() for k, v in orig_fin.items()},
                      str(ckpt / '.final.orig.tmp.safetensors'), metadata={'welq_format': 'nemochonk146'})
            os.replace(ckpt / '.final.orig.tmp.safetensors', ckpt / 'final.safetensors')
            accepted = False; final_chat, final_prose = float(bc), float(bp)
        del re, g_chk, orig_fin
    base_geo = math.sqrt(bc * bp)
    rec = dict(kind='tail_kl_polish162', tier=tier,
               train_sequences=10, val_sequences=10,
               train_tokens=int(N), val_tokens_chat=int(bcn), val_tokens_prose=int(bpn),
               base_val_kl_chat=float(bc), base_val_kl_prose=float(bp),
               base_geo_kl=float(base_geo),
               best_geo_kl=float(best['geo']) if best else None,
               val_kl_after_chat=float(final_chat), val_kl_after_prose=float(final_prose),
               val_geo_after=float(final_geo),
               val_kl_reduction_pct_chat=float(100.0 * (1.0 - final_chat / max(bc, 1e-30))),
               val_kl_reduction_pct_prose=float(100.0 * (1.0 - final_prose / max(bp, 1e-30))),
               geo_reduction_pct=float(100.0 * (1.0 - final_geo / max(base_geo, 1e-30))),
               accepted=bool(accepted), train_kl_last=float(hist[-1]['train_kl']) if hist else None,
               fixed_tensor_bytes=C.FINAL_BYTES, fixed_bytes_unchanged=True,
               steps=args.steps, lr=args.lr, hist=hist,
               gate='accept iff both val chat+prose improve OR one improves cleanly and other regresses <0.5% with geometric mean strictly improving',
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    C.append(out, dict(kind='tail_kl_summary162', tier=tier, accepted=bool(accepted),
                       base_val_kl_chat=float(bc), base_val_kl_prose=float(bp),
                       val_kl_after_chat=float(final_chat), val_kl_after_prose=float(final_prose),
                       base_geo_kl=float(base_geo), val_geo_after=float(final_geo),
                       fixed_tensor_bytes=C.FINAL_BYTES))
    print('[tail162] DONE', tier, json.dumps({k: rec[k] for k in (
        'accepted','base_val_kl_chat','base_val_kl_prose','val_kl_after_chat','val_kl_after_prose',
        'base_geo_kl','val_geo_after','geo_reduction_pct','wall_s')}, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
