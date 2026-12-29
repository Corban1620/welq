"""exp158 Stage3b: KL-guarded final_norm polish on clean-calibration train/val windows.

Train = clean-cal win26 first512 per source (2,560 tok -> 2,555 predictions);
held-out val = win27 first256 per source (1,280 tok -> 1,275 predictions).
Propagates the packed checkpoint once to pre-final hidden, builds exact BF16 teacher
log-probabilities from cached pre-final hidden + exact BF16 lm_head, optimizes only
the existing 3072-dim final_norm weight (fp32 master -> BF16; same 6150-byte final
tensor) on train KL, and accepts ONLY if held-out calibration-val KL vs exact BF16
teacher strictly improves (otherwise final.safetensors stays untouched)."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common158 as C
from safetensors.torch import load_file, save_file
from welq.models.nemochonk import (NemoChonkTextConfig, rms_norm, wide_read, decoder_layer_forward)
from welq.quant.nemochonk_packed import read_layer_file, decode_layer_state, decode_int8_packed

DEV = torch.device('cuda:0')


@torch.no_grad()
def propagate_train_val(ckpt, cfg, tr_ids, va_ids):
    emb = load_file(str(ckpt / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(DEV, dtype=torch.bfloat16)
    tr = F.embedding(torch.from_numpy(tr_ids).to(DEV), emb).to(torch.bfloat16)  # [5,512,H]
    va_raw = F.embedding(torch.from_numpy(va_ids).to(DEV), emb).to(torch.bfloat16)  # [5,256,H]
    # pad val to 512 with zero embeddings; causal architecture => outputs at 0..255 unaffected
    va = torch.zeros((va_raw.shape[0], tr.shape[1], tr.shape[2]), dtype=torch.bfloat16, device=DEV)
    va[:, :va_raw.shape[1]] = va_raw
    x = torch.cat([tr, va], dim=0).unsqueeze(2).expand(10, tr.shape[1], 3, tr.shape[2]).contiguous()
    del emb, tr, va_raw, va
    for L in range(C.N_LAYERS):
        raw, dense, exp, info = read_layer_file(ckpt / f'layer_{L:02d}.safetensors')
        w = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=True)
        x = decoder_layer_forward(x, w, cfg, cfg.layer_specs[L]).to(torch.bfloat16).contiguous()
        del w, raw, dense, exp, info
        torch.cuda.empty_cache()
        if (L + 1) % 8 == 0:
            print(f'[tail158] packed hidden L{L+1}/40', flush=True)
    fin = load_file(str(ckpt / 'final.safetensors'))
    rl = fin['wide_residual_readout.read_logit'].to(DEV, dtype=torch.bfloat16).contiguous()
    g0 = fin['norm.weight'].to(DEV, dtype=torch.bfloat16).contiguous()
    pre = wide_read(x, rl)  # BF16 [10,512,H]
    del x, rl, fin
    return pre[:5, :C.STAGE3_TR_SEG - 1].contiguous(), pre[5:, :C.STAGE3_VA_SEG - 1].contiguous(), g0


def load_teacher_pre_tr_va():
    tr = np.load(C.TEACHER / 'cal_tr_pre.npy', mmap_mode='r')
    va = np.load(C.TEACHER / 'cal_val_pre.npy', mmap_mode='r')
    tr = np.array(tr, dtype=np.uint16).reshape(len(C.SOURCES), C.STAGE3_TR_SEG, C.HIDDEN)
    va = np.array(va, dtype=np.uint16).reshape(len(C.SOURCES), C.STAGE3_VA_SEG, C.HIDDEN)
    ttr = torch.from_numpy(tr.view(np.int16)).view(torch.bfloat16).contiguous()[:, :C.STAGE3_TR_SEG - 1]
    tva = torch.from_numpy(va.view(np.int16)).view(torch.bfloat16).contiguous()[:, :C.STAGE3_VA_SEG - 1]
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
                print(f'[tail158] teacher logp {name} {b}/{n} wall={time.time()-t0:.1f}s', flush=True)
        del h
        outs.append(out)
    return outs[0], outs[1]


@torch.no_grad()
def eval_val_kl(pre_va, g_bf, norm_stats, lp_va, W_q_f32, cfg, chunk=64):
    # pre_va [5,255,H] BF16; norm_stats not used
    x = pre_va.reshape(-1, C.HIDDEN)
    xr = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    hb = (xr * g_bf.float()).to(torch.bfloat16)
    n = hb.shape[0]; tot = 0.0; cnt = 0
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        lg = F.linear(hb[a:b].float(), W_q_f32)
        ql = torch.log_softmax(lg, dim=-1)
        tl = lp_va[a:b].float()
        p = tl.exp()
        kl = (p * (tl - ql)).sum(-1)
        tot += float(kl.sum().item()); cnt += b - a
        del lg, ql, tl, p, kl
    return tot / max(1, cnt)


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
    out = C.RES / f'step3_tail_{tag}.jsonl'; out.unlink(missing_ok=True)
    cfg = NemoChonkTextConfig.from_json(ckpt / 'config.json')
    cal = C.load_cal()
    tr_ids = cal[:, C.TRAIN_WIN, :C.STAGE3_TR_SEG].astype(np.int64)
    va_ids = cal[:, C.VAL_WIN, :C.STAGE3_VA_SEG].astype(np.int64)
    ttr, tva = load_teacher_pre_tr_va()
    pre_tr, pre_va, g0_bf = propagate_train_val(ckpt, cfg, tr_ids, va_ids)
    print(f'[tail158:{tier}] propagated packed hidden; train/val positions {pre_tr.shape}/{pre_va.shape}', flush=True)
    # exact teacher norm from checkpoint final.safetensors (source frozen norm) and teacher head file
    from safetensors import safe_open
    with safe_open(str(C.TEACHER / 'lm_head_bf16.safetensors'), framework='pt', device='cpu') as f:
        W_t = f.get_tensor('lm_head.weight').to(DEV, dtype=torch.float32).contiguous()
        if 'norm.weight' in set(f.keys()):
            teacher_norm = f.get_tensor('norm.weight').to(DEV, dtype=torch.bfloat16).contiguous()
        else:
            teacher_norm = g0_bf.clone()
    lp_tr, lp_va = teacher_logprobs(ttr, tva, teacher_norm, W_t, cfg, args.chunk)
    del W_t, ttr, tva
    torch.cuda.empty_cache()
    lm = load_file(str(ckpt / 'lm_head.safetensors'))
    W_q = decode_int8_packed(lm['lm_head.weight'], lm['lm_head.scales'], out_device='cpu').to(DEV, dtype=torch.float32).contiguous()
    del lm
    torch.cuda.empty_cache()
    base_val = eval_val_kl(pre_va, g0_bf, None, lp_va, W_q, cfg, args.chunk)
    print(f'[tail158:{tier}] BASE val KL {base_val:.8f} val_tokens={pre_va.shape[0]*pre_va.shape[1]}', flush=True)
    # optimization on train KL (mean over train tokens)
    xr_all = pre_tr.reshape(-1, C.HIDDEN)
    xf = xr_all.float()
    xr = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    N = xr.shape[0]
    g = g0_bf.float().clone().detach()
    m1 = torch.zeros_like(g); v2 = torch.zeros_like(g)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_val = base_val; best_g = g0_bf.clone(); hist = []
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
            vv = eval_val_kl(pre_va, gb, None, lp_va, W_q, cfg, args.chunk)
            hist.append(dict(step=step + 1, train_kl=float(loss_sum / N), val_kl=float(vv),
                             delta_mean=float((g - g0_bf.float()).abs().mean().item())))
            print(f'[tail158:{tier}] step {step+1}/{args.steps} train_kl {loss_sum/N:.6f} val_kl {vv:.8f} '
                  f'delta {float((g-g0_bf.float()).abs().mean()):.4f} wall={time.time()-ts:.1f}s', flush=True)
            if vv < best_val:
                best_val = vv; best_g = gb.clone()
            del gb; torch.cuda.empty_cache()
    vv_final = eval_val_kl(pre_va, best_g, None, lp_va, W_q, cfg, args.chunk)
    accepted = bool(vv_final < base_val and not args.dry_run)
    if accepted:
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
        # verify reloaded weight gives same held-out val KL
        g_chk = re['norm.weight'].to(DEV, dtype=torch.bfloat16)
        vv_reload = eval_val_kl(pre_va, g_chk, None, lp_va, W_q, cfg, args.chunk)
        if vv_reload < base_val:
            vv_final = vv_reload
        else:
            # strict guard: restore original final.safetensors untouched
            save_file({k: v.contiguous().cpu() for k, v in orig_fin.items()},
                      str(ckpt / '.final.orig.tmp.safetensors'), metadata={'welq_format': 'nemochonk146'})
            os.replace(ckpt / '.final.orig.tmp.safetensors', ckpt / 'final.safetensors')
            accepted = False; vv_final = base_val
        del re, g_chk, orig_fin
    else:
        vv_final = base_val if not accepted else vv_final
    rec = dict(kind='tail_kl_polish158', tier=tier, train_windows=1, val_windows=1,
               train_window=C.TRAIN_WIN, val_window=C.VAL_WIN,
               train_tokens=int(N), val_tokens=int(pre_va.shape[0] * pre_va.shape[1]),
               base_val_kl=float(base_val), best_val_kl=float(best_val),
               val_kl_after=float(vv_final),
               val_kl_reduction_pct=float(100.0 * (1.0 - vv_final / max(base_val, 1e-30))),
               accepted=bool(accepted), train_kl_last=float(hist[-1]['train_kl']) if hist else None,
               fixed_tensor_bytes=C.FINAL_BYTES, fixed_bytes_unchanged=True,
               steps=args.steps, lr=args.lr, hist=hist, gate='accept iff held-out cal-val KL strictly improves',
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    C.append(out, dict(kind='tail_kl_summary158', tier=tier, accepted=bool(accepted),
                       base_val_kl=float(base_val), val_kl_after=float(vv_final),
                       fixed_tensor_bytes=C.FINAL_BYTES))
    print('[tail158] DONE', tier, json.dumps({k: rec[k] for k in (
        'accepted','base_val_kl','val_kl_after','val_kl_reduction_pct','wall_s')}, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
