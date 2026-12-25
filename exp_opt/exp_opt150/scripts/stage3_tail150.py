"""exp150 Step 2 Stage3b: validation-gated tail polish (`polish_tail_kl`).

Evaluates the quantized 52-layer body on disjoint tail train/val windows (cal_sc_muse
on-policy windows 35/37, seg 512/256), caches pre-final-norm hidden states, then tunes
only the existing BF16 final_norm weight (fp32 master -> BF16; same shape/dtype/bytes)
with Adam on exact cached BF16 teacher log-probabilities (mean KL). A held-out tail
validation KL gate (computed with the exact dense H-weighted residual INT4 head and
BF16 final norm) accepts the candidate only if validation KL strictly improves; accepted
write is atomic zero-pickle safetensors replacement of non_layer.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common150 as C
from welq.models.muse_glimmer import (MuseConfig, layer_forward, rms_norm_weightless,
    rms_norm_weight, final_norm, logits_from_hidden, dequant_hwres_head)
from welq.quant.muse_packed import dequantize_layer
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file, compare_structs

TIER_SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
TR_W, VA_W = 35, 37
TR_SEG, VA_SEG = 512, 256


@torch.no_grad()
def get_hidden_pre(ckpt, cfg, cal, dev):
    """Propagate tail windows through all 52 quantized layers; return pre-finalnorm hidden."""
    seqs = []
    meta = []
    for b in range(4):
        seqs.append(cal[b, TR_W, :TR_SEG].astype(np.int64)); meta.append(dict(bucket=b, split='train'))
    for b in range(4):
        seqs.append(cal[b, VA_W, :VA_SEG].astype(np.int64)); meta.append(dict(bucket=b, split='val'))
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16)
    X = []
    for ids_np in seqs:
        ids = torch.from_numpy(ids_np).to(dev)
        x = F.embedding(ids, emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps).contiguous()
        X.append(x)
    del emb, nl
    gc.collect(); torch.cuda.empty_cache()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        wq = dequantize_layer(ld, device=dev, build_dir=str(C.VBUILD))
        del ld
        for i in range(len(X)):
            pos = torch.arange(X[i].shape[0], device=dev, dtype=torch.long)
            X[i] = layer_forward(X[i], wq, cfg, L, pos).to(torch.bfloat16).contiguous()
            del pos
        del wq
        if (L + 1) % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[tail150] hidden L{L+1}/52 vram {torch.cuda.memory_allocated()/2**30:.2f}G', flush=True)
            gc.collect(); torch.cuda.empty_cache()
    return [x.cpu() for x in X], meta


def load_teacher(mm, offsets, split):
    # return list of (tokens, teacher_logprobs fp16 slice) in bucket order
    out = []
    for o in offsets:
        if split == 'train':
            out.append((int(o['bucket']), int(o['offset']), int(o['n_tokens'])))
        else:
            out.append((int(o['bucket']), int(o['offset']), int(o['n_tokens'])))
    return out


def teacher_chunk(mm, row0, row1):
    tl = torch.from_numpy(np.asarray(mm[row0:row1])).float()
    tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
    return tl


@torch.no_grad()
def eval_kl_tail(X_list, splits, meta, g_bf, Whead_bf, cfg, mm_off, mode, chunk=128):
    """Exact BF16-head KL over tail windows; splits selects train/val sequences."""
    mult = cfg.output_multiplier; cap = cfg.final_logit_softcapping
    tot = 0.0; ntok = 0
    for xi, m in zip(range(len(meta)), meta):
        if m['split'] != splits: continue
        xpre = X_list[xi].to('cuda:0')
        T = xpre.shape[0] - 1
        off = mm_off[m['bucket']][0]
        # normalize final norm exactly as model: BF16 input -> rms_norm_weight returns x.dtype (BF16)
        xf = final_norm(xpre, g_bf, cfg).to(torch.bfloat16)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            lg = F.linear(xf[a:b], Whead_bf).float()
            lg = torch.tanh(lg * mult / cap) * cap
            ql = torch.log_softmax(lg, dim=-1)
            tl = teacher_chunk(mm_off[m['bucket']][1], off + a, off + b).to('cuda:0')
            p = tl.exp()
            kl = (p * (tl - ql)).sum(-1)
            tot += float(kl.sum().item()); ntok += int(kl.numel())
            del lg, ql, tl, p, kl
        del xpre, xf
    return tot / max(1, ntok), ntok


@torch.no_grad()
def eval_kl_list_chunks(X_list, meta, g_bf, Whead_bf, cfg, mm_list, split, chunk=128):
    """Same as eval_kl_tail but mm_list indexed by bucket and split filtered."""
    mult = cfg.output_multiplier; cap = cfg.final_logit_softcapping
    tot = 0.0; ntok = 0
    for xi, m in enumerate(meta):
        if m['split'] != split: continue
        b = m['bucket']; xpre = X_list[xi].to('cuda:0'); T = xpre.shape[0] - 1
        xf = final_norm(xpre, g_bf, cfg).to(torch.bfloat16)
        mm, off = mm_list[b]
        for a in range(0, T, chunk):
            e = min(T, a + chunk)
            lg = F.linear(xf[a:e], Whead_bf).float()
            lg = torch.tanh(lg * mult / cap) * cap
            ql = torch.log_softmax(lg, dim=-1)
            tl = teacher_chunk(mm, off + a, off + e).to('cuda:0')
            p = tl.exp(); kl = (p * (tl - ql)).sum(-1)
            tot += float(kl.sum().item()); ntok += int(kl.numel())
            del lg, ql, tl, p, kl
        del xpre, xf
    return tot / max(1, ntok), ntok


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0'], required=True)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--chunk', type=int, default=128)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    tier = args.tier; tag, ckpt = TIER_SPECS[tier]
    t0 = time.time(); dev = torch.device('cuda:0')
    cfg = MuseConfig.from_dict(json.load(open(C.META / 'muse_config.json')))
    out_jsonl = C.RES / f'step3_tail_{tag}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    cal = np.load(C.CAL_NPZ)['tokens']
    cache_f = C.WORK / f'tail150_hidden_{tag}.pt'
    if cache_f.exists():
        hc = torch.load(str(cache_f), map_location='cpu', weights_only=False)
        Xpre = hc['hidden']; meta = hc['meta']
        if len(Xpre) != 8:
            cache_f.unlink(); hc = None
    else:
        hc = None
    if hc is None:
        Xpre, meta = get_hidden_pre(ckpt, cfg, cal, dev)
        torch.save(dict(hidden=Xpre, meta=meta), str(cache_f))
    assert len(Xpre) == 8 and len(meta) == 8
    # teacher memmaps + offsets
    tc = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tc['status'] == 'PASS'
    mm_tr = np.load(C.TEACHER / 'tail_train_logprobs.npy', mmap_mode='r')
    mm_va = np.load(C.TEACHER / 'tail_val_logprobs.npy', mmap_mode='r')
    assert mm_tr.shape == (4 * 511, cfg.vocab) and mm_va.shape == (4 * 255, cfg.vocab)
    tr_off = {int(o['bucket']): int(o['offset']) for o in tc['tail_train_offsets']}
    va_off = {int(o['bucket']): int(o['offset']) for o in tc['tail_val_offsets']}
    mm_list_tr = [(mm_tr, tr_off[b]) for b in range(4)]
    mm_list_va = [(mm_va, va_off[b]) for b in range(4)]
    # dense exact H-weighted residual head (BF16)
    hobj = load_struct_safetensors(C.WORK / 'head150' / 'lm_head_hwres_int4.safetensors')
    Whead_bf = dequant_hwres_head(hobj, device=dev, chunk=4096, out_dtype=torch.bfloat16).contiguous()
    del hobj; gc.collect(); torch.cuda.empty_cache()
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    g0_bf = nl['final_norm'].to(dev, dtype=torch.bfloat16).contiguous()
    g0 = g0_bf.float().clone()
    # exact baseline validation/train KL
    val_before, nv = eval_kl_list_chunks(Xpre, meta, g0_bf, Whead_bf, cfg, mm_list_va, 'val', args.chunk)
    tr_before, nt = eval_kl_list_chunks(Xpre, meta, g0_bf, Whead_bf, cfg, mm_list_tr, 'train', args.chunk)
    print(f'[tail150:{tag}] baseline val KL {val_before:.6f} ({nv} tok) train KL {tr_before:.6f} ({nt} tok)', flush=True)
    # Adam on final_norm fp32 master; manual backprop through rmsnorm*weight and softcap head
    Whead_f32 = Whead_bf.float().contiguous()
    g = g0.clone().detach().requires_grad_(False)
    m = torch.zeros_like(g); v = torch.zeros_like(g)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    mult = cfg.output_multiplier; cap = cfg.final_logit_softcapping
    # prepare training sequence list: xpre on GPU and teacher slices via memmap
    tr_items = []
    for xi, mmt in enumerate(meta):
        if mmt['split'] != 'train': continue
        xpre = Xpre[xi].to(dev)  # T,H BF16
        b = mmt['bucket']; off = tr_off[b]; T = xpre.shape[0] - 1
        tr_items.append((xpre, mm_tr, off, T))
    hist = []
    for step in range(args.steps):
        ts = time.time()
        g_grad = torch.zeros_like(g); loss_acc = 0.0; nacc = 0
        for xpre, mm, off, T in tr_items:
            xf32 = xpre.float()
            y = xf32 * torch.rsqrt(xf32.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
            for a in range(0, T, args.chunk):
                e = min(T, a + args.chunk)
                hfp = y[a:e] * g
                hbf = hfp.to(torch.bfloat16)
                lin = F.linear(hbf, Whead_bf).float()
                scaled = lin * mult
                th = torch.tanh(scaled / cap)
                lg = th * cap
                ql = torch.log_softmax(lg, dim=-1)
                tl = teacher_chunk(mm, off + a, off + e).to(dev)
                p = tl.exp()
                kl = (p * (tl - ql)).sum(-1)
                n = int(kl.numel())
                loss_acc += float(kl.sum().item()); nacc += n
                # dL/dlin = (softmax - p) * (1-th^2) * mult ; averaged over all tokens
                diff = (ql.exp() - p) * (1.0 - th * th) * (mult / float(nt))
                gh = torch.matmul(diff, Whead_f32)  # [c,H] fp32
                g_grad += (gh * y[a:e]).sum(0)
                del hfp, hbf, lin, scaled, th, lg, ql, tl, p, kl, diff, gh
            del xf32, y
        # tiny L2 anchor toward initial BF16 norm weight for stability
        g_grad += 1e-5 * (g - g0)
        m = beta1 * m + (1 - beta1) * g_grad
        v = beta2 * v + (1 - beta2) * (g_grad * g_grad)
        mh = m / (1 - beta1 ** (step + 1)); vh = v / (1 - beta2 ** (step + 1))
        step_delta = -args.lr * mh / (vh.sqrt() + eps)
        d_new = ((g - g0) + step_delta).clamp(-0.05, 0.05)
        g = g0 + d_new
        train_kl_now = loss_acc / max(1, nacc)
        hist.append(dict(step=step + 1, train_kl=train_kl_now,
                         g_abs_delta_mean=float((g - g0).abs().mean().item()),
                         wall_s=round(time.time() - ts, 2)))
        if (step + 1) % 4 == 0 or step == 0:
            print(f'[tail150:{tag}] step {step+1}/{args.steps} train_kl {train_kl_now:.6f} '
                  f'delta {hist[-1]["g_abs_delta_mean"]:.3e} wall {time.time()-ts:.2f}s', flush=True)
    # candidate BF16 final_norm
    g_new = g.to(torch.bfloat16).to(dev).contiguous()
    changed = not torch.equal(g_new.view(torch.int16), g0_bf.view(torch.int16))
    val_after, _ = eval_kl_list_chunks(Xpre, meta, g_new, Whead_bf, cfg, mm_list_va, 'val', args.chunk)
    tr_after, _ = eval_kl_list_chunks(Xpre, meta, g_new, Whead_bf, cfg, mm_list_tr, 'train', args.chunk)
    accept = bool(changed and val_after < val_before * (1.0 - 1e-6))
    saved = False
    if accept and not args.dry_run:
        nl_new = dict(nl)
        nl_new['final_norm'] = g_new.cpu().contiguous()
        nl_new['meta'] = dict(nl['meta'])
        nl_new['meta']['stage3_tail_polish'] = dict(
            kind='polish_tail_kl', teacher_cache=tc['eval_suite_sha256'],
            val_kl_before=val_before, val_kl_after=val_after,
            train_kl_before=tr_before, train_kl_after=tr_after,
            steps=args.steps, lr=args.lr, changed_fraction=float((g_new != g0_bf).float().mean().item()))
        p = ckpt / 'non_layer.safetensors'
        bak = ckpt / '.non_layer.safetensors.bak'
        if bak.exists(): bak.unlink()
        os.link(p, bak)
        tmp = ckpt / '.non_layer.safetensors.tmp'
        save_struct_safetensors(tmp, nl_new, metadata={'model_family': 'muse_glimmer_dense'})
        os.replace(tmp, p)
        # verify reload exact + tensor bytes unchanged + eval val gate from reloaded tensor
        nl2 = load_struct_safetensors(p)
        assert torch.equal(nl2['embed_tokens'].view(torch.uint8), nl['embed_tokens'].view(torch.uint8))
        assert torch.equal(nl2['final_norm'].view(torch.int16), g_new.cpu().view(torch.int16))
        val_reload, _ = eval_kl_list_chunks(Xpre, meta, nl2['final_norm'].to(dev, dtype=torch.bfloat16),
                                            Whead_bf, cfg, mm_list_va, 'val', args.chunk)
        if val_reload < val_before * (1.0 - 1e-6):
            saved = True; val_after = val_reload; bak.unlink(); nl = nl2
        else:
            os.replace(bak, p); accept = False; nl = load_struct_safetensors(p); val_after = val_before
        del nl_new, nl2
    rec = dict(kind='tail_polish150', tier=tier, method='polish_tail_kl',
               train_windows=4, val_windows=4, train_tokens=int(nt), val_tokens=int(nv),
               val_kl_before=float(val_before), val_kl_after=float(val_after),
               val_kl_reduction_pct=float(100.0 * (1.0 - val_after / max(val_before, 1e-30))),
               train_kl_before=float(tr_before), train_kl_after=float(tr_after),
               changed=bool(changed), accepted=bool(accept), saved=bool(saved),
               steps=args.steps, lr=args.lr, chunk=args.chunk,
               g_abs_delta_mean=float((g_new.cpu().float() - g0.cpu()).abs().mean().item()),
               g_changed_fraction=float((g_new.cpu() != g0_bf.cpu()).float().mean().item()),
               final_norm_bytes=13312,
               non_layer_sha256=_sha256_file(ckpt / 'non_layer.safetensors'),
               non_layer_file_bytes=int((ckpt / 'non_layer.safetensors').stat().st_size),
               hist=hist, wall_s=round(time.time() - t0, 1))
    C.append(out_jsonl, rec)
    print('[stage3_tail150] DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
