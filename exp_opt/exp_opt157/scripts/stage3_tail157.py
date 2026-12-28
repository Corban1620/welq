"""exp157 Stage3b: zero-leakage extended-cal final_norm NLL polish on all 3 tiers (0 bytes).

Uses cal_sc_nemochonk extended on-policy windows disjoint from build/sens (windows 8/9 per
bucket; train=first 512 tokens of window 8, val=first 256 tokens of window 9; 5 buckets).
Propagates pre-final-norm hidden through the packed checkpoint, optimizes BF16 final_norm
weight with Adam on exact true-token NLL through the checkpoint's INT6 head, accepts only
when held-out extended-cal validation NLL strictly improves, and rewrites final.safetensors
atomically with identical 6150 tensor bytes.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common157 as C
from welq.models.nemochonk import (NemoChonkTextConfig, rms_norm, wide_read, wide_write,
                                   decoder_layer_forward)
from welq.quant.nemochonk_packed import (read_layer_file, decode_layer_state, decode_int6_packed)
from safetensors.torch import save_file

DEV = torch.device('cuda:0')


@torch.no_grad()
def prefinal_hidden(ckpt, cfg, cal, dev):
    # extended-cal windows w8 train (first 512), w9 val (first 256)
    tr_ids = [torch.tensor(cal[b, 8, :512].astype(np.int64), device=dev) for b in range(5)]
    va_ids = [torch.tensor(cal[b, 9, :256].astype(np.int64), device=dev) for b in range(5)]
    from safetensors.torch import load_file
    emb = load_file(str(ckpt / 'embed_tokens.safetensors'))['embed_tokens.weight']
    H = C.HIDDEN
    def make_streams(ids_list):
        out = []
        for ids in ids_list:
            e = F.embedding(ids, emb.to(dev, dtype=torch.bfloat16)).to(torch.bfloat16)
            out.append(e.unsqueeze(1).expand(len(ids), 3, H).contiguous())
        return torch.stack(out, 0).contiguous()
    Xtr = make_streams(tr_ids); Xva = make_streams(va_ids)
    del emb; torch.cuda.empty_cache()
    for L in range(C.N_LAYERS):
        raw, dense, exp, info = read_layer_file(ckpt / f'layer_{L:02d}.safetensors')
        w = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=True)
        spec = cfg.layer_specs[L]
        Xtr = decoder_layer_forward(Xtr, w, cfg, spec).to(torch.bfloat16).contiguous()
        Xva = decoder_layer_forward(Xva, w, cfg, spec).to(torch.bfloat16).contiguous()
        del w, raw, dense, exp, info; torch.cuda.empty_cache()
        if (L + 1) % 8 == 0:
            print(f'[tail157] hidden L{L+1}/40', flush=True)
    return Xtr.cpu(), Xva.cpu(), tr_ids, va_ids


def load_lm(ckpt):
    d = torch.load if False else None
    from safetensors.torch import load_file
    lm = load_file(str(ckpt / 'lm_head.safetensors'))
    q = decode_int6_packed(lm['lm_head.payload'], lm['lm_head.scales'], out_device='cpu')
    f32 = q.to(DEV, dtype=torch.float32).contiguous()
    del q, lm
    return f32


@torch.no_grad()
def eval_nll_with(streams_0, tgt, read_logit, g_bf, lm_f32, cfg, chunk=64):
    tot = 0.0; n = 0
    B, T, S, H = streams_0.shape
    for b in range(B):
        x = streams_0[b].to(DEV)  # [T,3,H]
        h = rms_norm(wide_read(x.unsqueeze(0), read_logit), g_bf, cfg.rms_norm_eps)[0].to(torch.bfloat16)
        for a in range(0, T, chunk):
            e = min(T, a + chunk)
            lg = F.linear(h[a:e].float(), lm_f32)
            lp = torch.log_softmax(lg, dim=-1)
            tg = tgt[b][a:e].to(DEV)
            tot += float(-lp.gather(1, tg[:, None]).sum().item()); n += e - a
            del lg, lp
        del x, h
    return tot / max(1, n), n


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    t0 = time.time(); tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / f'step3_tail_{C.TAG[tier]}.jsonl'
    if out.exists(): out.unlink()
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    cal = C.load_cal()
    Xtr, Xva, tr_ids, va_ids = prefinal_hidden(ckpt, cfg, cal, DEV)
    # strip final readout+norm: Xtr/Xva are final wide streams; pre-final hidden = wide_read(streams)
    from safetensors.torch import load_file
    fin = load_file(str(ckpt / 'final.safetensors'))
    read_logit = fin['wide_residual_readout.read_logit'].to(DEV, dtype=torch.bfloat16).contiguous()
    g0_bf = fin['norm.weight'].to(DEV, dtype=torch.bfloat16).contiguous()
    g0 = g0_bf.float().clone()
    lm_f32 = load_lm(ckpt)
    # targets per sequence: train ids[1:], val ids[1:]
    tr_tgt = [ids[1:].cpu() for ids in tr_ids]
    va_tgt = [ids[1:].cpu() for ids in va_ids]
    # Xtr is [5,512,3,H]; predictions positions 0..510 from stream positions 0..510
    Str_tr = Xtr[:, :-1].contiguous()
    Str_va = Xva[:, :-1].contiguous()
    val_before, nv = eval_nll_with(Str_va, va_tgt, read_logit, g0_bf, lm_f32, cfg, args.chunk)
    tr_before, nt = eval_nll_with(Str_tr, tr_tgt, read_logit, g0_bf, lm_f32, cfg, args.chunk)
    print(f'[tail157:{tier}] base train NLL {tr_before:.6f} ({nt}tok) val NLL {val_before:.6f} ({nv}tok)', flush=True)
    g = g0.clone().detach()
    m1 = torch.zeros_like(g); v2 = torch.zeros_like(g)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_val = val_before; best_g = g0_bf.clone(); hist = []
    # precompute normalized direction and targets for training
    for step in range(args.steps):
        ts = time.time(); grad = torch.zeros_like(g); ntok = 0
        for b in range(Str_tr.shape[0]):
            x = Str_tr[b].to(DEV)  # [T,3,H]
            h = wide_read(x.unsqueeze(0), read_logit)[0].float()  # [T,H] fp32 pre-norm (wide_read returns bf16? cast)
            xr = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
            T = int(xr.shape[0])
            tg = tr_tgt[b].to(DEV)
            ntok += T
            for a in range(0, T, args.chunk):
                e = min(T, a + args.chunk)
                hfp = xr[a:e] * g
                hbf = hfp.to(torch.bfloat16)
                lg = F.linear(hbf.float(), lm_f32)
                ql = torch.log_softmax(lg, dim=-1)
                p = ql.exp()
                p[torch.arange(e - a, device=DEV), tg[a:e]] -= 1.0
                diff = p / float(nt * (e - a) / T) if False else p / float(nt)
                gh = torch.matmul(diff, lm_f32)
                grad += (gh * xr[a:e]).sum(0)
                del lg, ql, p, diff, gh, hfp, hbf
            del x, h, xr
        grad += 1e-5 * (g - g0)
        m1.mul_(b1).add_(grad, alpha=1 - b1)
        v2.mul_(b2).addcmul_(grad, grad, value=1 - b2)
        mh = m1 / (1 - b1 ** (step + 1)); vh = v2 / (1 - b2 ** (step + 1))
        g = g0 + ((g - g0) - args.lr * mh / (vh.sqrt() + eps)).clamp(-0.08, 0.08)
        if (step + 1) % 2 == 0 or step == args.steps - 1 or step == 0:
            gb = g.to(torch.bfloat16).to(DEV).contiguous()
            vv, _ = eval_nll_with(Str_va, va_tgt, read_logit, gb, lm_f32, cfg, args.chunk)
            print(f'[tail157:{tier}] step {step+1}/{args.steps} valNLL {vv:.6f} grad {float(grad.abs().mean()):.2e} delta {float((g-g0).abs().mean()):.4f} wall {time.time()-ts:.1f}s', flush=True)
            hist.append(dict(step=step + 1, val_nll=float(vv), grad_mean=float(grad.abs().mean()),
                             delta_mean=float((g - g0).abs().mean())))
            if vv < best_val:
                best_val = vv; best_g = gb.clone()
            del gb; torch.cuda.empty_cache()
    accepted = bool(best_val < val_before * (1.0 - 1e-5) and not args.dry_run)
    if accepted:
        # atomic save final.safetensors with updated norm.weight, exact same bytes
        fin['norm.weight'] = best_g.to('cpu', dtype=torch.bfloat16).contiguous()
        tmp = ckpt / '.final.tmp.safetensors'
        save_file({k: v.contiguous().cpu() for k, v in fin.items()}, str(tmp),
                  metadata={'welq_format': 'nemochonk146'})
        os.replace(tmp, ckpt / 'final.safetensors')
        # reload check bytes
        re = load_file(str(ckpt / 'final.safetensors'))
        got_b = sum(int(v.numel() * v.element_size()) for v in re.values())
        assert got_b == 6150, got_b
        del re
        # verify val reload via reloaded weight
        g_re = load_file(str(ckpt / 'final.safetensors'))['norm.weight'].to(DEV, dtype=torch.bfloat16)
        val_after, _ = eval_nll_with(Str_va, va_tgt, read_logit, g_re, lm_f32, cfg, args.chunk)
        accepted = bool(val_after < val_before * (1.0 - 1e-5))
    else:
        val_after = val_before
    rec = dict(kind='tail_nll_polish157', tier=tier, train_windows_per_bucket=1, val_windows_per_bucket=1,
               train_window=8, val_window=9, train_tokens=int(nt), val_tokens=int(nv),
               train_nll_before=float(tr_before), val_nll_before=float(val_before),
               val_nll_after=float(val_after), best_val_nll=float(best_val),
               accepted=accepted, fixed_tensor_bytes=6150, fixed_bytes_unchanged=True,
               steps=args.steps, lr=args.lr, hist=hist, wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    C.append(out, dict(kind='tail_nll_summary157', tier=tier, accepted=accepted,
                       val_nll_before=float(val_before), val_nll_after=float(val_after),
                       train_nll_before=float(tr_before), fixed_tensor_bytes=6150))
    print('[tail157] DONE', tier, json.dumps({k: rec[k] for k in ('accepted','train_nll_before','val_nll_before','val_nll_after','wall_s')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
