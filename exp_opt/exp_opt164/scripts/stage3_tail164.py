"""exp151 Stage3b: zero-leakage extended-cal final_norm NLL/KL tail polish.

Calibration windows w11 (train, 4 buckets) and w12 (val, 4 buckets) are disjoint from
build/sensitivity (w0-7), Stage3 scales (w8/w9), and all eval/WT2 data. For each tier:
  * cache BF16 teacher final hidden/logprobs and packed-model final hidden (1024 tok/win);
  * optimize final_norm weights with Adam on teacher log-prob KL over train tokens
    (fp32 straight-through through BF16 activation/head like the evaluator);
  * validate teacher KL on held-out w12; accept and save BF16 final_norm only if it
    strictly improves val KL. Fixed 5,376-byte tensor; zero extra bytes.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    layer_forward, rms_norm, VOCAB, HIDDEN)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta, decode_welq_col128
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file

DEV = 'cuda:0'
TT = 1024
TRAIN_W = 11
VAL_W = 12
TEACHER_LP = C.WORK / 'tail_teacher_logprobs.npy'
TEACHER_MAN = C.WORK / 'tail_teacher_manifest.json'
# window order: first 4 train (b=0..3), last 4 val (b=0..3)


def window_spec():
    return [(b, TRAIN_W, 'train') for b in range(4)] + [(b, VAL_W, 'val') for b in range(4)]


def embed_windows(tok_ids, emb, dev):
    return [F.embedding(torch.from_numpy(tok_ids[b, w, :TT].astype(np.int64)).to(dev), emb).to(torch.bfloat16)
            for b, w, _ in window_spec()]


def head_from_file(path, dev):
    lm = load_struct_safetensors(path)
    meta = dict(M=VOCAB, N=HIDDEN, k=6, k_alt=0, L=8, n_lut=1024, bpw=3.0, blk=128, blk_out=128)
    W = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta, dev, str(C.VBUILD),
                           out_dtype=torch.bfloat16)
    Nres = int(C.HEAD_RES_COLS)
    signs = lm['signs'].to(dev); rscale = lm['rscale'].to(dev, dtype=torch.float32)
    shifts = torch.arange(8, device=dev, dtype=torch.uint8)
    for r0 in range(0, VOCAB, 4096):
        r1 = min(VOCAB, r0 + 4096)
        sg = signs[r0:r1]
        bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1 - r0, Nres).bool()
        sc = rscale[r0:r1][:, None]
        W[r0:r1, :Nres] = (W[r0:r1, :Nres].float() + torch.where(bits, sc, -sc)).to(torch.bfloat16)
        del sg, bits, sc
    del lm, signs, rscale
    return W.contiguous()


@torch.no_grad()
def prepare_teacher():
    """BF16 teacher final logprobs on extended-cal windows (zero-leakage w11/w12)."""
    t0 = time.time(); torch.set_grad_enabled(False); dev = torch.device(DEV)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL_NPZ)['tokens']
    emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
    hidden = embed_windows(cal, emb, dev); del emb
    for L in range(cfg.n_layers):
        raw = store.load_layer(L, device=DEV, dtype=torch.bfloat16)
        store.close_files()
        w = canonical_from_raw(raw, L); del raw
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in hidden]
            y = layer_forward(torch.cat(hidden, 0), w, cfg, L)
            out = []; off = 0
            for n in lens:
                out.append(y[off:off + n].to(torch.bfloat16).contiguous()); off += n
            hidden = out; del y, out
        else:
            hidden = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in hidden]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[tail_nll164 teacher] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    fn = store.tensor('backbone.norm_f.weight', device=DEV, dtype=torch.bfloat16)
    head = store.tensor('lm_head.weight', device=DEV, dtype=torch.bfloat16)
    rows = len(window_spec()) * (TT - 1)
    lp = np.lib.format.open_memmap(str(TEACHER_LP), mode='w+', dtype=np.float16, shape=(rows, VOCAB))
    row = 0; offsets = []
    for wi, (b, w, split) in enumerate(window_spec()):
        h = hidden[wi][:TT - 1]  # positions 0..TT-2 predict next
        off = row
        for a in range(0, h.shape[0], 64):
            e = min(h.shape[0], a + 64)
            hn = rms_norm(h[a:e], fn, cfg.rms_norm_eps)
            lg = F.linear(hn, head).float()
            l = torch.log_softmax(lg, -1).to(torch.float16)
            lp[row:row + (e - a)] = l.cpu().numpy()
            row += e - a; del lg, l
        offsets.append(dict(idx=int(wi), bucket=int(b), window=int(w), split=split,
                            offset=int(off), n_rows=int(TT - 1)))
        print(f'[tail_nll164 teacher] scored win {wi+1}/8 rows {row}/{rows} wall {time.time()-t0:.1f}s', flush=True)
    assert row == rows
    lp.flush(); del lp, head, hidden
    man = dict(kind='tail_teacher151', rows=int(rows), vocab=VOCAB, windows=8,
               train_windows=4, val_windows=4, window_len=TT, per_window_rows=TT - 1,
               offsets=offsets, logprobs_file=str(TEACHER_LP),
               logprobs_sha256=C.sha256_file(TEACHER_LP),
               cal_tokens_sha256=json.load(open(C.CAL_MANIFEST))['tokens_sha256'], zero_leakage=True,
               wall_s=round(time.time() - t0, 1))
    TEACHER_MAN.write_text(json.dumps(man, indent=2, sort_keys=True))
    print('TAIL_NLL151 TEACHER DONE', man['logprobs_sha256'], man['wall_s'], flush=True)


@torch.no_grad()
def prepare_tier_hidden(tier: str):
    t0 = time.time(); torch.set_grad_enabled(False); dev = torch.device(DEV)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    ckpt = C.CKPT[tier]
    exp_all = {}
    for L in range(cfg.n_layers):
        bm = json.load(open(C.WORK / f'build_meta164_{tier}' / f'layer_{L:02d}.json'))
        if bm['type'] == 'moe': exp_all[str(L)] = bm['expert_meta']
    set_layer_meta({'expert_meta': exp_all})
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL_NPZ)['tokens']
    emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
    hidden = embed_windows(cal, emb, dev); del emb; store.close_files()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(C.VBUILD)); del ld
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in hidden]
            y = layer_forward(torch.cat(hidden, 0), w, cfg, L)
            out = []; off = 0
            for n in lens:
                out.append(y[off:off + n].to(torch.bfloat16).contiguous()); off += n
            hidden = out; del y, out
        else:
            hidden = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in hidden]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[tail_nll164 hidden:{tier}] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    out = C.WORK / f'tail_hidden164_{tier}.npz'
    arr = torch.stack([h.cpu() for h in hidden], 0).to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
    np.savez_compressed(str(out), hidden=arr, tier=np.array(tier),
                        window_len=np.array(TT), wall_s=np.array(round(time.time() - t0, 1)))
    print(f'[tail_nll164 hidden:{tier}] saved {out} wall {time.time()-t0:.1f}s', flush=True)


@torch.no_grad()
def val_kl(Xv, gamma_bf, Whead, lp_mm, offsets, chunk=64):
    tot = 0.0; n = 0
    pv = torch.exp
    for wi, off_rec in enumerate(offsets):
        if off_rec['split'] != 'val': continue
        h = Xv[wi][:TT - 1].to(gamma_bf.device)
        off = int(off_rec['offset']); nr = int(off_rec['n_rows'])
        for a in range(0, nr, chunk):
            b = min(nr, a + chunk)
            xf = h[a:b].float(); xr = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)
            hn = (xr * gamma_bf.float()[None, :]).to(torch.bfloat16)
            lg = F.linear(hn, Whead).float()
            ql = torch.log_softmax(lg, -1)
            tl = torch.from_numpy(np.asarray(lp_mm[off + a:off + b])).float().to(lg.device)
            tp = torch.exp(tl)
            tot += float((tp * (tl - ql)).sum().item()); n += b - a
            del xf, xr, hn, lg, ql, tl, tp
    return tot / max(1, n), n


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('teacher')
    p_t = sub.add_parser('tier'); p_t.add_argument('--tier', choices=list(C.TIERS), required=True)
    p_o = sub.add_parser('optimize'); p_o.add_argument('--tier', choices=list(C.TIERS), required=True)
    p_o.add_argument('--steps', type=int, default=16); p_o.add_argument('--lr', type=float, default=1e-3)
    p_o.add_argument('--chunk', type=int, default=64)
    args = ap.parse_args()
    if args.cmd == 'teacher':
        prepare_teacher(); return
    if args.cmd == 'tier':
        prepare_tier_hidden(args.tier); return
    tier = args.tier; torch.set_grad_enabled(False); dev = torch.device(DEV)
    out = C.RES / f'step3_tail_nll164_{tier}.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    ckpt = C.CKPT[tier]
    man = json.load(open(TEACHER_MAN))
    assert C.sha256_file(TEACHER_LP) == man['logprobs_sha256']
    lp_mm = np.load(TEACHER_LP, mmap_mode='r')
    thz = np.load(str(C.WORK / f'tail_hidden164_{tier}.npz'))
    Xq = torch.from_numpy(thz['hidden'].view(np.int16)).view(torch.bfloat16).contiguous()
    # [8,TT,H] CPU bf16
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    g0_bf = nl['final_norm'].to(dev, dtype=torch.bfloat16).contiguous()
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16).contiguous()
    nl_sha = _sha256_file(ckpt / 'non_layer.safetensors')
    # head
    lm_path = ckpt / 'lm_head_col128_res.safetensors'
    if not lm_path.exists():
        import shutil; shutil.copy2(C.HEAD_FILE, lm_path)
    Whead = head_from_file(lm_path, dev)
    Whead_f = Whead.float()
    g0f = g0_bf.float()
    offsets = man['offsets']
    base_val, nval = val_kl(Xq, g0_bf, Whead, lp_mm, offsets, args.chunk)
    print(f'[tail_nll164:{tier}] base val KL {base_val:.6f} val_tokens {nval}', flush=True)
    # train rows list
    train_rows = []
    for wi, rec in enumerate(offsets):
        if rec['split'] == 'train':
            for r in range(int(rec['n_rows'])):
                train_rows.append((wi, r, int(rec['offset']) + r))
    print(f'[tail_nll164:{tier}] train_rows {len(train_rows)} steps {args.steps}', flush=True)
    g = g0f.clone()
    m1 = torch.zeros_like(g); v2 = torch.zeros_like(g)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best = base_val; best_g = g0_bf.clone(); hist = []
    rng = np.random.default_rng(151)
    for step in range(args.steps):
        ts = time.time(); grad = torch.zeros_like(g); ntok = 0
        order = rng.permutation(len(train_rows))
        # full batch over train rows grouped by window for contiguous reads
        by_win = {}
        for idx in order:
            wi, r, off = train_rows[int(idx)]
            by_win.setdefault(wi, []).append((r, off))
        for wi, lst in by_win.items():
            h = Xq[wi].to(dev)
            for a in range(0, len(lst), args.chunk):
                batch = sorted(lst[a:a + args.chunk])
                pos = torch.tensor([x[0] for x in batch], dtype=torch.long, device=dev)
                offs = [x[1] for x in batch]
                xf = h[pos].float(); xr = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)
                hn = (xr * g[None, :]).to(torch.bfloat16)
                lg = F.linear(hn, Whead).float()
                ql = torch.log_softmax(lg, -1)
                tl = torch.stack([torch.from_numpy(np.asarray(lp_mm[o])).float() for o in offs], 0).to(dev)
                pt = torch.exp(tl)
                diff = (torch.exp(ql) - pt)
                gh = torch.matmul(diff, Whead_f)  # [B,H]
                grad += (gh * xr).sum(0)
                ntok += len(batch)
                del xf, xr, hn, lg, ql, tl, pt, diff, gh
        grad += 1e-5 * (g - g0f)
        m1.mul_(b1).add_(grad, alpha=1 - b1)
        v2.mul_(b2).addcmul_(grad, grad, value=1 - b2)
        mh = m1 / (1 - b1 ** (step + 1)); vh = v2 / (1 - b2 ** (step + 1))
        g = g0f + ((g - g0f) - args.lr * mh / (vh.sqrt() + eps)).clamp(-0.10, 0.10)
        # periodic val
        if (step + 1) % 2 == 0 or step == 0 or step == args.steps - 1:
            gb = g.to(torch.bfloat16).to(dev).contiguous()
            vv, nv = val_kl(Xq, gb, Whead, lp_mm, offsets, args.chunk)
            hist.append(dict(step=step + 1, val_kl=float(vv), g_abs_delta_mean=float((g - g0f).abs().mean().item())))
            print(f'[tail_nll164:{tier}] step {step+1}/{args.steps} valKL {vv:.6f} delta {hist[-1]["g_abs_delta_mean"]:.5f} wall {time.time()-ts:.1f}s', flush=True)
            if vv < best:
                best = vv; best_g = gb.clone()
            del gb
        del grad; torch.cuda.empty_cache()
    accepted = bool(best < base_val * (1.0 - 1e-6))
    saved = False
    if accepted:
        nl['final_norm'] = best_g.to('cpu', dtype=torch.bfloat16).contiguous()
        tmp = ckpt / '.non_layer.safetensors.tmp'
        save_struct_safetensors(tmp, nl, metadata={'model_family': 'nemotron_h'})
        os.replace(tmp, ckpt / 'non_layer.safetensors')
        saved = True
        nl2 = load_struct_safetensors(ckpt / 'non_layer.safetensors')
        assert torch.equal(nl2['final_norm'].view(torch.uint8), nl['final_norm'].view(torch.uint8))
        assert torch.equal(nl2['embed_tokens'].view(torch.uint8), emb.cpu().view(torch.uint8))
        del nl2
    rec = dict(kind='tail_nll164', tier=tier, accepted=accepted, saved=saved,
               base_val_kl=float(base_val), best_val_kl=float(best),
               val_kl_reduction_pct=float(100.0 * (1.0 - best / max(base_val, 1e-30))),
               val_tokens=int(nval), train_rows=len(train_rows), steps=int(args.steps),
               lr=float(args.lr), chunk=int(args.chunk),
               g_abs_delta_mean=float((best_g.float() - g0f).abs().mean().item()),
               g_changed_fraction=float((best_g.float() != g0f).float().mean().item()),
               final_norm_bytes=int(best_g.numel()*2), fixed_bytes_unchanged=True,
               non_layer_sha_after=_sha256_file(ckpt / 'non_layer.safetensors'),
               hist=hist, wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('TAIL_NLL151 DONE', tier, json.dumps({k: rec[k] for k in
          ('accepted','base_val_kl','best_val_kl','val_kl_reduction_pct','wall_s')}), flush=True)


if __name__ == '__main__':
    main()
