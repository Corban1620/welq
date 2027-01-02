"""exp168 Step 2: EXL3-4.0bpw competitor scorer against the frozen Sage BF16 teacher cache.
Run with q4_35b tabby-venv (python 3.12, exllamav3 qwen3_5 + CPU MoE offload support).

Supports item-level part files (--parts-dir) so each evaluation batch can be isolated in a
short-lived process (avoids the q4_35b experimental offload runtime's long-run deadlock/NaN
issues) and a pure-CPU --combine pass that writes the exact aggregate record."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt168'
WORK = EXP / 'work'; RES = EXP / 'results'
EVAL = WORK / 'eval_suite'; WT2 = WORK / 'wt2'; TEACHER = WORK / 'teacher_hidden'
VOCAB = 248320
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:False')
import numpy as np
import torch


def _save_part(parts: Path, name: str, kl, top1, nll_t, nll_q, pos, wall, peak):
    parts.mkdir(parents=True, exist_ok=True)
    p = parts / name
    tmp = parts / (name + '.tmp.npz')
    np.savez(tmp, kl=np.asarray(kl, dtype=np.float32),
             top1=np.asarray(top1, dtype=np.uint8),
             nll_t=np.asarray(nll_t, dtype=np.float32),
             nll_q=np.asarray(nll_q, dtype=np.float32),
             pos=np.asarray(pos, dtype=np.int32),
             wall=np.float32(wall), peak=np.float32(peak))
    os.replace(tmp, p)


def _valid_metrics(kl, nll_t, nll_q):
    return bool(np.isfinite(kl).all() and np.isfinite(nll_t).all() and np.isfinite(nll_q).all())


def _load_all_recs():
    return [json.loads(l) for l in open(EVAL / 'eval_sage_a15_11domain.jsonl') if l.strip()]


def combine_parts(args):
    parts = Path(args.parts_dir)
    recs = _load_all_recs()
    missing = [r['id'] for r in recs if not (parts / f'eval_{r["id"]}.npz').exists()]
    if missing:
        raise RuntimeError(f'missing eval parts: {missing[:8]} ({len(missing)} total)')
    domains = sorted({r['domain'] for r in recs})
    dom = {d: dict(tokens=0, kl=[], top1=0, nll_t=0.0, nll_q=0.0, worst=[]) for d in domains}
    max_peak = 0.0; total_wall = 0.0
    all_kl_arrays = []
    for rec in recs:
        z = np.load(parts / f'eval_{rec["id"]}.npz')
        kl = z['kl'].astype(np.float32); top1 = z['top1'].astype(bool)
        nt = len(rec['tpos'])
        if not (len(kl) == nt and len(top1) == nt and len(z['nll_t']) == nt and len(z['nll_q']) == nt):
            raise RuntimeError(f'shape mismatch in eval_{rec["id"]}')
        pos = z['pos'].astype(np.int32)
        d = dom[rec['domain']]
        d['tokens'] += nt; d['kl'].append(kl); d['top1'] += int(top1.sum())
        d['nll_t'] += float(z['nll_t'].astype(np.float64).sum())
        d['nll_q'] += float(z['nll_q'].astype(np.float64).sum())
        if nt:
            k = min(20, nt)
            idx = np.argpartition(-kl, k - 1)[:k]
            for i in idx:
                d['worst'].append((float(kl[i]), rec['id'], int(pos[i])))
        max_peak = max(max_peak, float(z['peak'])); total_wall += float(z['wall'])
        all_kl_arrays.append(kl)
    per_domain = []
    ttok = 0; ttop = 0; tnt = 0.0; tnq = 0.0
    for dname in domains:
        d = dom[dname]
        if d['tokens'] == 0:
            continue
        kls = np.concatenate(d['kl']) if d['kl'] else np.zeros(0, np.float32)
        per_domain.append(dict(domain=dname, tokens=int(d['tokens']),
                               mean_kl=float(kls.astype(np.float64).mean()),
                               median_kl=float(np.median(kls)),
                               p90_kl=float(np.percentile(kls, 90)),
                               top1_pct=100.0 * d['top1'] / d['tokens'],
                               bf16_ppl=math.exp(d['nll_t'] / d['tokens']),
                               quant_ppl=math.exp(d['nll_q'] / d['tokens']),
                               top20_worst=[dict(conv=x[1], pos=x[2], kl=x[0])
                                            for x in sorted(d['worst'], reverse=True)[:20]]))
        ttok += d['tokens']; ttop += d['top1']
        tnt += d['nll_t']; tnq += d['nll_q']
    all_kl = np.concatenate(all_kl_arrays) if all_kl_arrays else np.zeros(0, np.float32)
    overall = dict(tokens=int(ttok), mean_kl=float(all_kl.astype(np.float64).mean()),
                   median_kl=float(np.median(all_kl)),
                   p90_kl=float(np.percentile(all_kl, 90)),
                   top1_pct=100.0 * ttop / max(ttok, 1),
                   bf16_ppl=math.exp(tnt / max(ttok, 1)),
                   quant_ppl=math.exp(tnq / max(ttok, 1)),
                   delta_ppl_pct=100.0 * (math.exp(tnq / max(ttok, 1)) /
                                          math.exp(tnt / max(ttok, 1)) - 1.0))
    wt_missing = [w for w in range(32) if not (parts / f'wt2_{w:02d}.npz').exists()]
    if wt_missing:
        raise RuntimeError(f'missing wt2 parts: {wt_missing}')
    wt_kls = []; wt_top = 0; wt_n = 0; wt_nt = 0.0; wt_nq = 0.0; wt_worst = []
    for w in range(32):
        z = np.load(parts / f'wt2_{w:02d}.npz')
        kl = z['kl'].astype(np.float32); top1 = z['top1'].astype(bool)
        if len(kl) != 2047 or len(top1) != 2047:
            raise RuntimeError(f'shape mismatch wt2_{w:02d}')
        wt_kls.append(kl); wt_top += int(top1.sum())
        wt_n += len(kl); wt_nt += float(z['nll_t'].astype(np.float64).sum())
        wt_nq += float(z['nll_q'].astype(np.float64).sum())
        k = min(20, len(kl))
        for i in np.argpartition(-kl, k - 1)[:k]:
            wt_worst.append((float(kl[i]), w, int(i)))
        max_peak = max(max_peak, float(z['peak'])); total_wall += float(z['wall'])
    wt_kl = np.concatenate(wt_kls)
    wt2 = dict(windows=32, scored_tokens=int(wt_n), mean_kl=float(wt_kl.astype(np.float64).mean()),
               median_kl=float(np.median(wt_kl)), p90_kl=float(np.percentile(wt_kl, 90)),
               top1_pct=100.0 * wt_top / wt_n,
               bf16_ppl=math.exp(wt_nt / wt_n), quant_ppl=math.exp(wt_nq / wt_n),
               delta_ppl_pct=100.0 * (math.exp(wt_nq / wt_n) / math.exp(wt_nt / wt_n) - 1.0),
               top20_worst=[dict(win=x[1], pos=x[2], kl=x[0])
                            for x in sorted(wt_worst, reverse=True)[:20]])
    rec_out = dict(kind='eval168_comp', label=args.label, model=args.model,
                   backend='exllamav3-q4_35b', eval_overall=overall, per_domain=per_domain,
                   wt2=wt2, wall_s=round(total_wall, 1),
                   offload_split=args.offload_split, offload_layers=args.offload_layers,
                   offload_dynamic=(os.environ.get('EXL3_MOE_CPU_SWAP', '1') != '0'),
                   peak_vram_gib=round(max_peak, 3))
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec_out, sort_keys=True) + '\n')
    print('[comp score]', args.label,
          json.dumps(dict(overall={k: (round(v, 6) if isinstance(v, float) else v)
                                   for k, v in overall.items()},
                          wt2={k: (round(v, 6) if isinstance(v, float) else v)
                               for k, v in wt2.items() if k != 'top20_worst'}),
                     sort_keys=True), flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(WORK / 'comp/EXL3_40'))
    ap.add_argument('--split', choices=['eval', 'wt2', 'both'], default='both')
    ap.add_argument('--offload-split', type=int, default=0)
    ap.add_argument('--offload-layers', type=int, default=0)
    ap.add_argument('--cache-size', type=int, default=8192)
    ap.add_argument('--max-eval', type=int, default=0)
    ap.add_argument('--max-wt2', type=int, default=0)
    ap.add_argument('--wt2-start', type=int, default=0)
    ap.add_argument('--wt2-end', type=int, default=0)
    ap.add_argument('--out', default=str(RES / 'step2_eval168.jsonl'))
    ap.add_argument('--label', default='exl3_4.0')
    ap.add_argument('--load-only', action='store_true')
    ap.add_argument('--only-id', default=None)
    ap.add_argument('--diag', action='store_true')
    ap.add_argument('--layer-diag', action='store_true')
    ap.add_argument('--parts-dir', default=None)
    ap.add_argument('--combine', action='store_true')
    args = ap.parse_args()
    if args.combine:
        combine_parts(args)
        return
    t0 = time.time()
    import argparse as _argparse
    # tabby-venv's exllamav3 is the q4_35b fork with moe_cpu offload support
    try:
        import exllamav3  # noqa: F401
    except Exception:
        sys.path.insert(0, '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
        import exllamav3  # noqa: F401
    from exllamav3 import model_init
    parser = _argparse.ArgumentParser()
    model_init.add_args(parser, cache=True)
    argv = ['-m', args.model, '-cs', str(args.cache_size), '-nw']
    if args.offload_layers:
        argv += ['-mcl', str(args.offload_layers)]
    elif args.offload_split:
        argv += ['-mcs', str(args.offload_split)]
    a = parser.parse_args(argv)
    tload = time.time()
    res = model_init.init(a, quiet=False, progress=False, device=torch.device('cuda:0'))
    model, config, cache, ex_tok = res[:4]
    print(f'[exl3] loaded in {time.time()-tload:.1f}s peak_alloc={torch.cuda.max_memory_allocated()/2**30:.3f} GiB '
          f'reserved={torch.cuda.memory_reserved()/2**30:.3f} GiB modules={len(model.modules)} logit_layer={model.logit_layer_idx}',
          flush=True)
    if args.layer_diag:
        from exllamav3.modules.transformer import TransformerBlock
        from exllamav3.modules.gated_delta_net import GatedDeltaNet
        from exllamav3.modules.attn import Attention
        from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
        def _nz(t):
            if t is None or not torch.is_tensor(t): return 'none'
            a = t.detach().float()
            n = int(torch.isnan(a).any(dim=-1).sum()) if a.dim() >= 2 else int(torch.isnan(a).sum())
            i = int(torch.isinf(a).any(dim=-1).sum()) if a.dim() >= 2 else int(torch.isinf(a).sum())
            return f'nan={n} inf={i} max={float(a[~torch.isnan(a)].abs().max()) if (~torch.isnan(a)).any() else float("nan"):.3g}'
        _state = {'layer': -1}
        _ob = TransformerBlock.forward
        def _wb(self, x, params, out_dtype=None):
            prev = _state['layer']; _state['layer'] = self.layer_idx
            try:
                r = _ob(self, x, params, out_dtype=out_dtype)
                pend = params.get('resid_pending')
                print(f'[L{self.layer_idx}] blk in({_nz(x)}) out({_nz(r)}) pend({_nz(pend)})', flush=True)
                return r
            finally:
                _state['layer'] = prev
        TransformerBlock.forward = _wb
        for cls, tag in ((GatedDeltaNet, 'GDN'), (Attention, 'ATTN'), (BlockSparseMLP, 'MLP')):
            _of = cls.forward
            def _mk(_of=_of, tag=tag):
                def _wf(self, x, *a, **kw):
                    r = _of(self, x, *a, **kw)
                    if _state['layer'] >= 0 and (torch.isnan(x.float()).any() or torch.isnan(r.float()).any() or _state['layer'] in (0, 3, 4, 7, 8, 11, 12)):
                        print(f'[L{_state["layer"]}] {tag} in({_nz(x)}) out({_nz(r)})', flush=True)
                    return r
                return _wf
            cls.forward = _mk()
    if args.load_only:
        ids = [1, 2, 3, 4, 5, 6, 7, 8]
        inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        out = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
        print('[exl3] smoke out', type(out), getattr(out, 'shape', None), flush=True)
        return
    lm = model.modules[model.logit_layer_idx]
    orig_lm_forward = lm.forward
    recs = _load_all_recs()
    if args.only_id:
        ids_w = set(args.only_id.split(','))
        recs = [r for r in recs if r['id'] in ids_w]
    if args.max_eval:
        recs = recs[:args.max_eval]
    wzt = np.load(WT2 / 'wt2_slice.npz')['tokens']

    def forward_hidden(ids, capture_chunks=None):
        inp = torch.tensor([list(map(int, ids))], dtype=torch.long, device='cuda:0')
        captured = {}
        def capture_lm(x, params, out_dtype=None):
            captured['x'] = x.detach()
            return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)
        lm.forward = capture_lm
        try:
            with torch.inference_mode():
                dummy = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
        finally:
            lm.forward = orig_lm_forward
        del dummy
        return captured['x']

    def logprobs_for(hidden, positions, chunk=128):
        n = len(positions)
        if n == 0:
            return np.zeros((0, VOCAB), dtype=np.float16)
        idx_t = torch.tensor([int(p) for p in positions], dtype=torch.long, device=hidden.device)
        out = []
        for a in range(0, n, chunk):
            ic = idx_t[a:a + chunk]
            if hidden.dim() == 3:
                h_sel = hidden[:, ic, :].contiguous()
            else:
                h_sel = hidden[ic, :].contiguous()
            with torch.inference_mode():
                lg = orig_lm_forward(h_sel, {})
            if lg.dim() == 3:
                lg = lg[0]
            lp = torch.log_softmax(lg.float(), dim=-1).to(torch.float16).cpu().numpy()
            out.append(lp)
            del ic, h_sel, lg, lp
        return np.concatenate(out, axis=0) if out else np.zeros((0, VOCAB), dtype=np.float16)

    parts = Path(args.parts_dir) if args.parts_dir else None
    bad = []
    if args.split in ('eval', 'both'):
        for ri, rec in enumerate(recs):
            t1 = time.time()
            ids = rec['ids']; tpos = [int(p) for p in rec['tpos']]
            pred_pos = [p - 1 for p in tpos]
            hidden = forward_hidden(ids)
            if args.diag:
                hh = hidden[0] if hidden.dim() == 3 else hidden
                hnn = torch.isnan(hh).any(dim=-1).nonzero().flatten().tolist()
                hinf = torch.isinf(hh).any(dim=-1).nonzero().flatten().tolist()
                amax = float(hh.float().abs().max())
                print(f'[diag] {rec["id"]} hidden normshape={tuple(hh.shape)} nan_rows={hnn[:40]} (n={len(hnn)}) inf_rows={hinf[:20]} absmax={amax}', flush=True)
            qlp = logprobs_for(hidden, pred_pos)
            del hidden
            tlp = np.load(str(TEACHER / 'eval' / f"{rec['id']}.npy"), mmap_mode='r')
            assert tlp.shape == qlp.shape, (rec['id'], tlp.shape, qlp.shape)
            n = len(tpos)
            tgt_all = np.asarray([ids[p] for p in tpos], dtype=np.int64)
            kl_arr = np.empty(n, dtype=np.float32); top1_arr = np.empty(n, dtype=np.uint8)
            nt_arr = np.empty(n, dtype=np.float32); nq_arr = np.empty(n, dtype=np.float32)
            pos_arr = np.asarray(tpos, dtype=np.int32)
            CH = 256
            for a in range(0, n, CH):
                b = min(n, a + CH)
                t = np.asarray(tlp[a:b], dtype=np.float32)
                q = qlp[a:b].astype(np.float32)
                per_kl = (np.exp(t) * (t - q)).sum(-1)
                tgt = tgt_all[a:b]
                ar = np.arange(b - a)
                nll_t = -t[ar, tgt]; nll_q = -q[ar, tgt]
                top1 = (q.argmax(1) == t.argmax(1))
                kl_arr[a:b] = per_kl; top1_arr[a:b] = top1.astype(np.uint8)
                nt_arr[a:b] = nll_t; nq_arr[a:b] = nll_q
                del t, q, per_kl, nll_t, nll_q, top1
            wall = time.time() - t1
            peak = torch.cuda.max_memory_allocated() / 2**30
            ok = _valid_metrics(kl_arr, nt_arr, nq_arr)
            if args.diag and not ok:
                print(f'[diag] {rec["id"]} qlp nan_rows={np.where(np.isnan(qlp).any(axis=1))[0].tolist()}', flush=True)
            if not ok:
                bad.append(('eval', rec['id']))
                print(f'[part-bad] eval {rec["id"]} non-finite metrics', flush=True)
            elif parts is not None:
                _save_part(parts, f'eval_{rec["id"]}.npz', kl_arr, top1_arr, nt_arr, nq_arr,
                           pos_arr, wall, peak)
            if (ri + 1) % 5 == 0 or ri == len(recs) - 1:
                print(f'[exl3 {args.label}] eval {ri+1}/{len(recs)} {rec["id"]} nt={len(tpos)} wall={wall:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
            del qlp, tlp, kl_arr, top1_arr, nt_arr, nq_arr, tgt_all
            gc.collect(); torch.cuda.empty_cache()
    if args.split in ('wt2', 'both'):
        wstart = args.wt2_start
        wend = args.wt2_end or (args.max_wt2 if args.max_wt2 else 32)
        if args.max_wt2 and not args.wt2_end:
            wstart = 0; wend = args.max_wt2
        tmm = np.load(str(TEACHER / 'wt2_logprobs.f16.npy'), mmap_mode='r')
        for w in range(wstart, wend):
            t1 = time.time()
            ids = [int(x) for x in wzt[w].tolist()]
            hidden = forward_hidden(ids)
            qlp = logprobs_for(hidden, list(range(0, 2047)))
            del hidden
            n = 2047
            kl_arr = np.empty(n, dtype=np.float32); top1_arr = np.empty(n, dtype=np.uint8)
            nt_arr = np.empty(n, dtype=np.float32); nq_arr = np.empty(n, dtype=np.float32)
            pos_arr = np.arange(n, dtype=np.int32)
            CH = 256
            for a in range(0, n, CH):
                b = min(n, a + CH)
                t = np.asarray(tmm[w, a:b], dtype=np.float32)
                q = qlp[a:b].astype(np.float32)
                per_kl = (np.exp(t) * (t - q)).sum(-1)
                tgt = wzt[w, a + 1:b + 1].astype(np.int64)
                ar = np.arange(b - a)
                nll_t = -t[ar, tgt]; nll_q = -q[ar, tgt]
                top1 = (q.argmax(1) == t.argmax(1))
                kl_arr[a:b] = per_kl; top1_arr[a:b] = top1.astype(np.uint8)
                nt_arr[a:b] = nll_t; nq_arr[a:b] = nll_q
                del t, q, per_kl, nll_t, nll_q, top1
            wall = time.time() - t1
            peak = torch.cuda.max_memory_allocated() / 2**30
            ok = _valid_metrics(kl_arr, nt_arr, nq_arr)
            if not ok:
                bad.append(('wt2', w))
                print(f'[part-bad] wt2 {w} non-finite metrics', flush=True)
            elif parts is not None:
                _save_part(parts, f'wt2_{w:02d}.npz', kl_arr, top1_arr, nt_arr, nq_arr,
                           pos_arr, wall, peak)
            print(f'[exl3 {args.label}] wt2 win {w+1}/32 wall={wall:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
            del qlp, kl_arr, top1_arr, nt_arr, nq_arr
            gc.collect(); torch.cuda.empty_cache()
    if bad:
        try:
            model.unload()
        except Exception:
            pass
        print(f'[exl3] BAD items: {bad}', flush=True)
        raise SystemExit(2)
    if parts is not None:
        try:
            model.unload()
        except Exception:
            pass
        print('[exl3] parts-only run complete', flush=True)
        return
    # ---------- non-parts full-run fallback (same schema/combine logic) ----------
    # Not used for the final reported EXL3 numbers (use --parts-dir batches + --combine),
    # retained for small smoke runs / diagnostics.
    print('[exl3] non-parts mode: compute metrics in aggregate')
    if args.split in ('eval', 'both'):
        domains = sorted({r['domain'] for r in recs})
        dom = {d: dict(tokens=0, kl=[], top1=0, nll_t=0.0, nll_q=0.0, worst=[]) for d in domains}
        for rec in recs:
            ids = rec['ids']; tpos = [int(p) for p in rec['tpos']]
            hidden = forward_hidden(ids)
            qlp = logprobs_for(hidden, [p - 1 for p in tpos])
            del hidden
            tlp = np.load(str(TEACHER / 'eval' / f"{rec['id']}.npy"), mmap_mode='r')
            n = len(tpos); tgt_all = np.asarray([ids[p] for p in tpos], dtype=np.int64)
            kl_arr = np.empty(n, np.float32); top1_arr = np.empty(n, np.uint8)
            nt_arr = np.empty(n, np.float32); nq_arr = np.empty(n, np.float32)
            for a in range(0, n, 256):
                b = min(n, a + 256)
                t = np.asarray(tlp[a:b], dtype=np.float32); q = qlp[a:b].astype(np.float32)
                per_kl = (np.exp(t) * (t - q)).sum(-1); tgt = tgt_all[a:b]; ar = np.arange(b - a)
                kl_arr[a:b] = per_kl; nt_arr[a:b] = -t[ar, tgt]; nq_arr[a:b] = -q[ar, tgt]
                top1_arr[a:b] = (q.argmax(1) == t.argmax(1)).astype(np.uint8)
            d = dom[rec['domain']]; d['tokens'] += n; d['kl'].append(kl_arr); d['top1'] += int(top1_arr.sum())
            d['nll_t'] += float(nt_arr.astype(np.float64).sum()); d['nll_q'] += float(nq_arr.astype(np.float64).sum())
            del qlp, tlp
        per_domain = []
        for dn in domains:
            d = dom[dn]
            if not d['tokens']: continue
            kls = np.concatenate(d['kl'])
            per_domain.append(dict(domain=dn, tokens=d['tokens'], mean_kl=float(kls.astype(np.float64).mean()),
                                   median_kl=float(np.median(kls)), p90_kl=float(np.percentile(kls, 90)),
                                   top1_pct=100.0 * d['top1'] / d['tokens'],
                                   bf16_ppl=math.exp(d['nll_t'] / d['tokens']),
                                   quant_ppl=math.exp(d['nll_q'] / d['tokens'])))
        allk = np.concatenate([x for d in dom.values() for x in d['kl']])
        ttok = sum(d['tokens'] for d in dom.values()); ttop = sum(d['top1'] for d in dom.values())
        tnt = sum(d['nll_t'] for d in dom.values()); tnq = sum(d['nll_q'] for d in dom.values())
        overall = dict(tokens=ttok, mean_kl=float(allk.astype(np.float64).mean()),
                       median_kl=float(np.median(allk)), p90_kl=float(np.percentile(allk, 90)),
                       top1_pct=100.0 * ttop / max(ttok, 1), bf16_ppl=math.exp(tnt / max(ttok, 1)),
                       quant_ppl=math.exp(tnq / max(ttok, 1)),
                       delta_ppl_pct=100.0 * (math.exp(tnq / max(ttok, 1)) / math.exp(tnt / max(ttok, 1)) - 1.0))
    else:
        per_domain = []; overall = None
    wt2 = None
    if args.split in ('wt2', 'both'):
        wstart = args.wt2_start; wend = args.wt2_end or (args.max_wt2 if args.max_wt2 else 32)
        tmm = np.load(str(TEACHER / 'wt2_logprobs.f16.npy'), mmap_mode='r')
        wt_kls = []; wt_top = 0; wt_n = 0; wt_nt = 0.0; wt_nq = 0.0
        for w in range(wstart, wend):
            ids = [int(x) for x in wzt[w].tolist()]
            hidden = forward_hidden(ids); qlp = logprobs_for(hidden, list(range(0, 2047))); del hidden
            for a in range(0, 2047, 256):
                b = min(2047, a + 256)
                t = np.asarray(tmm[w, a:b], dtype=np.float32); q = qlp[a:b].astype(np.float32)
                per_kl = (np.exp(t) * (t - q)).sum(-1); tgt = wzt[w, a + 1:b + 1].astype(np.int64)
                ar = np.arange(b - a)
                wt_kls.append(per_kl); wt_top += int((q.argmax(1) == t.argmax(1)).sum())
                wt_n += len(tgt); wt_nt += float((-t[ar, tgt]).astype(np.float64).sum())
                wt_nq += float((-q[ar, tgt]).astype(np.float64).sum())
            del qlp
        wt_kl = np.concatenate(wt_kls)
        wt2 = dict(windows=wend - wstart, scored_tokens=int(wt_n), mean_kl=float(wt_kl.astype(np.float64).mean()),
                   median_kl=float(np.median(wt_kl)), p90_kl=float(np.percentile(wt_kl, 90)),
                   top1_pct=100.0 * wt_top / wt_n, bf16_ppl=math.exp(wt_nt / wt_n),
                   quant_ppl=math.exp(wt_nq / wt_n),
                   delta_ppl_pct=100.0 * (math.exp(wt_nq / wt_n) / math.exp(wt_nt / wt_n) - 1.0))
    rec_out = dict(kind='eval168_comp', label=args.label, model=str(args.model),
                   backend='exllamav3-q4_35b', eval_overall=overall, per_domain=per_domain,
                   wt2=wt2, wall_s=round(time.time() - t0, 1),
                   offload_split=args.offload_split, offload_layers=args.offload_layers,
                   offload_dynamic=(os.environ.get('EXL3_MOE_CPU_SWAP', '1') != '0'),
                   peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec_out, sort_keys=True) + '\n')
    summary = {}
    if overall:
        summary['overall'] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in overall.items()}
    if wt2:
        summary['wt2'] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in wt2.items()}
    print('[comp score]', args.label, json.dumps(summary, sort_keys=True), flush=True)
    try:
        model.unload()
    except Exception:
        pass


if __name__ == '__main__':
    main()
