"""exp147 Step 2: 32K GPU-mirror tiered KV parity (frac 1.0/0.5/0.25, K0+DSpine2 INT8 64/64)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C
import torch


def build_prompt(ctx):
    g = torch.Generator().manual_seed(14532768)
    return [int(x) for x in torch.randint(1000, 240000, (ctx,), generator=g).tolist()]


@torch.no_grad()
def run_variant(frac, idx_dtype, ctx, prompt_ids, ntok, do_dspine=True):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
    from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
    md = resolve_model_dir(None)
    t0 = time.time()
    eng = Qwen4Engine(str(C.V127), max_ctx=ctx + 128, kv_dtype='int4', verbose=False,
                      model_dir=str(md), kv_vram_fraction=frac, qsa_indexer_dtype=idx_dtype)
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    seg = 8192; t1 = time.time(); pos = 0
    while pos < len(prompt_ids):
        end = min(len(prompt_ids), pos + seg)
        eng.prefill_chunked(prompt_ids[pos:end], chunk_size=256, resume=(pos > 0))
        pos = end
    torch.cuda.synchronize(); prefill_s = time.time() - t1
    peak_pre = torch.cuda.max_memory_allocated() / 2**30
    logits0 = eng.logits.detach().cpu().clone(); cur = int(logits0.argmax())
    k0_tokens = [cur]; k0_logits = [logits0]; t2 = time.time()
    for _ in range(ntok - 1):
        eng.pre_step(cur); torch.cuda.synchronize(); eng.graph.replay(); torch.cuda.synchronize()
        lg = eng.logits.detach().cpu().clone(); cur = int(lg.argmax())
        k0_tokens.append(cur); k0_logits.append(lg)
    k0_s = time.time() - t2
    peak_k0 = torch.cuda.max_memory_allocated() / 2**30
    mir = getattr(eng, 'tiered_mirror', None)
    res = dict(kind='tiered_parity147', variant=f'{frac}:{idx_dtype}', frac=frac,
               qsa_indexer_dtype=idx_dtype, ctx=ctx, ntok=ntok, load_s=round(load_s, 2),
               prefill_s=round(prefill_s, 3), prefill_tok_s=round(len(prompt_ids) / max(prefill_s, 1e-9), 2),
               peak_prefill_gib=round(peak_pre, 4), peak_k0_gib=round(peak_k0, 4), k0_s=round(k0_s, 3),
               k0_tokens=k0_tokens,
               mirror_gpu_gib=round((mir.gpu_bytes / 2**30) if mir else 0.0, 4),
               mirror_host_gib=round((mir.host_bytes / 2**30) if mir else 0.0, 4),
               tier_stats=eng.tier_stats())
    if do_dspine:
        if getattr(eng, 'graph', None) is not None:
            eng.graph = None; eng.graph_nolm = None
        gc.collect(); torch.cuda.empty_cache()
        draft = Qwen4DSpine2DraftModel.from_int8(C.DSPINE_INT8, target_engine=None, device=eng.device)
        sess = Qwen4DSpine2Session(eng, draft, spec_mode='dspine2', dspark_thresh=None, verbose=False)
        eng.reset_state(); t3 = time.time()
        pend = sess.prefill_cached(prompt_ids, chunk_size=256, segment_size=seg, sync=True, sample=False)
        torch.cuda.synchronize(); ds_pre_s = time.time() - t3
        out = []; st0 = len(sess.stats); t4 = time.time()
        while len(out) < ntok:
            em, _ = sess.step(); out.extend(int(x) for x in em)
        ds_gen_s = time.time() - t4; sts = sess.stats[st0:]; ds_tokens = out[:ntok]
        res.update(dspine_prefill_s=round(ds_pre_s, 3), dspine_gen_s=round(ds_gen_s, 3),
                   dspine_tokens=ds_tokens,
                   dspine_match_k0=sum(int(a == b) for a, b in zip(ds_tokens, k0_tokens)),
                   dspine_rounds=len(sts),
                   dspine_tau=round(sum(int(s['emitted']) for s in sts) / max(1, len(sts)), 4),
                   dspine_draft_ms=round(sum(s['draft_ms'] for s in sts) / max(1, len(sts)), 3),
                   dspine_verify_ms=round(sum(s['verify_ms'] for s in sts) / max(1, len(sts)), 3),
                   peak_dspine_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   tier_stats_after=eng.tier_stats())
        del sess, draft; gc.collect(); torch.cuda.empty_cache()
    del eng; gc.collect(); torch.cuda.empty_cache()
    return res, k0_logits


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, default=32768)
    ap.add_argument('--ntok', type=int, default=64)
    ap.add_argument('--variants', default='1.0:fp32,0.5:fp32,0.25:fp32')
    ap.add_argument('--out', default=str(C.RES / 'step2_tiered_parity147.jsonl'))
    ap.add_argument('--no-dspine', action='store_true')
    ap.add_argument('--variant', default=None)
    ap.add_argument('--logit-out', default=None)
    args = ap.parse_args()
    out = Path(args.out)
    if args.variant:
        p = args.variant.split(':'); frac = float(p[0]); dt = p[1] if len(p) > 1 else 'fp32'
        prompt_ids = build_prompt(args.ctx)
        res, logits = run_variant(frac, dt, args.ctx, prompt_ids, args.ntok, do_dspine=not args.no_dspine)
        torch.save({'variant': res['variant'], 'logits': torch.stack(logits).cpu(),
                    'k0_tokens': res['k0_tokens']}, args.logit_out)
        C.append(out, res)
        print('TIERED VARIANT DONE', json.dumps({k: res[k] for k in ('variant','prefill_tok_s','peak_k0_gib','mirror_gpu_gib','mirror_host_gib','tier_stats')}, sort_keys=True), flush=True)
        return
    if out.exists(): out.unlink()
    vs = []
    for tok in args.variants.split(','):
        p = tok.split(':'); vs.append((float(p[0]), p[1] if len(p) > 1 else 'fp32'))
    ldir = C.WORK / 'parity_logits147'; ldir.mkdir(parents=True, exist_ok=True)
    base_by_dt = {}; base_res_by_dt = {}
    for frac, dt in vs:
        vname = f'{frac}:{dt}'
        lf = ldir / (vname.replace(':', '_') + '.pt')
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--ctx', str(args.ctx),
               '--ntok', str(args.ntok), '--variant', vname, '--out', str(out), '--logit-out', str(lf)]
        if args.no_dspine: cmd.append('--no-dspine')
        logp = C.WORK / ('step2_' + vname.replace(':', '_') + '.log')
        print('[tiered147] launching', vname, flush=True)
        env = os.environ.copy(); env['WELQ_VERIFY_EAGER'] = '1'
        env.update({k: str(v) for k, v in C.run_env().items() if k != 'PATH'})
        with open(logp, 'w') as lf_log:
            r = subprocess.run(cmd, cwd=str(ROOT), stdout=lf_log, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0:
            print(logp.read_text()[-4000:], flush=True)
            raise SystemExit(f'variant {vname} failed rc={r.returncode}')
        saved = torch.load(str(lf), map_location='cpu', weights_only=False)
        logits = [x for x in saved['logits']]; k0_tokens = saved['k0_tokens']
        rec = [json.loads(l) for l in open(out) if l.strip()][-1]
        assert rec['variant'] == vname
        if dt not in base_by_dt:
            base_by_dt[dt] = logits; base_res_by_dt[dt] = rec
            rec.update(ref_variant=vname, max_abs_vs_ref=0.0, match_k0_vs_ref=args.ntok)
        else:
            base = base_by_dt[dt]; base_res = base_res_by_dt[dt]
            maxd = max(float((a - b).abs().max()) for a, b in zip(base, logits))
            rec.update(ref_variant=base_res['variant'], max_abs_vs_ref=maxd,
                       match_k0_vs_ref=sum(int(a == b) for a, b in zip(base_res['k0_tokens'], k0_tokens)))
        rec['pass_logits'] = bool(rec['max_abs_vs_ref'] == 0.0)
        rec['pass_k0_tokens'] = bool(rec['match_k0_vs_ref'] == args.ntok)
        if not args.no_dspine:
            rec['pass_dspine_tokens'] = bool(rec.get('dspine_match_k0') == args.ntok)
            rec['pass_all'] = bool(rec['pass_logits'] and rec['pass_k0_tokens'] and rec['pass_dspine_tokens'])
        else:
            rec['pass_all'] = bool(rec['pass_logits'] and rec['pass_k0_tokens'])
        lines = [json.loads(l) for l in open(out) if l.strip()]
        lines[-1] = rec
        with open(out, 'w') as f:
            for x in lines: f.write(json.dumps(x, sort_keys=True) + '\n')
        print(f"[tiered147] {rec['variant']} max_abs={rec['max_abs_vs_ref']} k0={rec['match_k0_vs_ref']}/{args.ntok} "
              f"dspine={rec.get('dspine_match_k0','-')}/{args.ntok} pass={rec['pass_all']} "
              f"mirror_gpu={rec['mirror_gpu_gib']} host={rec['mirror_host_gib']} stats={rec.get('tier_stats_after', rec['tier_stats'])}", flush=True)
        if not rec['pass_all']:
            print('[tiered147] FAIL', rec['variant'], flush=True)
    print('TIERED PARITY147 DONE', flush=True)


if __name__ == '__main__':
    main()
