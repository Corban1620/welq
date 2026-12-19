"""exp136 Step 1: before/after component ms profile on v127 @2K/8K (chunk=512).
Dense / MoE Dequant / MoE GEMM / GDN / QSA / Overhead are disjoint GPU-event
categories measured with the same instrumentation on baseline old prefill and the
new pure-BF16 prefill."""
from __future__ import annotations
import os, sys, json, time, inspect, importlib.util, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts')]
import torch
from common136 import RES, V127, PROMPT, make_ctx, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine import qwen4_prefill as pf
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps
from welq.kernels.col256_gemv import get_gemv_ext

OUT = RES / 'step1_profile136.jsonl'
PROBE = None
STACK = []


class Probe:
    def __init__(self):
        self.evs = []

    def wrap_outer(self):
        pass


def _record(cat, fn, *a, **k):
    global PROBE
    if PROBE is None:
        return fn(*a, **k)
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    try:
        return fn(*a, **k)
    finally:
        e.record(); PROBE.evs.append((cat, s, e))


def install(mod, mode, routed_line):
    C = mod._PrefillCtx
    orig = {}
    def outer(name, cat):
        fn = getattr(C, name); orig[name] = fn
        def wrap(self, *a, **k):
            STACK.append(cat)
            if PROBE is None:
                try: return fn(self, *a, **k)
                finally: STACK.pop()
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            try: return fn(self, *a, **k)
            finally:
                e.record(); PROBE.evs.append((cat+'_outer', s, e)); STACK.pop()
        setattr(C, name, wrap)
    def leaf(name, catfn):
        fn = getattr(C, name); orig[name] = fn
        def wrap(self, *a, **k):
            cat = catfn(self, a, k)
            if PROBE is None: return fn(self, *a, **k)
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            try: return fn(self, *a, **k)
            finally: e.record(); PROBE.evs.append((cat, s, e))
        setattr(C, name, wrap)
    def deq_cat(self, a, k):
        if mode == 'after':
            return 'dense_deq'
        f = inspect.currentframe().f_back
        while f is not None and not (f.f_code.co_filename.endswith('qwen4_prefill.py') or
                                     f.f_code.co_filename.endswith('old_prefill.py')):
            f = f.f_back
        if f is not None and f.f_code.co_name == 'mlp_stage' and f.f_lineno >= routed_line:
            return 'moe_deq'
        return 'dense_deq'
    leaf('dequant_at', deq_cat)
    leaf('lin_chunk', lambda self, a, k: 'lin_' + (STACK[-1] if STACK else 'none'))
    leaf('gated_residual', lambda self, a, k: 'hc')
    leaf('ple_chunk', lambda self, a, k: 'ple')
    leaf('build_ngram_row_offsets', lambda self, a, k: 'engram')
    leaf('gather_engram_gpu', lambda self, a, k: 'engram')
    outer('gdn_chunk', 'gdn_inner')
    outer('qsa_chunk', 'qsa_inner')
    outer('mlp_stage', 'mlp_inner')
    # routed expert dequant (old uses dequant_at via classification; new calls batched ext directly)
    if mode == 'after':
        extg = get_gemv_ext(n_lut=1024)
        for nm in ('dequant_col256_bf16_block_pair_batch',
                   'dequant_col256_bf16_block_pair_batch_t'):
            fn = getattr(extg, nm)
            def mk(nm, fn):
                def wrap(*a, **k):
                    if PROBE is None: return fn(*a, **k)
                    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    try: return fn(*a, **k)
                    finally: e.record(); PROBE.evs.append(('moe_deq', s, e))
                return wrap
            setattr(extg, nm, mk(nm, fn))


def make_old_module():
    spec = importlib.util.spec_from_file_location('oldpf136', ROOT/'exp_opt/exp_opt136/work/old_prefill.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def profile_phase(tag, mode, eng, tok, ctx, cs, mod):
    ids = make_ctx(tok, PROMPT, ctx)
    run = (lambda: mod.prefill_chunked(eng, ids, chunk_size=cs)) if mode == 'before' else \
          (lambda: pf.prefill_chunked(eng, ids, chunk_size=cs))
    eng.reset_state(); run(); torch.cuda.synchronize()
    clean = []
    for _ in range(2):
        eng.reset_state(); torch.cuda.synchronize(); t0 = time.perf_counter(); run(); torch.cuda.synchronize()
        clean.append(time.perf_counter() - t0)
    wall_clean = min(clean)
    global PROBE
    P = Probe(); PROBE = None
    eng.reset_state(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    P = Probe(); PROBE = P
    run(); torch.cuda.synchronize()
    wall_prof = time.perf_counter() - t0
    PROBE = None
    sums = {}
    for cat, s, e in P.evs:
        sums[cat] = sums.get(cat, 0.0) + s.elapsed_time(e)
    lin_total = sum(v for k, v in sums.items() if k.startswith('lin_'))
    dense_deq_total = sum(v for k, v in sums.items() if k == 'dense_deq')
    hc = sums.get('hc', 0.0); ple = sums.get('ple', 0.0); engram = sums.get('engram', 0.0)
    moe_deq = sums.get('moe_deq', 0.0)
    gdn_o = sums.get('gdn_inner_outer', 0.0); qsa_o = sums.get('qsa_inner_outer', 0.0)
    mlp_o = sums.get('mlp_inner_outer', 0.0)
    gdn = max(0.0, gdn_o - sums.get('lin_gdn_inner', 0.0) - sums.get('dense_deq_gdn_inner', 0.0))
    qsa = max(0.0, qsa_o - sums.get('lin_qsa_inner', 0.0) - sums.get('dense_deq_qsa_inner', 0.0))
    moe_gemm = max(0.0, mlp_o - sums.get('lin_mlp_inner', 0.0) -
                   sums.get('dense_deq_mlp_inner', 0.0) - sums.get('moe_deq_mlp_inner', 0.0))
    dense = lin_total + dense_deq_total + hc + ple + engram
    accounted = dense + moe_deq + moe_gemm + gdn + qsa
    wall_ms = max(wall_prof * 1000.0, accounted)
    overhead = max(0.0, wall_ms - accounted)
    rec = dict(kind='profile136', phase=tag, ckpt='v127', ctx=ctx, chunk_size=cs,
               wall_ms=round(wall_ms, 3),
               unprofiled_wall_ms=round(wall_clean * 1000.0, 3),
               unprofiled_tok_s=round(ctx / wall_clean, 2),
               dense_ms=round(dense, 3), moe_dequant_ms=round(moe_deq, 3),
               moe_gemm_ms=round(moe_gemm, 3), gdn_ms=round(gdn, 3),
               qsa_ms=round(qsa, 3), overhead_ms=round(overhead, 3),
               accounted_ms=round(accounted, 3),
               raw={k: round(v, 3) for k, v in sorted(sums.items())})
    append(OUT, rec)
    print(json.dumps({k: rec[k] for k in ('phase','ctx','wall_ms','unprofiled_wall_ms','dense_ms',
                                         'moe_dequant_ms','moe_gemm_ms','gdn_ms','qsa_ms','overhead_ms')}, sort_keys=True), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ctxs', default='2048,8192')
    ap.add_argument('--ckpt', default='v127'); args = ap.parse_args()
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    oldmod = make_old_module()
    mlp_src, mlp_start = inspect.getsourcelines(oldmod._PrefillCtx.mlp_stage)
    routed_old = next(mlp_start + i for i, ln in enumerate(mlp_src) if 'for e in range(256):' in ln)
    for tag, mode in (('before', 'before'), ('after', 'after')):
        torch.cuda.empty_cache()
        eng = Qwen4Engine(str(V127), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        mod = oldmod if mode == 'before' else pf
        install(mod, mode, routed_old)
        for ctx in [int(x) for x in args.ctxs.split(',')]:
            profile_phase(tag, mode, eng, tok, ctx, 512, mod)
        del eng; torch.cuda.empty_cache()
    print('PROFILE136 DONE', flush=True)


if __name__ == '__main__':
    main()
