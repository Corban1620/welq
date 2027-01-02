"""Tune Qwen4 16K prefill outer segment / slab / pad settings on RDNA4 16GB + profile kernels."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass

import sys, json, time, statistics, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/tune_qwen_oseg167.jsonl'
QCKPT = {
    '2.25': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
    '3.0': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra',
}
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 900


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def safe_eval_call(fn):
    try:
        dt, pk_a, pk_r = fn()
        return True, dt, pk_a, pk_r, ''
    except Exception as e:
        return False, 0.0, 0.0, 0.0, f'{type(e).__name__}: {str(e)[:140]}'


@torch.no_grad()
def tune_tier(tier):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt))
    tok = load_qwen4_tokenizer(md)
    ids_all = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)]
    ids = ids_all[:16384]
    eng = Qwen4Engine(str(ckpt), max_ctx=16384, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=(tier == '3.0'), kv_vram_fraction=1.0)
    eng.prefill_chunked(ids_all[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()

    def make_run(oseg, cs):
        def _f():
            eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            if oseg >= 16384:
                eng.prefill_chunked(ids, chunk_size=cs, resume=False)
            else:
                pos = 0
                while pos < len(ids):
                    e = min(len(ids), pos + oseg)
                    eng.prefill_chunked(ids[pos:e], chunk_size=cs, resume=(pos > 0))
                    pos = e
            torch.cuda.synchronize()
            return time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30
        return _f

    configs = []
    if tier == '3.0':
        # baseline conservative (matches Step 0)
        configs.append(('base_1024', 1024, 256, '8', '2048', '2048'))
        for oseg in (2048, 4096, 8192, 16384):
            for cs, slab, pad, dnl in ((1024, '8', '2048', '2048'), (2048, '8', '2048', '2048'), (1024, '12', '4096', '2048'), (2048, '12', '4096', '16384')):
                configs.append((f'o{oseg}_cs{cs}_s{slab}_p{pad}_d{dnl}', oseg, cs, slab, pad, dnl))
    else:
        # 2.25 baseline single 16384
        configs.append(('base_single_16384_cs2048', 16384, 2048, '8', '2048', '2048'))
        for oseg in (16384, 8192, 4096):
            for cs, slab, pad, dnl in ((1024, '8', '2048', '2048'), (2048, '8', '2048', '2048'), (4096, '8', '2048', '2048'), (2048, '12', '4096', '2048'), (2048, '12', '4096', '16384')):
                configs.append((f'o{oseg}_cs{cs}_s{slab}_p{pad}_d{dnl}', oseg, cs, slab, pad, dnl))

    for tag, oseg, cs, slab, pad, dnl in configs:
        os.environ['WELQ_PREFILL_MAX_SLAB'] = slab
        os.environ['WELQ_PREFILL_MAX_PAD'] = pad
        os.environ['WELQ_PF_DN_STACK_MAX_L'] = dnl
        # warmup once via safe_eval (skip timing)
        runf = make_run(oseg, cs)
        ok0, _, _, _, msg0 = safe_eval_call(runf)
        if not ok0:
            # release any traceback refs outside helper frame
            for _ in range(2):
                gc.collect(); torch.cuda.empty_cache()
            append(dict(kind='tune_qwen_config167', tier=tier, tag=tag, warmup_error=msg0))
            print(f'[tune qwen {tier}] {tag} warmup OOM/ERR {msg0[:70]}', flush=True)
            continue
        for _ in range(2):
            gc.collect(); torch.cuda.empty_cache()
        vals = []; pa = 0.0; pr = 0.0; oom = False
        for r in range(2):
            ok, dt, p_a, p_r, msg = safe_eval_call(runf)
            if not ok:
                oom = True
                append(dict(kind='tune_qwen_config167', tier=tier, tag=tag, run=r, error=msg))
                gc.collect(); torch.cuda.empty_cache()
                break
            vals.append(dt); pa = max(pa, p_a); pr = max(pr, p_r)
        if vals and not oom:
            ts = 16384.0 / statistics.mean(vals)
            rec = dict(kind='tune_qwen_config167', tier=tier, tag=tag, oseg=oseg, cs=cs, slab=slab, pad=pad, dnl=dnl,
                       mean_s=round(statistics.mean(vals), 4), tok_s=round(ts, 2),
                       peak_alloc_gib=round(pa, 4), peak_reserved_gib=round(pr, 4))
            append(rec)
            print(f'[tune qwen {tier}] {tag}: {rec["mean_s"]}s {ts:.1f} tok/s peakA {pa:.3f} peakR {pr:.3f}', flush=True)

    # Profiler top kernels on best safe config so far (simple pick oseg 4096 slab8 pad2048 for 3.0 else base single)
    best_rows = [r for r in OUT.read_text().splitlines() if r.strip()]
    cands = [json.loads(l) for l in best_rows if json.loads(l).get('kind') == 'tune_qwen_config167' and json.loads(l).get('tier') == tier and json.loads(l).get('mean_s')]
    best = min(cands, key=lambda r: r['mean_s']) if cands else None
    if best and best.get('peak_reserved_gib', 99) <= 15.0:
        os.environ['WELQ_PREFILL_MAX_SLAB'] = str(best['slab'])
        os.environ['WELQ_PREFILL_MAX_PAD'] = str(best['pad'])
        os.environ['WELQ_PF_DN_STACK_MAX_L'] = str(best['dnl'])
        runf = make_run(best['oseg'], best['cs'])
        runf()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            eng.reset_state()
            runf()
        evs = sorted(prof.key_averages(), key=lambda e: -(getattr(e, 'self_device_time_total', 0) or 0))[:25]
        krows = []
        for e in evs:
            t = (getattr(e, 'self_device_time_total', 0) or 0) / 1000.0
            if t > 0:
                krows.append(dict(name=e.key[:120], gpu_ms=round(t, 2), count=e.count))
        append(dict(kind='tune_qwen_kernel_profile167', tier=tier, tag=best['tag'], top_kernels=krows))
        print(f'[tune qwen {tier}] best {best["tag"]} kernels top5:', [(k['gpu_ms'], k['name'][:40]) for k in krows[:8]], flush=True)


def main():
    for tier in ('2.25', '3.0'):
        tune_tier(tier)


if __name__ == '__main__':
    main()
