"""exp154 Step 0: decode top-10 GPU kernels/launches + VRAM budget explanation."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt154/scripts')]
import torch
import common154 as C
from torch.profiler import profile, ProfilerActivity

@torch.no_grad()
def main():
    out = C.RES / 'step0_profile154.jsonl'; out.unlink(missing_ok=True)
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ' * 60,
               add_special_tokens=False)['input_ids']
    ids = [int(x) for x in base[:128]] + [10]
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0)
    load_s = time.time() - t0
    logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
    cur = int(logits.argmax().item())
    for _ in range(12):
        eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize()
    st0 = eng.offload_stats()
    mem0 = torch.cuda.memory_allocated() / 2**30
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        t1 = time.perf_counter(); eng.step(cur); cur = eng.get_argmax(); torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t1) * 1000
    st1 = eng.offload_stats()
    evs = []
    total_cuda_events = 0
    for e in p.key_averages():
        gt = float(getattr(e, 'self_device_time_total', 0.0)) / 1000.0
        calls = int(e.count)
        try: dev_ev = int(e.device_time_total > 0) if hasattr(e, 'device_time_total') else 0
        except Exception: dev_ev = 0
        if gt > 0:
            evs.append(dict(name=str(e.key), gpu_ms=round(gt, 4), calls=calls,
                            us_per_call=round(gt * 1000.0 / max(1, calls), 2)))
            total_cuda_events += calls
    evs.sort(key=lambda x: x['gpu_ms'], reverse=True)
    top10 = evs[:10]
    # count CUDA kernel launches via chrome trace-ish profile events
    try:
        tex = p.events()
        launches = sum(1 for x in tex if getattr(x, 'device_type', None) is not None and str(getattr(x, 'device_type', '')).endswith('CUDA') and getattr(x, 'cuda_time_total', 0) >= 0 and getattr(x, 'name', '') and 'Memcpy' not in str(x.name) and 'Memset' not in str(x.name))
        # fallback: sum calls of non-memcpy/non-memset GPU events
        kern_launch = sum(int(e.count) for e in p.key_averages()
                          if float(getattr(e, 'self_device_time_total', 0.0)) > 0
                          and not any(x in str(e.key) for x in ('Memcpy', 'Memset', 'HtoD', 'DtoH', '[CUDA memcpy')))
    except Exception:
        kern_launch = sum(x['calls'] for x in evs if 'Memcpy' not in x['name'] and 'Memset' not in x['name'])
    rec = dict(kind='step0_decode154', load_s=round(load_s, 1), wall_ms=round(wall_ms, 3),
               ms_per_tok=round(wall_ms, 3), tok_s=round(1000.0 / wall_ms, 2),
               vram_alloc_gib=round(mem0, 3),
               vram_reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 3),
               peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
               offload=dict(mode=st1.get('mode'), budget_bytes=st1.get('budget_bytes'),
                            base_reserved_bytes=st1.get('base_reserved_bytes'),
                            cache_bytes=st1.get('cache_bytes'), cache_fraction=st1.get('cache_fraction'),
                            rate_slots=st1.get('rate_slots'), adaptive_hit_pct=st1.get('adaptive_hit_pct'),
                            accesses=st1.get('accesses'), misses=st1.get('misses'),
                            hits=st1.get('hits'), source_reads=st1.get('source_reads'),
                            vram_gib=st1.get('vram_gib'), rss_gib=st1.get('rss_gib')),
               accesses_delta=int(st1['accesses'] - st0['accesses']),
               misses_delta=int(st1['misses'] - st0['misses']),
               hits_delta=int(st1['hits'] - st0['hits']),
               source_reads_delta=int(st1['source_reads'] - st0['source_reads']),
               total_gpu_events=len(evs), total_gpu_calls=sum(x['calls'] for x in evs),
               kernel_launches_est=int(kern_launch),
               top10_gpu=top10)
    C.append(out, rec); print('[step0]', {k: rec[k] for k in ('wall_ms','tok_s','vram_reserved_gib','vram_alloc_gib','misses_delta','accesses_delta','hits_delta','total_gpu_calls','kernel_launches_est')}, flush=True)
    for x in top10: print('[step0][top]', x, flush=True)
    # budget explanation arithmetic
    budget = int(st1['budget_bytes']); base = int(st1['base_reserved_bytes']); cache = int(st1['cache_bytes'])
    margin_actual = budget - base - cache
    C.append(out, dict(kind='step0_budget154', budget_gib=round(budget / 2**30, 3),
                       base_reserved_gib=round(base / 2**30, 3), cache_gib=round(cache / 2**30, 3),
                       implicit_margin_gib=round(margin_actual / 2**30, 3),
                       headline_margin_gib=2.0,
                       unused_to_15_2_gib=round(15.2 - torch.cuda.max_memory_reserved() / 2**30, 3),
                       note='2 GiB static margin + scratch/base keep reserved at 12.14 GiB; raising budget/reducing margin can add ~1.5-2 GiB cache slots'))
    eng.close()

if __name__ == '__main__': main()
