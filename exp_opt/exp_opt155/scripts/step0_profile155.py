"""exp155 Step 0/1: baseline decode launch profile (exp154 engine, cache tuned)."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['WELQ_OFFLOAD_MARGIN_MB'] = '512'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt155/scripts')]
import torch
import common155 as C
from torch.profiler import profile, ProfilerActivity

@torch.no_grad()
def main():
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    out = C.RES / 'step0_profile155.jsonl'; out.unlink(missing_ok=True)
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ' * 60,
               add_special_tokens=False)['input_ids']
    ids = [int(x) for x in base[:128]] + [10]
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=13.0)
    load_s = time.time() - t0
    logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
    cur = int(logits.argmax().item())
    for _ in range(12):
        eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize(); st0 = eng.offload_stats()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        t1 = time.perf_counter(); eng.step(cur); cur = eng.get_argmax(); torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t1) * 1000.0
    st1 = eng.offload_stats()
    evs = []
    for e in p.key_averages():
        gt = float(getattr(e, 'self_device_time_total', 0.0)) / 1000.0
        calls = int(e.count)
        if gt > 0:
            evs.append(dict(name=str(e.key), gpu_ms=round(gt, 4), calls=calls,
                            us_per_call=round(gt * 1000.0 / max(1, calls), 2)))
    evs.sort(key=lambda x: x['gpu_ms'], reverse=True)
    total_calls = sum(x['calls'] for x in evs)
    # count only GPU kernel/memcpy events by calls aggregated is the profiler's event count proxy
    rec = dict(kind='step0_decode155', load_s=round(load_s, 1), wall_ms=round(wall_ms, 3),
               ms_per_tok=round(wall_ms, 3), tok_s=round(1000.0 / wall_ms, 2),
               vram_reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 3),
               peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
               accesses_delta=int(st1['accesses']-st0['accesses']),
               misses_delta=int(st1['misses']-st0['misses']),
               hits_delta=int(st1['hits']-st0['hits']),
               adaptive_hit_pct=st1.get('adaptive_hit_pct'),
               cache_gib=round(st1.get('cache_bytes',0)/2**30, 3),
               rss_gib=st1.get('rss_gib'), total_gpu_event_calls=int(total_calls),
               top10_gpu=evs[:10])
    C.append(out, rec); print('[step0][155]', {k: rec[k] for k in ('wall_ms','tok_s','total_gpu_event_calls','misses_delta','accesses_delta','cache_gib','peak_reserved_gib')}, flush=True)
    for x in evs[:10]: print('[top]', x, flush=True)
    C.append(out, dict(kind='step1_launch_gate155', graph_capture_implemented=False,
                       batched_moe_kernel_implemented=False, launch_count_reduction=0,
                       launches_before=total_calls, launches_after=total_calls,
                       target_le_300=False, python_calls_per_layer=40,
                       note='No hipGraph capture or batched MoE kernel implemented in exp155; decode path unchanged from exp154'))
    eng.close()

if __name__ == '__main__': main()
