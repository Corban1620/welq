"""exp153 Step 0: exact-ms profile of exp152 NemoChonk decode token and 2K prefill."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts')]
import torch
import common153 as C
from torch.profiler import profile, ProfilerActivity


def summarize_events(p, top=20):
    evs = p.key_averages()
    cpu = []
    for e in evs:
        try:
            ct = float(e.self_cpu_time_total) / 1000.0
        except Exception:
            ct = 0.0
        try:
            gt = float(e.self_device_time_total) / 1000.0
        except Exception:
            gt = 0.0
        cpu.append(dict(name=str(e.key), calls=int(e.count), cpu_ms=round(ct, 3), gpu_ms=round(gt, 3)))
    cpu.sort(key=lambda x: x['cpu_ms'], reverse=True)
    gpu = sorted(cpu, key=lambda x: x['gpu_ms'], reverse=True)
    return dict(cpu_top=cpu[:top], gpu_top=gpu[:top],
                total_cpu_ms=round(sum(x['cpu_ms'] for x in cpu), 3),
                total_gpu_ms=round(sum(x['gpu_ms'] for x in gpu), 3),
                total_calls=sum(x['calls'] for x in cpu))


@torch.no_grad()
def main():
    out = C.RES / 'step0_profile153.jsonl'; out.unlink(missing_ok=True)
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ' * 60,
               add_special_tokens=False)['input_ids']
    ids128 = [int(x) for x in base[:128]] + [10]
    ids2k = [int(x) for x in base][:2048]
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0)
    load_s = time.time() - t0
    print('[step0] loaded', round(load_s, 1), flush=True)
    # decode profile at ctx=128
    logits, _ = eng.prefill_layer_major(ids128[:128]); torch.cuda.synchronize()
    cur = int(logits.argmax().item())
    for _ in range(4):
        eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize()
    st = eng.offload_stats()
    acc0, miss0, reads0 = st['accesses'], st['misses'], st['source_reads']
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        t1 = time.perf_counter(); eng.step(cur); cur = eng.get_argmax(); torch.cuda.synchronize()
        dec_wall = (time.perf_counter() - t1) * 1000.0
    dec_ev = summarize_events(p, 18)
    st1 = eng.offload_stats()
    dec = dict(kind='profile_decode153', ctx=128, wall_ms=round(dec_wall, 3),
               ms_per_tok=round(dec_wall, 3), tok_s=round(1000.0 / dec_wall, 2),
               moe_accesses_delta=int(st1['accesses'] - acc0),
               moe_misses_delta=int(st1['misses'] - miss0),
               source_reads_delta=int(st1['source_reads'] - reads0),
               python_ops=dec_ev['total_calls'], cpu_total_ms=dec_ev['total_cpu_ms'],
               gpu_total_ms=dec_ev['total_gpu_ms'], events=dec_ev,
               load_s=round(load_s, 1), vram=eng.vram_gib(), rss_gib=st1.get('rss_gib'))
    C.append(out, dec); print('[step0] decode', {k: dec[k] for k in ('wall_ms', 'moe_accesses_delta', 'moe_misses_delta', 'source_reads_delta', 'python_ops', 'cpu_total_ms', 'gpu_total_ms')}, flush=True)
    # 2K prefill profile
    st2 = eng.offload_stats(); pacc0, pread0 = st2['prefill_accesses'], st2['source_reads']
    eng.reset_state(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p2:
        t1 = time.perf_counter(); logits2, _ = eng.prefill_layer_major(ids2k); torch.cuda.synchronize()
        pre_wall = time.perf_counter() - t1
    pre_ev = summarize_events(p2, 18)
    st3 = eng.offload_stats()
    pre = dict(kind='profile_prefill153', tokens=2048, wall_s=round(pre_wall, 3),
               tok_s=round(2048.0 / pre_wall, 1), prefill_chunk_size=int(eng.prefill_chunk_size),
               prefill_accesses_delta=int(st3['prefill_accesses'] - pacc0),
               source_reads_delta=int(st3['source_reads'] - pread0),
               python_ops=pre_ev['total_calls'], cpu_total_ms=pre_ev['total_cpu_ms'],
               gpu_total_ms=pre_ev['total_gpu_ms'], events=pre_ev,
               rss_gib=st3.get('rss_gib'), vram=eng.vram_gib())
    C.append(out, pre); print('[step0] prefill', {k: pre[k] for k in ('wall_s', 'tok_s', 'prefill_chunk_size', 'prefill_accesses_delta', 'source_reads_delta', 'python_ops', 'cpu_total_ms', 'gpu_total_ms')}, flush=True)
    eng.close()


if __name__ == '__main__': main()
