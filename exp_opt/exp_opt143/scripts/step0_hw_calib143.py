"""exp143 Step 0: PCIe pinned vs pageable H2D DMA + gfx1201 compute/copy queue-overlap stability."""
from __future__ import annotations
import os, sys, json, time, subprocess, statistics, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import torch
import common143 as C
OUT = C.RES / 'step0_hw_calib143.jsonl'

def ev_copy_us(gpu, src, n=30):
    for _ in range(3): gpu.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record(); gpu.copy_(src, non_blocking=True); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts), min(ts), max(ts)

def h2d_bench():
    dev = torch.device('cuda:0')
    res = []
    for mib in (0.5, 1.0, 2.0, 4.0):
        n = int(mib * 1024 * 1024)
        pinned = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        pageable = torch.empty(n, dtype=torch.uint8)
        gpu_p = torch.empty(n, dtype=torch.uint8, device=dev)
        gpu_g = torch.empty(n, dtype=torch.uint8, device=dev)
        med_p, lo_p, hi_p = ev_copy_us(gpu_p, pinned)
        med_g, lo_g, hi_g = ev_copy_us(gpu_g, pageable)
        rec = dict(kind='h2d143', size_mib=mib, bytes=n,
                   pinned_us=round(med_p, 2), pinned_gbps=round(n / (med_p * 1e-6) / 1e9, 2),
                   pinned_min_us=round(lo_p, 2), pinned_max_us=round(hi_p, 2),
                   pageable_us=round(med_g, 2), pageable_gbps=round(n / (med_g * 1e-6) / 1e9, 2),
                   pageable_min_us=round(lo_g, 2), pageable_max_us=round(hi_g, 2),
                   pinned_flag=bool(pinned.is_pinned()))
        C.append(OUT, rec); res.append(rec)
        print(f"[h2d143] {mib:g} MiB pinned {rec['pinned_us']}us {rec['pinned_gbps']}GB/s pageable {rec['pageable_us']}us {rec['pageable_gbps']}GB/s", flush=True)
    return res

def overlap_child():
    dev = torch.device('cuda:0')
    # Large compute tensor on compute stream; 32 MiB H2D on dedicated copy stream.
    x = torch.randn(2200, 2200, device=dev)
    y = torch.empty_like(x)
    n = 32 * 1024 * 1024
    pinned = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(n, dtype=torch.uint8, device=dev)
    sc = torch.cuda.Stream(); st = torch.cuda.Stream()
    # warm both streams
    with torch.cuda.stream(sc):
        torch.mm(x, x, out=y)
    with torch.cuda.stream(st):
        gpu.copy_(pinned, non_blocking=True)
    torch.cuda.synchronize()
    bursts = []
    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
    for _ in range(20):
        torch.cuda.synchronize()
        e0.record()
        with torch.cuda.stream(sc):
            for _ in range(3):
                torch.mm(x, x, out=y)
        with torch.cuda.stream(st):
            gpu.copy_(pinned, non_blocking=True)
        sc.synchronize(); st.synchronize(); e1.record()
        torch.cuda.synchronize()
        bursts.append(e0.elapsed_time(e1))
    return bursts

def overlap_bench():
    envs = [('default', {k: v for k, v in os.environ.items() if k != 'DEBUG_HIP_DYNAMIC_QUEUES'}),
            ('debug_dynamic_queues_0', {**os.environ, 'DEBUG_HIP_DYNAMIC_QUEUES': '0'})]
    res = []
    for label, env in envs:
        env['PYTORCH_CUDA_ALLOC_CONF'] = ''
        code = (
            "import sys,json,torch; sys.path[:0]=['%s','%s']; "
            "import step0_hw_calib143 as S; print(json.dumps(S.overlap_child()))"
            % (str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts'))
        )
        r = subprocess.run([C.PY, '-c', code], capture_output=True, text=True, env=env, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        bursts = json.loads(r.stdout.strip().splitlines()[-1])
        rec = dict(kind='queue_overlap143', label=label,
                   env_debug_hip_dynamic_queues=env.get('DEBUG_HIP_DYNAMIC_QUEUES'),
                   bursts=len(bursts), min_ms=round(min(bursts), 4),
                   median_ms=round(statistics.median(bursts), 4),
                   max_ms=round(max(bursts), 4),
                   stdev_ms=round(statistics.pstdev(bursts), 4),
                   jitter_ratio=round(max(bursts) / max(min(bursts), 1e-9), 3))
        C.append(OUT, rec); res.append(rec)
        print('[overlap143]', rec, flush=True)
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--child', action='store_true'); args = ap.parse_args()
    if args.child:
        print(json.dumps(overlap_child())); return
    if OUT.exists(): OUT.unlink()
    torch.cuda.init(); torch.zeros(1, device='cuda')
    print('GPU', torch.cuda.get_device_name(0), 'CUDA', torch.cuda.is_available(),
          'driver queues env', os.environ.get('GPU_MAX_HW_QUEUES'), flush=True)
    h2d_bench(); overlap_bench()
    print('STEP0_HW_CALIB143 DONE', flush=True)

if __name__ == '__main__': main()
