"""exp143 Step 0: P-core AVX2/FMA CPU GEMV calibration + PCIe+GPU 1..8 miss curve."""
from __future__ import annotations
import os, sys, json, time, ctypes, statistics, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import numpy as np
import torch
import common143 as C
from welq.codebooks.col256 import make_emit, build_lut, emit_to_half2_u32
from welq.engine.offload.cpu_avx2 import (cpu_plan, emit_tab_float, col256_expert,
                                          col128_dot_raw, get_cpu_lib)
from welq.engine.offload.hip_ext import PinnedArena, get_offload_ext
from welq.quant.moe_quant import deterministic_signs

OUT = C.RES / 'step0_cpu_calib143.jsonl'
V127 = C.V127


def get_q4_expert(ld, direction, eid):
    meta_rates = [float(x) for x in ld['meta']['rates']]
    rate = meta_rates[eid]
    rstr = f'{rate:.1f}'
    grp = ld['experts'][direction][rstr]
    ids = [int(x) for x in grp['expert_ids']]
    i = ids.index(eid)
    pk = grp['packed'][i].reshape(-1).view(torch.int32).contiguous()
    delta = grp['Delta'].float().reshape(-1)[i].item()
    su = (grp['su'][i].float() * delta).numpy().astype(np.float32)
    sv = grp['sv'][i].float().numpy().astype(np.float32)
    return rstr, pk.numpy(), su, sv


def bench_cpu_qwen4(ld, threads_list=(4, 8, 16)):
    lib = get_cpu_lib('cpu_col256')
    rng = np.random.default_rng(1)
    rates = [float(x) for x in ld['meta']['rates']]
    chosen = {}
    for r in (2.0, 2.5, 3.0):
        for eid, rr in enumerate(rates):
            if abs(rr - r) < 1e-6:
                chosen[r] = eid; break
    res = []
    x2048 = np.ascontiguousarray(rng.standard_normal(2048).astype(np.float32))
    x512 = np.ascontiguousarray(rng.standard_normal(512).astype(np.float32))
    sg1024 = deterministic_signs(1024).cpu().numpy().astype(np.float32)
    sg512 = deterministic_signs(512).cpu().numpy().astype(np.float32)
    sg2048 = deterministic_signs(2048).cpu().numpy().astype(np.float32)
    for r, eid in chosen.items():
        K, L = (4, 10) if r == 2.0 else ((5, 9) if r == 2.5 else (6, 8))
        logn = 7 if r == 2.0 else 10
        tab = emit_tab_float(128 if r == 2.0 else 1024)
        _, gu_np, su_g, sv_g = get_q4_expert(ld, 'gateup', eid)
        _, dn_np, su_d, sv_d = get_q4_expert(ld, 'down', eid)
        gu_c = np.ascontiguousarray(gu_np); dn_c = np.ascontiguousarray(dn_np)
        outg = np.zeros(1024, np.float32); outd = np.zeros(2048, np.float32)
        yp = np.zeros(2048, np.float32)
        for nt in threads_list:
            plan_i = _plan_for(nt)
            nt_eff = plan_i.nthreads
            def gate():
                lib.cpu_col256_gateup_raw(gu_c.ctypes.data, sv_g.ctypes.data, x2048.ctypes.data,
                                          tab.ctypes.data, K, L, outg.ctypes.data,
                                          nt_eff, plan_i.ptr, nt_eff)
            def down():
                lib.cpu_col256_down_raw(dn_c.ctypes.data, x512.ctypes.data, tab.ctypes.data,
                                        K, L, outd.ctypes.data, nt_eff, plan_i.ptr, nt_eff)
            def expert():
                col256_expert(plan_i, gu_c, su_g, sv_g, dn_c, su_d, sv_d, x2048, sg1024, sg512,
                              sg2048, tab, K, L, 1.0, yp)
            for fn in (gate, down, expert):
                for _ in range(3): fn()
            tg = _time_us(gate, 20); td = _time_us(down, 20); te = _time_us(expert, 20)
            rec = dict(kind='cpu_qwen4', rate=r, K=K, L=L, threads=nt, threads_eff=nt_eff,
                       gateup_us=round(tg, 2), down_us=round(td, 2), expert_us=round(te, 2))
            C.append(OUT, rec); res.append(rec)
            print('[cpu q4]', rec, flush=True)
    return res, chosen


def _plan_for(nt):
    from welq.engine.offload.cpu_avx2 import CpuThreadPlan
    key = int(nt)
    plan = CpuThreadPlan(key)
    return plan


def _time_us(fn, n=20):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1e6


def bench_pcie_gpu_qwen4(ld, eids):
    ext = __import__('welq.engine.qwen4_engine', fromlist=['get_decode_ext']).get_decode_ext()
    dev = torch.device('cuda:0')
    offx = get_offload_ext()
    # select 8 experts of the same rate 2.5 for GPU microbench
    rates = [float(x) for x in ld['meta']['rates']]
    sel = [e for e, r in enumerate(rates) if abs(r - 2.5) < 1e-6][:8]
    gu_list = []; dn_list = []; su_g = []; sv_g = []; su_d = []; sv_d = []
    for eid in sel:
        _, gu, sug, svg = get_q4_expert(ld, 'gateup', eid)
        _, dn, sud, svd = get_q4_expert(ld, 'down', eid)
        gu_list.append(gu); dn_list.append(dn)
        su_g.append(sug); sv_g.append(svg); su_d.append(sud); sv_d.append(svd)
    gu_packed = torch.from_numpy(np.ascontiguousarray(np.concatenate(gu_list))).to(dev).contiguous()
    dn_packed = torch.from_numpy(np.ascontiguousarray(np.concatenate(dn_list))).to(dev).contiguous()
    K = 5; L = 9
    gu_off = torch.zeros(256, dtype=torch.int32)
    dn_off = torch.zeros(256, dtype=torch.int32)
    cur = 0
    for e in range(8):
        gu_off[e] = cur; cur += 32768 * K
    cur = 0
    for e in range(8):
        dn_off[e] = cur; cur += 16384 * K
    gu_off = gu_off.to(dev); dn_off = dn_off.to(dev)
    gu_su = torch.zeros((256, 1024), dtype=torch.float32, device=dev)
    gu_sv = torch.zeros((256, 2048), dtype=torch.float32, device=dev)
    dn_su = torch.zeros((256, 2048), dtype=torch.float32, device=dev)
    dn_sv = torch.zeros((256, 512), dtype=torch.float32, device=dev)
    for e in range(8):
        gu_su[e] = torch.from_numpy(su_g[e]).to(dev)
        gu_sv[e] = torch.from_numpy(sv_g[e]).to(dev)
        dn_su[e] = torch.from_numpy(su_d[e]).to(dev)
        dn_sv[e] = torch.from_numpy(sv_d[e]).to(dev)
    rate_of = torch.full((256,), 1, dtype=torch.int8, device=dev)
    _, l7 = make_emit(4, 10, 128); _, l10 = make_emit(8, 8, 1024)
    lut7 = torch.from_numpy(np.ascontiguousarray(l7.astype(np.float32))).to(dev)
    lut10 = torch.from_numpy(np.ascontiguousarray(l10.astype(np.float32))).to(dev)
    _, l10b = make_emit(4, 10, 1024)
    xrot = torch.randn(2048, dtype=torch.float32, device=dev) * 0.1
    ids = torch.arange(8, dtype=torch.int32, device=dev)
    wts = torch.full((8,), 0.125, dtype=torch.float32, device=dev)
    part = torch.zeros(2 * 8 * 1024, dtype=torch.float32, device=dev)
    y_gu = torch.zeros(8 * 1024, dtype=torch.float32, device=dev)
    xr = torch.zeros(8 * 512, dtype=torch.float32, device=dev)
    ypart = torch.zeros(8 * 2048, dtype=torch.float32, device=dev)
    sg1024 = deterministic_signs(1024, device=dev)
    sg512 = deterministic_signs(512, device=dev)
    sg2048 = deterministic_signs(2048, device=dev)
    max_expert_bytes = 655360 + 327680
    host = PinnedArena(max_expert_bytes * 8)
    dest = torch.empty(max_expert_bytes * 8, dtype=torch.uint8, device=dev)
    copy_stream = torch.cuda.Stream()
    res = []
    for n in range(1, 9):
        # copy timing: n experts gu+dn bytes pinned H2D on copy stream
        nbytes = 655360 + 327680
        def do_copy():
            copy_stream.wait_stream(torch.cuda.current_stream())
            for j in range(n):
                offx.hip_copy_h2d(dest, j * nbytes, host.ptr, nbytes, copy_stream.cuda_stream)
            torch.cuda.current_stream().wait_stream(copy_stream)
        def do_gpu():
            ext.moe_gateup_split_off_n(gu_packed, gu_off, gu_sv, xrot, ids, rate_of,
                                       part, lut7, lut10, 2, n)
            ext.moe_gateup_epi_prep_n(part, gu_su, dn_sv, sg1024, sg512, ids, y_gu, xr, n)
            ext.moe_down_fast_off_n(dn_packed, dn_off, dn_su, sg2048, xr, ids, wts,
                                    rate_of, ypart, lut7, lut10, 2, n)
        for _ in range(3): do_copy(); do_gpu(); torch.cuda.synchronize()
        t0 = time.perf_counter(); iters = 20
        for _ in range(iters):
            do_copy(); do_gpu(); torch.cuda.synchronize()
        tot_us = (time.perf_counter() - t0) / iters * 1e6
        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
        # event-based copy only
        evs = []
        for _ in range(iters):
            copy_stream.wait_stream(torch.cuda.current_stream())
            e0.record(copy_stream)
            for j in range(n):
                offx.hip_copy_h2d(dest, j * nbytes, host.ptr, nbytes, copy_stream.cuda_stream)
            e1.record(copy_stream)
            torch.cuda.current_stream().wait_stream(copy_stream)
            torch.cuda.synchronize()
            evs.append(e0.elapsed_time(e1) * 1000.0)
        copy_us = statistics.median(evs)
        gev = []
        for _ in range(iters):
            e0.record(); do_gpu(); e1.record(); torch.cuda.synchronize()
            gev.append(e0.elapsed_time(e1) * 1000.0)
        gpu_us = statistics.median(gev)
        rec = dict(kind='pcie_gpu_qwen4', misses=n,
                   copy_us=round(copy_us, 2), gpu_us=round(gpu_us, 2),
                   pcie_gpu_us=round(copy_us + gpu_us, 2),
                   wall_sync_us=round(tot_us, 2))
        C.append(OUT, rec); res.append(rec)
        print('[pcie+gpu q4]', rec, flush=True)
    host.free()
    return res


def bench_cpu_cascade3():
    from welq.io.checkpoint import load_struct_safetensors
    import json
    p = C.C141
    wcfg = json.load(open(p / 'welq_config.json'))
    em = wcfg['expert_meta']
    plan = cpu_plan(0)
    e14, _ = make_emit(6, 8, 1024); e15, _ = make_emit(7, 8, 1024); e16, _ = make_emit(8, 8, 1024)
    tabf = np.ascontiguousarray(np.concatenate([
        e14.astype(np.float32).reshape(-1), e15.astype(np.float32).reshape(-1),
        e16.astype(np.float32).reshape(-1)]))
    rng = np.random.default_rng(2)
    tests = {
        'up_2.5': ('up', 5, 0, 9, 1, 0),
        'down_2.5': ('down', 5, 0, 9, 10, 0),
        'up_2.75': ('up', 5, 6, 10, 10, 1),
        'down_2.25': ('down', 4, 5, 10, 1, 0),
    }
    from welq.io.checkpoint import load_struct_safetensors
    # locate examples
    ex = {}
    for name, (dr, k, k2, ll, layer, eid) in tests.items():
        ld = load_struct_safetensors(p / f'layer_{layer:02d}.safetensors')
        mat = ld['welq'][f'expert_{dr}'][str(eid)]
        pk = mat['packed'].contiguous().reshape(-1).cpu().numpy()
        if pk.dtype != np.uint16:
            pk = pk.view(np.uint16)
        M, N = (1920, 2688) if dr == 'up' else (2688, 1920)
        x = np.ascontiguousarray(rng.standard_normal(N).astype(np.float32))
        out = np.zeros(M, np.float32)
        for _ in range(2):
            col128_dot_raw(plan, pk, x, tabf, M, N, k, k2, ll, out)
        t0 = time.perf_counter(); it = 10
        for _ in range(it):
            col128_dot_raw(plan, pk, x, tabf, M, N, k, k2, ll, out)
        us = (time.perf_counter() - t0) / it * 1e6
        ex[name] = us
        rec = dict(kind='cpu_cascade3', layer=layer, expert=eid, direction=dr,
                   k=k, k_alt=k2, L=ll, threads=plan.nthreads, dot_us=round(us, 2))
        C.append(OUT, rec); print('[cpu nem]', rec, flush=True)
        del ld
    rec = dict(kind='cpu_cascade3_pair', threads=plan.nthreads,
               up_25_us=round(ex['up_2.5'], 2), down_25_us=round(ex['down_2.5'], 2),
               up_down_25_us=round(ex['up_2.5'] + ex['down_2.5'], 2),
               up_275_us=round(ex['up_2.75'], 2), down_225_us=round(ex['down_2.25'], 2))
    C.append(OUT, rec); print('[cpu nem pair]', rec, flush=True)
    return rec


def bench_pcie_gpu_cascade3():
    from welq.io.checkpoint import load_struct_safetensors
    from welq.kernels.nemotron_decode import get_nemotron_ext
    import json
    p = C.C141
    wcfg = json.load(open(p / 'welq_config.json'))
    ext = get_nemotron_ext(None)
    dev = torch.device('cuda:0')
    e14, _ = make_emit(6, 8, 1024); e15, _ = make_emit(7, 8, 1024); e16, _ = make_emit(8, 8, 1024)
    tab = np.ascontiguousarray(np.concatenate([emit_to_half2_u32(e14), emit_to_half2_u32(e15), emit_to_half2_u32(e16)]))
    tab_gpu = torch.from_numpy(tab).to(dev)
    lut_gpu = torch.from_numpy(np.ascontiguousarray(build_lut(1024).view(np.uint16).copy())).to(dev)
    def load_one(layer, direction, eid):
        ld = load_struct_safetensors(p / f'layer_{layer:02d}.safetensors')
        mat = ld['welq'][f'expert_{direction}'][str(eid)]
        pk = mat['packed'].contiguous().reshape(-1).cpu().numpy()
        if pk.dtype != np.uint16:
            pk = pk.view(np.uint16)
        meta = wcfg['expert_meta'][str(layer)][str(eid)][direction]
        return pk, int(meta['k']), int(meta.get('k_alt', 0) or 0), int(meta['L']), int(meta['packed_bytes'])
    up = load_one(1, 'up', 0)
    dn = load_one(10, 'down', 0)
    def kernel_time(pk, k, k2, L, M, N):
        pg = torch.from_numpy(np.ascontiguousarray(pk.astype(np.uint16))).to(dev)
        offs = torch.zeros(128, dtype=torch.int64, device=dev)
        idx = torch.zeros(6, dtype=torch.int32, device=dev)
        karr = torch.zeros(128, dtype=torch.int32, device=dev); karr[0] = k
        k2arr = torch.zeros(128, dtype=torch.int32, device=dev); k2arr[0] = k2
        larr = torch.zeros(128, dtype=torch.int32, device=dev); larr[0] = L
        xrot = torch.randn(6 * N, device=dev) * 0.1
        part = torch.zeros(6 * 8 * M, device=dev)
        def call():
            ext.col128_dot(pg, offs, idx, karr, k2arr, larr, xrot, part, M // 128, N // 8, M, 8, N, tab_gpu, lut_gpu)
        for _ in range(3): call()
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True); ts = []
        for _ in range(15):
            e0.record(); call(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1000.0)
        return statistics.median(ts) / 6.0  # per-slot amortized GPU us
    up_gpu = kernel_time(up[0], up[1], up[2], up[3], 1920, 2688)
    dn_gpu = kernel_time(dn[0], dn[1], dn[2], dn[3], 2688, 1920)
    offx = get_offload_ext()
    expert_bytes = up[4] + dn[4]
    host = PinnedArena(expert_bytes * 8)
    dest = torch.empty(expert_bytes * 8, dtype=torch.uint8, device=dev)
    cs = torch.cuda.Stream()
    res = []
    for n in range(1, 9):
        def copy_n():
            cs.wait_stream(torch.cuda.current_stream())
            for j in range(n):
                offx.hip_copy_h2d(dest, j * expert_bytes, host.ptr, expert_bytes, cs.cuda_stream)
            torch.cuda.current_stream().wait_stream(cs)
        for _ in range(2): copy_n(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True); ts = []
        for _ in range(15):
            cs.wait_stream(torch.cuda.current_stream())
            e0.record(cs)
            for j in range(n):
                offx.hip_copy_h2d(dest, j * expert_bytes, host.ptr, expert_bytes, cs.cuda_stream)
            e1.record(cs); torch.cuda.current_stream().wait_stream(cs); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        copy_us = statistics.median(ts)
        gpu_us = (up_gpu + dn_gpu) * n
        rec = dict(kind='pcie_gpu_cascade3_est', misses=n, copy_us=round(copy_us, 2),
                   gpu_us_est=round(gpu_us, 2), pcie_gpu_us_est=round(copy_us + gpu_us, 2),
                   per_expert_gpu_us=round(up_gpu + dn_gpu, 2))
        C.append(OUT, rec); res.append(rec); print('[pcie+gpu cascade]', rec, flush=True)
    host.free()
    return res


def main():
    if OUT.exists(): OUT.unlink()
    print('[calib] loading v127 layer_00.pt', flush=True)
    ld = torch.load(str(V127 / 'layer_00.pt'), map_location='cpu', weights_only=False)
    cpu_res, chosen = bench_cpu_qwen4(ld)
    pg_res = bench_pcie_gpu_qwen4(ld, chosen)
    cpg = bench_pcie_gpu_cascade3()
    nem = bench_cpu_cascade3()
    # derive split ratio: CPU misses per layer that fit inside measured GPU layer window
    _rows = [r['expert_us'] for r in cpu_res if r['threads'] == 8] or [r['expert_us'] for r in cpu_res]
    cpu_expert_us = statistics.mean(_rows)
    total_payload = 10278.66624e6
    gpu_layer_us = 8.2284e3 / 40.0  # measured full-VRAM decode graph 8.228 ms/tok / 40 layers
    cap = max(0, int(gpu_layer_us // cpu_expert_us))
    cap = min(cap, 8)
    rec = dict(kind='split_ratio', cpu_expert_us_8t=round(cpu_expert_us, 2), cpu_expert_us_16t=round(statistics.mean([r['expert_us'] for r in cpu_res if r['threads'] == 16]) if any(r['threads'] == 16 for r in cpu_res) else cpu_expert_us, 2),
               gpu_layer_budget_us=round(gpu_layer_us, 2), cpu_miss_cap=cap,
               split_ratio=round(cap / 8.0, 4),
               pcie_gpu_us_per_miss_2p5=round(pg_res[0]['pcie_gpu_us'], 2),
               note='CPU is assigned only to non-admitted (scratch) misses; cap derived from '
                    'cpu_expert_us fitting inside the per-layer GPU window')
    C.append(OUT, rec); print('[split]', rec, flush=True)
    print('STEP0_CPU_CALIB143 DONE', flush=True)


if __name__ == '__main__':
    main()
