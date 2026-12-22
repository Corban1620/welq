"""exp143: one Qwen4 v127 offload config: heated throughput/hit/peak + 2K 128-token parity."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import numpy as np, torch
import common143 as C
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir

BENCH = C.RES / 'step2_bench143.jsonl'
PAR = C.RES / 'step2_parity143.jsonl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True)
    ap.add_argument('--budget', type=float, required=True)
    ap.add_argument('--policy', default='adaptive')
    ap.add_argument('--tasks', default='bench,parity')
    a = ap.parse_args()
    tasks = set(a.tasks.split(','))
    ref = np.load(C.WORK / 'ref_q4_2k143.npz')
    ids2k = [int(x) for x in ref['ids']]
    md = str(resolve_model_dir(C.V127))
    t0 = time.time()
    eng = Qwen4Engine(str(C.V127), max_ctx=4096, kv_dtype='bf16', verbose=False,
                      model_dir=md, engram_offload='nvme', offload=a.mode,
                      vram_budget_gb=a.budget, offload_policy=a.policy)
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()

    if 'bench' in tasks:
        for ctx in (128, 2048):
            ids = ids2k[:ctx]
            eng.reset_state()
            eng.offload.reset_cache_seed()
            eng.offload.cache.set_decode(False)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            eng.prefill_chunked(ids, chunk_size=256)
            torch.cuda.synchronize()
            tp = time.perf_counter() - t0
            peak_pre = torch.cuda.max_memory_reserved() / 2**30
            pk_pre_t = torch.cuda.max_memory_allocated() / 2**30
            eng.offload.cache.set_decode(True)
            eng.offload.cache.reset_stats()
            eng.offload.source.n_reads = 0; eng.offload.source.n_bytes = 0
            eng.offload.cpu_expert_times = {}
            cur = int(eng.get_argmax())
            nwarm = 8; nmeas = 64
            for _ in range(nwarm):
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            wst = eng.offload.cache.summary()
            warm_hits = wst['hits']; warm_acc = wst['accesses']
            time.sleep(0.05)
            t0 = time.perf_counter()
            for _ in range(nmeas):
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            td = time.perf_counter() - t0
            st = eng.offload.cache.summary()
            peak_all = torch.cuda.max_memory_reserved() / 2**30
            ctimes = [x for v in eng.offload.cpu_expert_times.values() for x in v]
            rec = dict(kind='bench_q4_143', ckpt='v127', mode=a.mode, budget=a.budget,
                       policy=a.policy, ctx=ctx, load_s=round(load_s, 2),
                       prefill_s=round(tp, 3), prefill_tok_s=round(ctx / max(tp, 1e-9), 1),
                       peak_pre_gib=round(peak_pre, 4), peak_pre_alloc_gib=round(pk_pre_t, 4),
                       decode_tok_s=round(nmeas / td, 2), ms_tok=round(1000 * td / nmeas, 3),
                       hit_rate=round(st['hit_rate'], 4),
                       hit_rate_warm=round(warm_hits / max(1, warm_acc), 4),
                       hits=st['hits'], misses=st['misses'], accesses=st['accesses'],
                       admitted=st['admitted'], evicted=st['evicted'],
                       scratch_uses=st['scratch_uses'], cpu_misses=st['cpu_misses'],
                       cpu_mean_us=(round(float(np.mean(ctimes)), 1) if ctimes else 0.0),
                       src_reads=int(eng.offload.source.n_reads),
                       src_bytes=int(eng.offload.source.n_bytes),
                       prefill_thrash=int(st.get('prefill_thrash', 0)),
                       peak_all_gib=round(peak_all, 4),
                       budget_ok=bool(peak_all <= a.budget + 1e-6 and peak_pre <= a.budget + 1e-6),
                       slots=[int(x) for x in eng.offload.cache.n_slots],
                       cache_gib=round(eng.offload.cache.total_bytes / 2**30, 4))
            C.append(BENCH, rec)
            print('[bench]', json.dumps(rec), flush=True)

    if 'parity' in tasks:
        eng.reset_state()
        eng.offload.reset_cache_seed()
        eng.offload.cache.set_decode(False)
        eng.prefill_chunked(ids2k, chunk_size=256)
        torch.cuda.synchronize()
        lp = eng.logits.float().cpu().numpy()
        pre_maxabs = float(np.max(np.abs(lp - ref['logits_pre'])))
        eng.offload.cache.set_decode(True)
        steps = np.load(C.WORK / 'ref_q4_2k143_steps.npy', mmap_mode='r')
        rt = [int(x) for x in ref['tokens']]
        cur = int(eng.get_argmax())
        out = []; max_abs = 0.0; min_cos = 1.0
        for i in range(128):
            out.append(cur)
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            lg = eng.logits.float().cpu().numpy()
            rs = np.asarray(steps[i], dtype=np.float32)
            d = float(np.max(np.abs(lg - rs)))
            if i < 16:
                cs = float(np.dot(lg, rs) / (np.linalg.norm(lg) * np.linalg.norm(rs) + 1e-30))
                min_cos = min(min_cos, cs)
            max_abs = max(max_abs, d)
            cur = int(eng.get_argmax())
        match = sum(int(x == y) for x, y in zip(out, rt))
        st = eng.offload.cache.summary()
        ctimes = [x for v in eng.offload.cpu_expert_times.values() for x in v]
        rec = dict(kind='parity_q4_143', ckpt='v127', mode=a.mode, budget=a.budget,
                   policy=a.policy, tokens=128, match=match, prefill_maxabs=pre_maxabs,
                   max_abs=max_abs, min_cos=min_cos,
                   parity_ok=bool(match == 128 and min_cos >= 0.99995 and max_abs <= 5e-3),
                   exact_tokens=bool(match == 128),
                   out_head=out[:12], ref_head=rt[:12],
                   hit_rate=round(st['hit_rate'], 4), misses=st['misses'],
                   cpu_n=len(ctimes),
                   cpu_mean_us=(round(float(np.mean(ctimes)), 1) if ctimes else 0.0))
        C.append(PAR, rec)
        print('[parity]', json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
