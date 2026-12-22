"""exp143 Step2: --prefill-head-alias 2K/8K parity + peak VRAM saving check."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import numpy as np, torch
import common143 as C
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir

OUT = C.RES / 'step2_head143.jsonl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alias', type=int, default=1)
    ap.add_argument('--mode', default='pcie')
    ap.add_argument('--budget', type=float, default=8.0)
    a = ap.parse_args()
    ref = np.load(C.WORK / 'ref_q4_2k143.npz')
    ids0 = [int(x) for x in ref['ids']]
    md = str(resolve_model_dir(C.V127))
    for n in (2048, 8192):
        import gc
        try:
            del eng
        except Exception:
            pass
        gc.collect(); torch.cuda.empty_cache()
        t0 = time.time()
        mc = 4096 if n == 2048 else 8320
        eng = Qwen4Engine(str(C.V127), max_ctx=mc, kv_dtype='bf16', verbose=False,
                          model_dir=md, engram_offload='nvme', offload=a.mode,
                          vram_budget_gb=a.budget, prefill_head_alias=bool(a.alias))
        load_s = time.time() - t0
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        ids = (ids0 * ((n // len(ids0)) + 1))[:n]
        eng.reset_state()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=256)
        torch.cuda.synchronize()
        tp = time.perf_counter() - t0
        peak_pre = torch.cuda.max_memory_reserved() / 2**30
        lp = eng.logits.float().cpu().numpy().copy()
        eng.offload.cache.set_decode(True)
        cur = int(eng.get_argmax())
        toks = []
        for _ in range(32):
            toks.append(cur)
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            cur = int(eng.get_argmax())
        peak_all = torch.cuda.max_memory_reserved() / 2**30
        np.savez(C.WORK / f'head_{a.alias}_{n}.npz', logits=lp,
                 tokens=np.array(toks, dtype=np.int64), ids=np.array(ids, dtype=np.int64))
        rec = dict(kind='head_alias_143', alias=bool(a.alias), mode=a.mode, budget=a.budget,
                   n=n, load_s=round(load_s, 2), prefill_s=round(tp, 3),
                   prefill_tok_s=round(n / tp, 1), peak_pre_gib=round(peak_pre, 4),
                   peak_all_gib=round(peak_all, 4),
                   budget_ok=bool(peak_all <= a.budget + 1e-6 and peak_pre <= a.budget + 1e-6),
                   tokens_head=toks[:8])
        C.append(OUT, rec)
        print('[head]', json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
