"""exp143 Step2: --engram-direct-io exactness vs RAM + Linux page-cache growth over 500 steps."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import numpy as np, torch
import common143 as C
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir

OUT = C.RES / 'step2_engram143.jsonl'


def meminfo():
    d = {}
    for line in open('/proc/meminfo'):
        if ':' in line:
            k, v = line.split(':', 1)
            parts = v.split()
            if parts:
                d[k] = int(parts[0]) / 1024.0  # MiB
    return d


def run_engine(mode, direct):
    md = str(resolve_model_dir(C.V127))
    t0 = time.time()
    eng = Qwen4Engine(str(C.V127), max_ctx=1024, kv_dtype='bf16', verbose=False,
                      model_dir=md, engram_offload=mode, engram_direct_io=bool(direct))
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    ref = np.load('/tmp/opencode/ref_q4_143.npz')
    ids = [int(x) for x in ref['ids']]
    eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    lp = eng.logits.float().cpu().numpy().copy()
    cur = int(eng.get_argmax()); toks = []; steps = []
    for _ in range(16):
        toks.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        steps.append(eng.logits.float().cpu().numpy().copy())
        cur = int(eng.get_argmax())
    return eng, load_s, lp, toks, np.stack(steps)


def main():
    ref_eng, ls_r, lp_r, tok_r, st_r = run_engine('ram', False)
    ram_info = dict(load_s=round(ls_r, 2))
    del ref_eng; gc.collect(); torch.cuda.empty_cache()
    eng, ls_d, lp_d, tok_d, st_d = run_engine('nvme', True)
    md = eng.engram_direct
    max_abs_pre = float(np.max(np.abs(lp_d - lp_r)))
    max_abs_steps = float(np.max(np.abs(st_d - st_r)))
    tokens_match = sum(int(a == b) for a, b in zip(tok_d, tok_r))
    rec = dict(kind='engram_direct_143', mode=eng.engram_mode,
               direct_reader=bool(md is not None and md.direct),
               fallback_reason=getattr(eng, 'engram_direct_fallback', None),
               load_s=round(ls_d, 2), tokens_match=tokens_match, tokens=16,
               max_abs_prefill=max_abs_pre, max_abs_steps=max_abs_steps,
               exact_vs_ram=bool(max_abs_pre == 0.0 and max_abs_steps == 0.0 and tokens_match == 16),
               rows_read_before=md.n_rows, blocks_read_before=md.n_blocks)
    C.append(OUT, rec); print('[engram exact]', rec, flush=True)
    # 500 decode steps with O_DIRECT reader, measure Linux page-cache growth
    torch.cuda.synchronize(); time.sleep(1.0)
    m0 = meminfo()
    cur = tok_d[-1]
    for _ in range(500):
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        cur = int(eng.get_argmax())
    torch.cuda.synchronize(); time.sleep(0.5)
    m1 = meminfo()
    delta = {k: round(m1.get(k, 0.0) - m0.get(k, 0.0), 3)
             for k in ('Cached', 'Active(file)', 'Inactive(file)', 'SReclaimable', 'MemFree')}
    rec2 = dict(kind='engram_direct_cache_143', steps=500, rows_read=md.n_rows,
                blocks_read=md.n_blocks, direct=bool(md.direct),
                direct_rows_delta=md.n_rows - rec['rows_read_before'],
                cached_before_mib=round(m0['Cached'], 3),
                cached_after_mib=round(m1['Cached'], 3),
                cached_delta_mib=delta['Cached'],
                active_file_delta_mib=delta['Active(file)'],
                inactive_file_delta_mib=delta['Inactive(file)'],
                page_cache_growth_mib=max(0.0, delta['Cached']),
                cache_gate_le_16mib=bool(max(0.0, delta['Cached']) <= 16.0),
                exact_vs_ram=rec['exact_vs_ram'])
    C.append(OUT, rec2); print('[engram cache]', rec2, flush=True)
    eng.engram_direct.close()


if __name__ == '__main__':
    main()
