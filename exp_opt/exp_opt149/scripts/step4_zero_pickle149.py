"""exp149 Step 4: zero-pickle runtime proof: patch torch.load to raise, load and run
both new safetensors tiers (no weight shard pickle), then verify legacy v127 .pt loads."""
from __future__ import annotations
import os, sys, json, time, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import torch
import common149 as C
from welq.engine.qwen4_engine import Qwen4Engine

out = C.RES / 'step4_zero_pickle149.jsonl'
if out.exists(): out.unlink()
real_load = torch.load
orig_torch_load = torch.load


def forbidden(*a, **kw):
    raise RuntimeError('torch.load called on zero-pickle runtime path: ' + str(a[:1]))


for tier, ckpt in (('2.25', C.CKPT_225), ('3.0', C.CKPT_30)):
    torch.load = forbidden
    try:
        t0 = time.time()
        eng = Qwen4Engine(str(ckpt), max_ctx=512, kv_dtype='bf16', verbose=False,
                          model_dir=str(C.BASE), engram_offload='ram')
        load_s = time.time() - t0
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        ids = [100, 200, 300, 400]
        eng.prefill_chunked(ids, chunk_size=128); torch.cuda.synchronize()
        cur = int(eng.get_argmax())
        eng.run_token(cur, use_graph=True, sync=True)
        tok1 = int(eng.get_argmax())
        rec = dict(kind='zero_pickle_runtime149', tier=tier, ckpt=str(ckpt),
                   torch_load_raised=False, load_s=round(load_s, 2),
                   prefill_ok=True, token0=cur, token1=tok1, pass_zero_pickle=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    finally:
        torch.load = orig_torch_load
    C.append(out, rec)
    print('[zero_pickle149]', json.dumps(rec, sort_keys=True), flush=True)

# legacy .pt compatibility on frozen v127
t0 = time.time()
eng = Qwen4Engine(str(C.V127), max_ctx=512, kv_dtype='bf16', verbose=False,
                  model_dir=str(C.BASE), engram_offload='ram')
load_s = time.time() - t0
eng.reset_state(); eng.capture_graph(); eng.reset_state()
eng.prefill_chunked([100, 200, 300, 400], chunk_size=128); torch.cuda.synchronize()
cur = int(eng.get_argmax()); eng.run_token(cur, use_graph=True, sync=True); tok1 = int(eng.get_argmax())
rec = dict(kind='legacy_pt_compat149', ckpt=str(C.V127), load_s=round(load_s, 2),
           token0=cur, token1=tok1, pass_legacy=True)
C.append(out, rec)
print('[zero_pickle149] legacy', json.dumps(rec, sort_keys=True), flush=True)
