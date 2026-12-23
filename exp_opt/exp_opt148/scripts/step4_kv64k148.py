"""exp148: 64K INT4 KV VRAM check (<=14.8 GiB)."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import torch, common148 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WORK / 'wmma_build')
from welq.engine.muse_engine import MuseEngine
torch.set_grad_enabled(False)
out = C.RES / 'step4_kv64k148.jsonl'
if out.exists():
    out.unlink()
eng = MuseEngine(str(C.CKPT), max_ctx=65536, kv_dtype='int4', verbose=False,
                 build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD), embed_host=True)
torch.cuda.reset_peak_memory_stats()
eng.reset_state(); eng.pos.fill_(65535); eng.tok.fill_(200000)
rec = dict(kind='kv64k148', max_ctx=65536, kv_dtype='int4',
           alloc_gib=round(torch.cuda.memory_allocated()/2**30, 3),
           peak_alloc_gib=round(torch.cuda.max_memory_allocated()/2**30, 3),
           peak_reserved_gib=round(torch.cuda.max_memory_reserved()/2**30, 3),
           pass_le_14_8GiB=bool(torch.cuda.max_memory_reserved()/2**30 <= 14.8))
C.append(out, rec)
print('[kv64k148]', rec, flush=True)
