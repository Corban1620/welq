"""exp154 shared paths/helpers (Phase 17C)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
import json, time, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt155'
SCRIPT = EXP / 'scripts'; RES = EXP / 'results'; WORK = EXP / 'work'
for d in (SCRIPT, RES, WORK): d.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
CKPT146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
FROZEN141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
CKPT_QWEN4 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'

def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f: f.write(json.dumps(rec, sort_keys=True, default=str) + '\n')
def rows(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
def disk_free_gib(): return round(shutil.disk_usage(str(ROOT)).free / 2**30, 2)
