"""exp152 shared paths/helpers (Phase 17A)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
import json, time, subprocess, shutil
from pathlib import Path
import numpy as np

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt152'
SCRIPT = EXP / 'scripts'
RES = EXP / 'results'; RES.mkdir(parents=True, exist_ok=True)
WORK = EXP / 'work'; WORK.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
FROZEN141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
CKPT146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
CKPT_QWEN4 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
CKPT_MUSE = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
ASSIST_MUSE = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'
MTP_SRC = WORK / 'mtp_src/mtp-native.safetensors'
DMTP_DIR = WORK / 'welq_nemochonk_dmtp5'
VBUILD = ROOT / '.welq_build/viterbi141'
NEMO_BUILD = ROOT / '.welq_build/nemotron141'


def append(path: Path, rec: dict):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + '\n')


def rows(path: Path):
    path = Path(path)
    if not path.exists(): return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def disk_free_gib(p=ROOT):
    st = shutil.disk_usage(str(p)); return round(st.free / 2**30, 2)


def dir_bytes(p: Path):
    p = Path(p)
    if not p.exists(): return 0
    if p.is_file(): return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())
