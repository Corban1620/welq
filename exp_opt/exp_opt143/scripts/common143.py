"""Shared paths/helpers for exp143 (Phase 12A offload subsystem)."""
from __future__ import annotations
import os, json, time, hashlib, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt143'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
C141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
MUSE = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
MUSE_ASSIST = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
ENGRAM_V2 = ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin'
V95 = ROOT / 'exp_opt/exp_opt95/work/welq_sphere_v95.pt'
MODEL_DIR = ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
TOKDIR = ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'
for d in (RES, WORK): d.mkdir(parents=True, exist_ok=True)

def append(path, rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
    with open(path, 'a') as f: f.write(s + '\n')
def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []
def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path)); return round(st.f_bavail * st.f_frsize / 2**30, 4)
