"""Shared paths/constants for exp156 (NemoChonk multi-BPW ultra tiers)."""
from __future__ import annotations
import os, json, time, math, hashlib, shutil, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt156'
WORK = EXP / 'work'; RES = EXP / 'results'; SCRIPTS = EXP / 'scripts'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
HFHUB = ROOT / 'hf_cache' / 'hub'
CKPT146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
SRC_REPO = 'mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
REPOS = {
    'sc260': ('turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3', 'sc_2.60bpw'),
    'sc312': ('turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3', 'sc_3.12bpw'),
    'ab302': ('abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw', 'main'),
}
CEIL_REPO = 'abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw'
TIERS = ('2.50', '2.80', '3.00')
for d in (WORK, RES, SCRIPTS): d.mkdir(parents=True, exist_ok=True)

def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    with open(path, 'a') as f: f.write(line + '\n')

def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []

def sha256_file(path, chunk=32*2**20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 2)

def fetch_url(url, timeout=120):
    req = urllib.request.Request(url, headers={'User-Agent': 'welq-exp156'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()
