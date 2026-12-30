"""Shared paths/constants for exp160 (engine-only NemoChonk DFlash diagnosis/fix)."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt160'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
EXP159 = ROOT / 'exp_opt/exp_opt159'
EXP159_RES = EXP159 / 'results'
CKPT = {t: EXP159 / 'work/ckpt' / f'welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
FROZEN146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
TIERS = ('2.50', '2.80', '3.00')
TAGS = {'2.50': '250', '2.80': '280', '3.00': '300'}
TAG = TAGS
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
# Same locked exp159 live-engine defaults (step4 scripts may override first).
os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '7.30')
os.environ.setdefault('WELQ_ATTN_SPLITS', '8')
os.environ.setdefault('WELQ_PF_BATCH_RATIO', '0.8')
os.environ.setdefault('WELQ_PF_DENSE8_PAIR', '0')
os.environ.setdefault('WELQ_VER_GRIDN', '8')
os.environ.setdefault('WELQ_DYN_T1_BUDGET_GIB', '14.58')
os.environ.setdefault('WELQ_DYN_T1_MAX_PROMPT', '512')
for _d in (RES, WORK, SCRIPTS):
    _d.mkdir(parents=True, exist_ok=True)


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def load_k0_refs():
    """Canonical exp159 K=0 baselines (read-only)."""
    out = {}
    for r in rows(EXP159_RES / 'step4_bench159.jsonl'):
        if r.get('kind') == 'bench_summary159':
            out[r['tier']] = dict(k0=r.get('k0', {}), k0_min=float(r.get('k0_min', 0.0)),
                                  prefill2k_tok_s=float(r.get('prefill2k_tok_s', 0.0)))
    return out
