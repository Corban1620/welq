"""Shared paths/helpers for exp163 (raw-headroom auto policy + v1.0 packaging verification)."""
from __future__ import annotations
import os, sys, json, time, statistics, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt163'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
EXP162 = ROOT / 'exp_opt/exp_opt162'
CKPT = {t: EXP162 / 'work/ckpt' / f'welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
FROZEN146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
TIERS = ('2.50', '2.80', '3.00')
TAG = {'2.50': '250', '2.80': '280', '3.00': '300'}
TAGS = ('250', '280', '300')
for _d in (RES, WORK, SCRIPTS):
    _d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '7.30')
os.environ.setdefault('WELQ_ATTN_SPLITS', '8')
os.environ.setdefault('WELQ_PF_BATCH_RATIO', '0.8')
os.environ.setdefault('WELQ_PF_DENSE8_PAIR', '0')
os.environ.setdefault('WELQ_VER_GRIDN', '8')
os.environ.setdefault('WELQ_DYN_T1_BUDGET_GIB', '14.58')
os.environ.setdefault('WELQ_DYN_T1_MAX_PROMPT', '512')


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def sha256_file(path, chunk=32 * 2**20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def verify_sha256sums(ckpt_dir, chunk=32 * 2**20):
    """Verify every entry listed in a checkpoint's SHA256SUMS file."""
    ck = Path(ckpt_dir); sp = ck / 'SHA256SUMS'
    if not sp.exists():
        return dict(kind='sha256sums_verify', checkpoint=str(ck), entries=0,
                    verified=0, ok=False, error='SHA256SUMS missing')
    entries = 0; ok = 0; bad = []; t0 = time.time()
    for line in sp.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        want, name = parts[0], parts[1].lstrip('*')
        fp = ck / name
        entries += 1
        if not fp.exists():
            bad.append(dict(file=name, error='missing')); continue
        got = sha256_file(fp, chunk)
        if got == want:
            ok += 1
        else:
            bad.append(dict(file=name, expected=want, actual=got))
    return dict(kind='sha256sums_verify', checkpoint=str(ck), entries=entries,
                verified=ok, ok=bool(entries > 0 and ok == entries and not bad),
                bad=bad[:5], wall_s=round(time.time() - t0, 2))
