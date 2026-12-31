"""Shared paths/helpers for exp166 WELQ v1.0.0 cross-family unification gates."""
from __future__ import annotations
import os, sys, json, time, hashlib, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt166'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')

NEMO_CKPT = {t: ROOT / 'exp_opt/exp_opt162/work/ckpt' / f'welq_nemochonk_95b_{t}bpw'
             for t in ('2.50', '2.80', '3.00')}
NEMO_TIERS = ('2.50', '2.80', '3.00')
TIERS = NEMO_TIERS
CKPT = NEMO_CKPT
EXP162 = ROOT / 'exp_opt/exp_opt162'
FROZEN146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'

CAS_CKPT = {t: ROOT / 'exp_opt/exp_opt151/work/ckpt' / f'welq_nemotron_cascade3_30b_{t}bpw'
            for t in ('2.0', '2.25', '2.5')}
CAS_TIERS = ('2.0', '2.25', '2.5')
CAS_VBUILD = ROOT / 'exp_opt/exp_opt151/work/extbuild_viterbi151'
CAS_EVAL = ROOT / 'exp_opt/exp_opt139/work/eval_suite'
CAS_META = ROOT / 'exp_opt/exp_opt139/work/meta'

MUSE_CKPT = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
MUSE_ASSIST = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'
MUSE_TOK = ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'
MUSE_EVAL = ROOT / 'exp_opt/exp_opt138/work/eval_suite'
MUSE_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse138'
MUSE_MR_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse_mr138'
MUSE_VBUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_viterbi138'
GEMV_BUILD = ROOT / 'exp_opt/exp_opt148/work/gemv_build142'
WMAA_BUILD = ROOT / 'exp_opt/exp_opt165/work/wmma_build'

PROTECTED_EXTRA = {
    'muse_30b': MUSE_CKPT,
    'muse_assistant': ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw',
    'exp141_cascade3': ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw',
    'exp146_nemochonk': FROZEN146,
    'exp153_dflash2_int8': DFLASH153,
}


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


def md5_file(path, chunk=32 * 2**20):
    h = hashlib.md5()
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
    ck = Path(ckpt_dir); sp = ck / 'SHA256SUMS'
    if not sp.exists():
        return dict(checkpoint=str(ck), entries=0, verified=0, ok=False,
                    error='SHA256SUMS missing')
    entries = 0; ok = 0; bad = []; t0 = time.time()
    for line in sp.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        want, name = parts[0], parts[1].lstrip('*')
        fp = ck / name; entries += 1
        if not fp.exists():
            bad.append(dict(file=name, error='missing')); continue
        got = sha256_file(fp, chunk)
        if got == want:
            ok += 1
        else:
            bad.append(dict(file=name, expected=want, actual=got))
    return dict(checkpoint=str(ck), entries=entries, verified=ok,
                ok=bool(entries > 0 and ok == entries and not bad),
                bad=bad[:5], wall_s=round(time.time() - t0, 2))


def set_muse_env():
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(WMAA_BUILD)
    os.environ['WELQ_MUSE_BUILD_DIR'] = str(MUSE_BUILD)
    os.environ['WELQ_MUSE_MR_BUILD_DIR'] = str(MUSE_MR_BUILD)
    os.environ['WELQ_GEMV_BUILD_DIR'] = str(GEMV_BUILD)
    os.environ['WELQ_VITERBI_BUILD_DIR'] = str(MUSE_VBUILD)
    os.environ['WELQ_MUSE_ASSISTANT_PATH'] = str(MUSE_ASSIST)
