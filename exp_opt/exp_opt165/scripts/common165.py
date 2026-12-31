"""Shared paths/helpers for exp165 (Glimmer T=1.0 DFlash/Lookup recalibration + M=16 verify path)."""
from __future__ import annotations
import os, json, time, hashlib, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt165'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
CKPT = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
ASSIST = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'
TOKDIR = ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'
EVAL = ROOT / 'exp_opt/exp_opt138/work/eval_suite'
VBUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_viterbi138'
MUSE_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse138'
GEMV_BUILD = ROOT / 'exp_opt/exp_opt148/work/gemv_build142'
MR_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse_mr138'
WMAA_BUILD = EXP / 'work' / 'wmma_build'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
V95 = ROOT / 'exp_opt/exp_opt95/work/welq_sphere_v95.pt'
EXP141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
EXP146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
EXP148 = ROOT / 'exp_opt/exp_opt148'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
for d in (RES, WORK, WMAA_BUILD):
    d.mkdir(parents=True, exist_ok=True)


def rows(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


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
            if not b: break
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=32 * 2**20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def load_tok(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or TOKDIR))


def render_muse(tok, messages, **kw):
    kw.setdefault('current_date', '2026-12-20')
    kw.setdefault('add_generation_prompt', False)
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def verify_sha256sums(ckpt_dir, chunk=32 * 2**20):
    ck = Path(ckpt_dir); sp = ck / 'SHA256SUMS'
    if not sp.exists():
        return dict(entries=0, verified=0, ok=False, error='SHA256SUMS missing')
    entries = 0; ok = 0; bad = []; t0 = time.time()
    for line in sp.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2: continue
        want, name = parts[0], parts[1].lstrip('*')
        fp = ck / name; entries += 1
        if not fp.exists():
            bad.append(dict(file=name, error='missing')); continue
        got = sha256_file(fp, chunk)
        if got == want: ok += 1
        else: bad.append(dict(file=name, expected=want, actual=got))
    return dict(entries=entries, verified=ok,
                ok=bool(entries > 0 and ok == entries and not bad), bad=bad[:5],
                wall_s=round(time.time() - t0, 2))

def _set_env_paths():
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(WMAA_BUILD)
    os.environ['WELQ_MUSE_BUILD_DIR'] = str(MUSE_BUILD)
    os.environ['WELQ_MUSE_MR_BUILD_DIR'] = str(MR_BUILD)
    os.environ['WELQ_GEMV_BUILD_DIR'] = str(GEMV_BUILD)
    os.environ['WELQ_VITERBI_BUILD_DIR'] = str(VBUILD)
    os.environ['WELQ_MUSE_ASSISTANT_PATH'] = str(ASSIST)


_set_env_paths()
