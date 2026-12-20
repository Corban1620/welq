"""Shared paths/helpers for exp138b (Phase 10B Muse-Glimmer zero-disk engine optimization)."""
from __future__ import annotations
import os, json, time, hashlib, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt138b'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
CKPT = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
ASSIST = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'
TOKDIR = ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'
EVAL = ROOT / 'exp_opt/exp_opt138/work/eval_suite'
TEACHER = Path('/dev/shm/exp138_teacher')
VBUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_viterbi138'
MUSE_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse138'
GEMV_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_gemv138'
MR_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse_mr138'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
V95 = ROOT / 'exp_opt/exp_opt95/work/welq_sphere_v95.pt'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
for d in (RES, WORK):
    d.mkdir(parents=True, exist_ok=True)


def append(path, rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
    with open(path, 'a') as f:
        f.write(s + '\n')


def load(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def sha256_file(path, chunk=32 * 1024 * 1024):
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


def load_tok(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or TOKDIR))


def render_muse(tok, messages, **kw):
    kw.setdefault('current_date', '2026-12-20')
    kw.setdefault('add_generation_prompt', False)
    return tok.apply_chat_template(messages, tokenize=False, **kw)
