"""Shared paths/helpers for exp136 Phase 8E pure-BF16 prefill optimization."""
from __future__ import annotations
import os, json, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt136/results'
WORK = ROOT / 'exp_opt/exp_opt136/work'
SCRIPTS = ROOT / 'exp_opt/exp_opt136/scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
RES.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def run_env():
    env = os.environ.copy()
    # exp136 rule: explicitly empty PYTORCH_CUDA_ALLOC_CONF (no expandable_segments;
    # qwen4_engine.py uses setdefault, so the key must be present and empty).
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['WELQ_TOKENIZER_DEPS'] = PYDEPS
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    return env


PROMPT = ("Write a Python function that returns the longest increasing subsequence of an integer list, "
          "then write the equivalent Rust implementation using binary search. Include comments and example calls.")
FILLER = ("The quick brown fox jumps over the lazy dog while noting historical facts and "
          "technical details in a steady prose style. ")


def encode_chat(enc, text):
    segs = enc.encode([{'role': 'user', 'content': text}], None,
                      add_generation_prompt=True, reasoning_effort='off')
    return [int(x) for x in enc.to_tokens(segs)]


def make_ctx(tok, prompt, ctx):
    p = [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    if len(p) >= ctx:
        return p[:ctx]
    filler = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    need = ctx - len(p); f = []
    while len(f) < need:
        f.extend(filler)
    return f[:need] + p


def disk_free_gib():
    st = os.statvfs(str(ROOT))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)
