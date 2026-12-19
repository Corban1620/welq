"""Shared paths/helpers for exp_opt134 (Phase 8C concurrent multi-stream serving)."""
from __future__ import annotations
import os, json, time
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt134/results'
WORK = ROOT / 'exp_opt/exp_opt134/work'
SCRIPTS = ROOT / 'exp_opt/exp_opt134/scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
BUILD = str(WORK / 'extbuild_qwen4_decode134')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
RES.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def run_env():
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['WELQ_Q4_DECODE_BUILD'] = BUILD
    env['WELQ_TOKENIZER_DEPS'] = PYDEPS
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    return env


PROMPTS = {
    'coding': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include comments and example calls.",
    'json_tool': "You are an API assistant. Generate a JSON array of eight tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON. Be concise.",
    'math': "Compute 17*23, 144/12, and 7^3 step by step, then explain the order of operations and why each result follows. Include a short example.",
    'chat': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus. Include a short timeline.",
}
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
