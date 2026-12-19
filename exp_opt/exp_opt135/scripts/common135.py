"""Shared paths/helpers for exp_opt135 (Phase 8D decode/prefill speed leap)."""
from __future__ import annotations
import os, json, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt135/results'
WORK = ROOT / 'exp_opt/exp_opt135/work'
SCRIPTS = ROOT / 'exp_opt/exp_opt135/scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
BUILD = str(WORK / 'extbuild_qwen4_decode135')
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


CAT = {
    'Code Generation': 'Code/Diff/Agentic', 'Code Editing': 'Code/Diff/Agentic',
    'Agentic Coding': 'Code/Diff/Agentic', 'Tools (Parallel)': 'Tools/JSON',
    'Tools (Single)': 'Tools/JSON', 'Tools (Multi-Step)': 'Tools/JSON',
    'Tools (No-Call)': 'Tools/JSON', 'Mathematics': 'Math',
    'General Chat': 'Chat', 'Multi-Turn Chat': 'Chat', 'Short Chat': 'Chat',
}


def load_24_prompts():
    d = json.load(open(SMOKE)); items = d['items']
    assert len(items) == 24, len(items)
    out = []
    for i, it in enumerate(items):
        ids = [int(x) for x in it['ids']]; tp = int(it['tpos'][0])
        cat = CAT[it['domain']]
        out.append(dict(idx=i, item_id=it['id'], domain=it['domain'], category=cat,
                        prompt=ids[:tp], prompt_tokens=tp))
    return out


CODE_EDIT_PROMPTS = [
    ("code_edit_python", "Reproduce the following Python function exactly, preserving every line and comment:\n"
     "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
     "        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n"
     "            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n"
     "    return out\n"),
    ("code_edit_js", "Apply the same style to this JavaScript function and reproduce the result verbatim:\n"
     "function debounce(fn, ms) {\n  let timer = null;\n  return function (...args) {\n"
     "    clearTimeout(timer);\n    timer = setTimeout(() => fn.apply(this, args), ms);\n  };\n}\n"),
    ("code_edit_rust", "Rewrite the same diff for this Rust function and keep every line identical to the original:\n"
     "fn factorial(n: u64) -> u64 {\n    let mut acc = 1u64;\n    for i in 2..=n {\n        acc *= i;\n    }\n    acc\n}\n"),
    ("code_edit_diff", "Produce a unified-style diff that repeats the exact replacement block and full context:\n"
     "--- a/config.py\n+++ b/config.py\n@@ -1,4 +1,4 @@\n-    retries = 3\n+    retries = 5\n"
     "     timeout = 30\n     backoff = 2\n     verbose = False\n"),
]


def disk_free_gib():
    st = os.statvfs(str(ROOT))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)
