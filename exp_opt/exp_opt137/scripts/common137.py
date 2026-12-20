"""Shared paths/helpers for exp137 (Phase 9A: disk cleanup + Engram offload + DFlash-2/DMTP/DSpark)."""
from __future__ import annotations
import os, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt137/results'
WORK = ROOT / 'exp_opt/exp_opt137/work'
SCRIPTS = ROOT / 'exp_opt/exp_opt137/scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
DF_DIR = WORK / 'dflash2'
SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
RES.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def run_env(extra=None):
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['WELQ_TOKENIZER_DEPS'] = PYDEPS
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    env['WELQ_GEMV_BUILD_DIR'] = str(WORK / 'extbuild_gemv137')
    env['WELQ_Q4_DECODE_BUILD'] = str(WORK / 'extbuild_qwen4_decode137')
    if extra:
        env.update(extra)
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
        out.append(dict(idx=i, item_id=it['id'], domain=it['domain'],
                        category=CAT[it['domain']], prompt=ids[:tp],
                        prompt_tokens=tp))
    return out


CODE_EDIT_PROMPTS = [
    ('code_edit_python', "Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim with no commentary and no markdown fences.\n\ndef load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n    return cfg\n\ndef save_config(path, cfg):\n    with open(path, 'w') as f:\n        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\nDEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\ndef merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n"),
    ('code_edit_js', 'Edit the file below by changing ONLY the debounce delay from ms to ms * 2. Output the complete edited file verbatim with no commentary and no markdown fences.\n\nfunction debounce(fn, ms) {\n  let timer = null;\n  return function (...args) {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn.apply(this, args), ms);\n  };\n}\n\nfunction throttle(fn, ms) {\n  let last = 0;\n  return function (...args) {\n    const now = Date.now();\n    if (now - last >= ms) {\n      last = now;\n      return fn.apply(this, args);\n    }\n  };\n}\n'),
    ('code_edit_rust', 'Edit the file below by adding a new function named square(n: u64) -> u64 { n * n } at the end. Output the complete edited file verbatim with no commentary and no markdown fences.\n\nfn factorial(n: u64) -> u64 {\n    let mut acc = 1u64;\n    for i in 2..=n {\n        acc *= i;\n    }\n    acc\n}\n\nfn fibonacci(n: u64) -> u64 {\n    let mut a = 0u64;\n    let mut b = 1u64;\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n'),
    ('code_edit_diff', "Edit the diff below by changing ONLY the added retries value from 5 to 7. Output the complete edited diff verbatim with no commentary and no markdown fences.\n\n--- a/config.py\n+++ b/config.py\n@@ -1,8 +1,8 @@\nDEFAULTS = {\n-    'retries': 3,\n+    'retries': 5,\n     'timeout': 30,\n     'backoff': 2,\n     'verbose': False,\n     'max_workers': 4,\n     'queue_size': 32,\n}\n"),
]


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def make_ctx(tok, text, ctx):
    p = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    filler = [int(x) for x in tok.encode("The quick brown fox jumps over the lazy dog while noting technical details. ", add_special_tokens=False)]
    need = max(0, ctx - len(p))
    f = []
    while len(f) < need:
        f.extend(filler)
    return (f[:need] + p)[-ctx:]
