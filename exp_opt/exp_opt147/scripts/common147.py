"""Shared paths/helpers for exp147 (Phase 15A DSpine2 INT8 + GPU-mirror tiered KV + prefill speed)."""
from __future__ import annotations
import os, json, time, hashlib, math, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt147'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
CKPT146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DSPINE_REF = ROOT / 'exp_opt/exp_opt145/work/ref_dspine'
DSPINE_4BPW = ROOT / 'exp_opt/exp_opt145/work/welq_dspine2_draft_v145'
DSPINE_BF16 = WORK / 'dspine2_bf16'
DSPINE_INT8 = WORK / 'dspine2_welq_int8'
SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
PYDEPS = ROOT / 'exp_opt/exp_opt115/work/pydeps'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
for d in (RES, WORK, SCRIPTS, DSPINE_INT8):
    d.mkdir(parents=True, exist_ok=True)


def append(path, rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(s + '\n')


def sha256_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def peak_rss_gib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 4)


def run_env(extra=None):
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['MALLOC_ARENA_MAX'] = '1'
    env['WELQ_TOKENIZER_DEPS'] = str(PYDEPS)
    # Force fresh exp147 extension builds in .welq_build (never exp145 work builds).
    for k in ('WELQ_Q4_DECODE_BUILD', 'WELQ_TIERED_BUILD', 'WELQ_GEMV_BUILD_DIR',
              'WELQ_DSPINE2_INT8_BUILD'):
        env.pop(k, None)
    if extra:
        env.update(extra)
    return env


CAT = {
    'Code Generation': 'Code Gen', 'Code Editing': 'Code-Edit/Diff',
    'Agentic Coding': 'Code-Edit/Diff', 'Tools (Parallel)': 'Tools/JSON',
    'Tools (Single)': 'Tools/JSON', 'Tools (Multi-Step)': 'Tools/JSON',
    'Tools (No-Call)': 'Tools/JSON', 'Mathematics': 'Math/Reasoning',
    'General Chat': 'General Chat', 'Multi-Turn Chat': 'General Chat',
    'Short Chat': 'General Chat',
}


def load_24_prompts():
    d = json.load(open(SMOKE)); items = d['items']
    assert len(items) == 24, len(items)
    out = []
    for i, it in enumerate(items):
        ids = [int(x) for x in it['ids']]; tp = int(it['tpos'][0])
        out.append(dict(idx=i, item_id=it['id'], domain=it['domain'],
                        category=CAT.get(it['domain'], it['domain']),
                        prompt=ids[:tp], prompt_tokens=tp))
    return out


CODE_EDIT_PROMPTS = [
    ('code_edit_python', "Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim with no commentary and no markdown fences.\n\ndef load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n    return cfg\n\ndef save_config(path, cfg):\n    with open(path, 'w') as f:\n        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\nDEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\ndef merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n"),
    ('code_edit_js', 'Edit the file below by changing ONLY the debounce delay from ms to ms * 2. Output the complete edited file verbatim with no commentary and no markdown fences.\n\nfunction debounce(fn, ms) {\n  let timer = null;\n  return function (...args) {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn.apply(this, args), ms);\n  };\n}\n\nfunction throttle(fn, ms) {\n  let last = 0;\n  return function (...args) {\n    const now = Date.now();\n    if (now - last >= ms) {\n      last = now;\n      return fn.apply(this, args);\n    }\n  };\n}\n'),
    ('code_edit_rust', 'Edit the file below by adding a new function named square(n: u64) -> u64 { n * n } at the end. Output the complete edited file verbatim with no commentary and no markdown fences.\n\nfn factorial(n: u64) -> u64 {\n    let mut acc = 1u64;\n    for i in 2..=n {\n        acc *= i;\n    }\n    acc\n}\n\nfn fibonacci(n: u64) -> u64 {\n    let mut a = 0u64;\n    let mut b = 1u64;\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n'),
    ('code_edit_diff', "Edit the diff below by changing ONLY the added retries value from 5 to 7. Output the complete edited diff verbatim with no commentary and no markdown fences.\n\n--- a/config.py\n+++ b/config.py\n@@ -1,8 +1,8 @@\nDEFAULTS = {\n-    'retries': 3,\n+    'retries': 5,\n     'timeout': 30,\n     'backoff': 2,\n     'verbose': False,\n     'max_workers': 4,\n     'queue_size': 32,\n}\n"),
]


def make_ctx(tok, text, ctx):
    p = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    filler = [int(x) for x in tok.encode("The quick brown fox jumps over the lazy dog while noting technical details. ", add_special_tokens=False)]
    need = max(0, ctx - len(p))
    f = []
    while len(f) < need:
        f.extend(filler)
    return (f[:need] + p)[-ctx:]


def load_tok():
    import sys
    if str(PYDEPS) not in sys.path:
        sys.path.insert(0, str(PYDEPS))
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_engine import resolve_model_dir
    return load_qwen4_tokenizer(resolve_model_dir(None))
