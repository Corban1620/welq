"""Shared paths/helpers for exp141 (Phase 11C CASCADE 3 final quality + 128K NIAH closeout)."""
from __future__ import annotations
import os, json, time, hashlib, re, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt141'
EXP139 = ROOT / 'exp_opt/exp_opt139'
EXP140 = ROOT / 'exp_opt/exp_opt140'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
META = EXP139 / 'work' / 'meta'
TOKDIR = META / 'bf16'
CKPT = WORK / 'welq_nemotron_cascade3_30b_3.0bpw'
OLD139 = EXP139 / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'
OLD140 = EXP140 / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'
EVAL = EXP139 / 'work' / 'eval_suite'
TEACHER = EXP139 / 'work' / 'teacher_logprobs'
CAL = WORK / 'cal_bal_nemotron'
CAL139 = EXP139 / 'work' / 'cal_bal_nemotron'
CAL140 = EXP140 / 'work' / 'cal_bal_nemotron'
HFHUB = ROOT / 'hf_cache' / 'hub'
BF16_REPO = 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
BF16_SNAP = HFHUB / 'models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B' / 'snapshots'
HONK_SNAP = HFHUB / 'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-3.0bpw' / 'snapshots'
HONKSC_SNAP = HFHUB / 'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-3.0bpw-H5' / 'snapshots'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
for d in (RES, WORK, META, CAL):
    d.mkdir(parents=True, exist_ok=True)

def append(path, rec, quiet=False):
    s = json.dumps(rec, sort_keys=True)
    if not quiet:
        print(s[:2000] + ('...' if len(s) > 2000 else ''), flush=True)
    with open(path, 'a') as f: f.write(s + '\n')

def sha(s: str) -> str: return hashlib.sha256(s.encode('utf-8')).hexdigest()

def sha256_file(path, chunk=32*1024*1024):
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

def find_snap(root: Path):
    if not root.exists(): return None
    snaps = sorted(p for p in root.iterdir() if p.is_dir())
    return snaps[-1] if snaps else None

def load_tok(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or TOKDIR), trust_remote_code=True)

def config_dict(): return json.load(open(META / 'bf16/config.json'))
def layer_types():
    p = config_dict()['hybrid_override_pattern']; m={'M':'mamba','E':'moe','*':'attention','-':'mlp'}
    return [m[c] for c in p]

def render_nemotron(tok, messages, add_generation_prompt=False, **kw):
    kw.setdefault('add_generation_prompt', add_generation_prompt)
    return tok.apply_chat_template(messages, tokenize=False, **kw)

def norm_text(s: str) -> str:
    return re.sub(r'\s+', ' ', s.lower()).strip()

def char64_set(s: str):
    s = norm_text(s)
    return {s[i:i+64] for i in range(max(0, len(s)-63))}
