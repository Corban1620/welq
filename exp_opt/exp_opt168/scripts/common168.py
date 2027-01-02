"""Shared paths/constants/helpers for exp168 (Sage-A1.5 qwen3_5_moe)."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, re, shutil, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
import numpy as np

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt168'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
SRC = WORK / 'src'
SRC_ROOT = WORK / 'src_root'
EVAL = WORK / 'eval_suite'
WT2 = WORK / 'wt2'
CAL = WORK / 'cal_clean_sage_a15'
CAL_NPZ = CAL / 'cal_clean_sage_a15.npz'
CAL_MANIFEST = CAL / 'manifest168.json'
LEAK_AUDIT = RES / 'cal_leakage_audit168.json'
LEAK_INDEX = EVAL / 'leak_index168.json'
TEACHER = WORK / 'teacher_hidden'
HESS = WORK / 'hessians'
TMP = WORK / 'tmp'
CKPT_ROOT = WORK / 'ckpt'
CKPT = {'2.25': CKPT_ROOT / 'welq_sage_a15_35b_2.25bpw',
        '3.00': CKPT_ROOT / 'welq_sage_a15_35b_3.00bpw'}
TAG_TIER = {'225': '2.25', '300': '3.00'}
TIERS = ('2.25', '3.00')
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
MIA11 = ROOT / 'welq/eval/data/mia11_full.jsonl'
MIA11_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
# geometry
N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
MOE_INTER = 512
SHARED_INTER = 512
VOCAB = 248320
EOS = 248044
IMAGE_TOKEN_ID = 248056
VISION_START_ID = 248053
VISION_END_ID = 248054
N_LINEAR = 30
N_FULL = 10
N_VISION = 27
MT_RATE = 4.0
Q2K_BYTES = 13_247_184_128
Q3KS_BYTES = 15_547_036_928
LIVE_BYTES = 15_615_415_552  # IQ3_S available reference GGUF
# Qwen4-compatible WELQ expert byte units (same expert geometry 3*512*2048)
BASE_RATE = 2.0
UNIT_BYTES = 98_304
RATE_BYTES = {2.0: 797704, 2.25: 896008, 2.5: 994312, 2.75: 1092616,
              3.0: 1190920, 3.5: 1387528, 4.0: 1584136}
RATE_CODEC = {2.0: (4, 0, 10, 128), 2.25: (4, 5, 10, 1024), 2.5: (5, 0, 9, 1024),
              2.75: (5, 6, 10, 1024), 3.0: (6, 0, 8, 1024), 3.5: (7, 0, 8, 1024),
              4.0: (8, 0, 8, 1024)}
ALL_RATES = (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0)
# calibration layout: 150 windows x 2048 = 307,200 tokens (5 chat sources x 25 + 25 prose)
WINDOW_LEN = 2048
SOURCES = ['UltraChat-200k', 'Glaive', 'self-oss', 'GSM8K', 'SWE-Lite']
SOURCE_REVISIONS = {
    'UltraChat-200k': ('HuggingFaceH4/ultrachat_200k', None, 'train_sft', '8049631c405ae6576f93f445c6b8166f76f5505a'),
    'Glaive': ('glaiveai/glaive-function-calling-v2', None, 'train', 'e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac'),
    'self-oss': ('bigcode/self-oss-instruct-sc2-exec-filter-50k', None, 'train', '356bb069eee815daa6e23e9a282eeefe1490ad44'),
    'GSM8K': ('openai/gsm8k', 'main', 'train', '740312add88f781978c0658806c59bc2815b9866'),
    'SWE-Lite': ('princeton-nlp/SWE-bench_Lite', None, 'test', '6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2'),
}
FINEWEB_REPO = 'HuggingFaceFW/fineweb-edu'
FINEWEB_NAME = 'sample-10BT'
FINEWEB_SPLIT = 'train'
FINEWEB_REVISION = '87f09149b68f17d38f9c2471e5d0b0ef5f7f8f0d'  # resolved in step0_cal
WT2_REPO = 'Salesforce/wikitext'
WT2_CONFIG = 'wikitext-2-raw-v1'
WT2_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
CHAT_WIN_PER_SOURCE = 25
CHAT_H_WIN_PER_SOURCE = 24
PROSE_WIN = 25
PROSE_H_WIN = 22
TOTAL_TOKENS = (len(SOURCES) * CHAT_WIN_PER_SOURCE + PROSE_WIN) * WINDOW_LEN
H_WINDOWS = len(SOURCES) * CHAT_H_WIN_PER_SOURCE + PROSE_H_WIN
H_TOKENS = H_WINDOWS * WINDOW_LEN
STAGE3_TR_SEG = 512
STAGE3_VA_SEG = 256
# byte ceilings to lock after metadata audit (strictly below GGUF Q2_K/Q3_K_S)
CEIL = {'2.25': None, '3.00': None}
for _d in (RES, WORK, SRC, SRC_ROOT, EVAL, WT2, CAL, TEACHER, HESS, TMP, CKPT_ROOT):
    _d.mkdir(parents=True, exist_ok=True)


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    with open(path, 'a') as f: f.write(line + '\n')


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(path, chunk=32 * 2**20):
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


def dir_bytes(p):
    p = Path(p)
    if not p.exists(): return 0
    if p.is_file(): return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())


def norm_text(s):
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def char64_set(s):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def load_tok(model_dir=None):
    from welq.chat.sage_a15 import load_sage_tokenizer
    return load_sage_tokenizer(model_dir or SRC)


def render_sage(tok, messages, add_generation_prompt=False, tools=None,
                enable_thinking=True, preserve_thinking=False, verification=False):
    from welq.chat.sage_a15 import render_sage_text
    return render_sage_text(tok, messages, add_generation_prompt=add_generation_prompt,
                            tools=tools, enable_thinking=enable_thinking,
                            preserve_thinking=preserve_thinking, verification=verification)


def encode_sage_text(tok, text):
    from welq.chat.sage_a15 import encode_sage_text
    return encode_sage_text(tok, text)


def encode_sage_conversation(tok, messages, **kwargs):
    from welq.chat.sage_a15 import encode_sage_conversation
    return encode_sage_conversation(tok, messages, **kwargs)


def convert_legacy_messages(messages, extra_tools=None):
    """Convert legacy Mia-11/Glaive messages to Sage OpenAI message + tools form."""
    from welq.chat.nemochonk_v15 import (parse_tool_schemas, parse_legacy_function_calls,
                                         parse_function_responses, _normalize_tool_calls)
    tools = []
    for t in extra_tools or []:
        if isinstance(t, dict) and 'function' in t:
            tools.append(t)
        elif isinstance(t, dict) and isinstance(t.get('name'), str):
            tools.append({'type': 'function', 'function': {
                'name': t['name'], 'description': t.get('description', ''),
                'parameters': t.get('parameters', {})}})
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get('role', 'user'))
        content = m.get('content')
        if role == 'system':
            cleaned, found = parse_tool_schemas('' if content is None else str(content))
            tools.extend(found)
            cleaned = cleaned.strip()
            if cleaned:
                out.append({'role': 'system', 'content': cleaned})
            continue
        if role == 'assistant':
            text = '' if content is None else str(content)
            text_part, legacy_calls = parse_legacy_function_calls(text)
            calls = _normalize_tool_calls(m.get('tool_calls') or []) or legacy_calls
            d = {'role': 'assistant', 'content': text_part if calls else text}
            if m.get('reasoning_content'):
                d['reasoning_content'] = str(m['reasoning_content'])
            if calls:
                d['tool_calls'] = calls
            out.append(d)
            continue
        if role == 'tool':
            out.append({'role': 'tool', 'content': '' if content is None else str(content)})
            continue
        # user or other: split legacy FUNCTION RESPONSE blocks into tool messages
        text = '' if content is None else str(content)
        resp = parse_function_responses(text) if role == 'user' else None
        if resp is not None:
            for r in resp:
                out.append({'role': 'tool', 'content': r})
        else:
            out.append({'role': role if role in ('user', 'system') else 'user', 'content': text})
    return out, tools


def welq_rate_bytes(rate):
    r = round(float(rate), 2)
    if r in RATE_BYTES:
        return RATE_BYTES[r]
    return 797704 + int(round((r - 2.0) / 0.25)) * UNIT_BYTES


def make_codecs(device=DEV, rates=ALL_RATES):
    from welq.quant.codec import Col256Codec
    bd = str(WORK / 'warehouse' / 'extbuild_viterbi168')
    Path(bd).mkdir(parents=True, exist_ok=True)
    out = {}
    for r in rates:
        L = RATE_CODEC[round(r, 2)][2]; nl = RATE_CODEC[round(r, 2)][3]
        out[round(r, 2)] = Col256Codec(r, L, n_lut=nl, device=device, build_dir=bd, tb_mode=2)
    return out
