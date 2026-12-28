"""Shared paths/constants/helpers for exp157 (Phase 16D NemoChonk 2.50/2.80/3.00 tiers)."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, re, shutil, collections
import numpy as np
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt157'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
SRC = WORK / 'src_shards'
SRC_ROOT = WORK / 'src_root'
META_SRC = WORK / 'meta_src'
EVAL = WORK / 'eval_suite'
WT2 = WORK / 'wt2'
CAL = WORK / 'cal_sc_nemochonk'
CAL_NPZ = CAL / 'cal_sc_nemochonk.npz'
CAL_MANIFEST = CAL / 'manifest157.json'
TEACHER = WORK / 'teacher_hidden'
HESS = WORK / 'hessians'
TMP = WORK / 'tmp'
CKPT_ROOT = WORK / 'ckpt'
CKPT = {t: CKPT_ROOT / f'welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
TIERS = ('2.50', '2.80', '3.00')
TAG = {'2.50': '250', '2.80': '280', '3.00': '300'}
TAGS = ('250', '280', '300')
TAG_TIER = {'250': '2.50', '280': '2.80', '300': '3.00'}
FROZEN146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
EXP146_EVAL = ROOT / 'exp_opt/exp_opt146/work/eval_suite'
WT2_PARQUET = ROOT / 'exp_opt/exp_opt146/work/wt2/wikitext-2-raw-v1_test.parquet'
CAL146_NPZ = ROOT / 'exp_opt/exp_opt146/work/cal_nemochonk/cal_nemochonk.npz'
CAL146_MANIFEST = ROOT / 'exp_opt/exp_opt146/work/cal_nemochonk/manifest146.json'
MIA11 = ROOT / 'welq/eval/data/mia11_full.jsonl'
MIA11_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
SRC_REPO = 'mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
REPOS = {
    'sc260': ('turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3', 'sc_2.60bpw'),
    'sc312': ('turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3', 'sc_3.12bpw'),
    'ab302': ('abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw', 'main'),
}
HFHUB = ROOT / 'hf_cache' / 'hub'
# Exact locked text-only ceilings from task / exp156 locks
CEIL = {'2.50': 31_002_202_991, '2.80': 34_383_875_730, '3.00': 36_839_048_866}
CEILING_SLACK_MAX = 2_000_000
EMBED_BYTES = 262144 * 3072 * 2                    # 1,610,612,736
FINAL_BYTES = (3072 + 4) * 2                       # 6,152? actual v146 final 6150
LM_HEAD_BYTES = 262144 * (3072 * 6 // 8 + 2)       # 604,504,064
FIXED_NONLAYER = EMBED_BYTES + 6150 + LM_HEAD_BYTES  # 2,215,122,950
# Native routed rates allowed per tier
TIER_RATES = {
    '2.50': (2.0, 2.5, 3.0),
    '2.80': (2.5, 3.0, 3.5),
    '3.00': (2.5, 3.0, 3.5, 4.0),
}
ALL_RATES = (2.0, 2.5, 3.0, 3.5, 4.0)
# WELQ Col256 stored bytes per expert matrix at each rate
WELQ_BYTES = {r: int(4096 * 768 * r // 8 + (4096 + 768) * 2 + 4) for r in ALL_RATES}
EXPERT_UNIT = 196608
N_LAYERS = 40
HIDDEN = 3072
VOCAB = 262144
N_EXPERTS = 512
N_MOE_LAYERS = 28
EXPERT_MATRICES = N_MOE_LAYERS * N_EXPERTS * 2  # 28672 directions; 14336 expert pairs
# relative MSE noise curve (col256 measured / interpolated)
NOISE = {2.0: 0.0717, 2.5: 0.0366, 3.0: 0.0187, 3.5: 0.00943, 4.0: 0.00473}
# calibration 5 buckets x 38 x 2048 = 389,120 tokens; on-policy 33/38 = 86.84% (>=85%)
BUCKETS = ['B1_code_diffs', 'B2_tools_json', 'B3_math', 'B4_reasoning', 'B5_multiturn_chat']
WIN_PER_BUCKET = 38
WINDOW_LEN = 2048
ONPOL_PER_BUCKET = 33
ANCHOR_PER_BUCKET = 5
NSEQ = len(BUCKETS) * WIN_PER_BUCKET
CAL_TOKENS = NSEQ * WINDOW_LEN
ONPOL_TOKENS = len(BUCKETS) * ONPOL_PER_BUCKET * WINDOW_LEN
ANCHOR_TOKENS = len(BUCKETS) * ANCHOR_PER_BUCKET * WINDOW_LEN
BUILD_WIN_PER_BUCKET = 8      # 40 windows = 81,920 tokens shared Hessian/build pass
SENS_WIN_PER_BUCKET = 8
# stage3 disjoint windows
STAGE3_TRAIN_W = (32, 33)     # 2 per bucket
STAGE3_VAL_W = (34,)          # 1 per bucket
STAGE3_SEG_TR = 1024
STAGE3_SEG_VA = 256
for _d in (RES, WORK, SRC, SRC_ROOT, META_SRC, EVAL, WT2, CAL, TEACHER, HESS, TMP, CKPT_ROOT):
    _d.mkdir(parents=True, exist_ok=True)


def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    with open(path, 'a') as f: f.write(line + '\n')


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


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


def load_tok(path=None):
    from transformers import AutoTokenizer
    p = str(path or SRC_ROOT)
    tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True, local_files_only=True)
    tpl = Path(p) / 'chat_template.jinja'
    if tpl.exists():
        tok.chat_template = tpl.read_text()
    return tok


def render_nemochonk(tok, messages, add_generation_prompt=False):
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=add_generation_prompt)


def encode_conversation(tok, messages, add_generation_prompt=False):
    msgs = [{'role': m['role'], 'content': m['content']} for m in messages]
    text = render_nemochonk(tok, msgs, add_generation_prompt=add_generation_prompt)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc['input_ids']]
    offs = enc['offset_mapping']
    spans = []
    search = 0
    for m in msgs:
        c = m.get('content', '')
        if not isinstance(c, str): c = str(c)
        if not c: continue
        idx = text.find(c, search)
        if idx < 0: idx = text.find(c)
        if idx < 0: raise ValueError(f'content not found: {c[:60]!r}')
        end = idx + len(c)
        if m.get('role') == 'assistant' and not add_generation_prompt:
            spans.append((idx, end))
        search = end
    mask = [0] * len(ids)
    for i, (s, e) in enumerate(offs):
        if e <= s: continue
        for a, b in spans:
            if s >= a and s < b:
                mask[i] = 1; break
    if mask: mask[0] = 0
    tpos = [i for i, x in enumerate(mask) if x]
    ph = sha(json.dumps(msgs, sort_keys=True, ensure_ascii=False))
    return dict(ids=ids, mask=mask, tpos=tpos, prompt_sha256=ph,
                assistant_tokens=len(tpos), n_tokens=len(ids), text=text,
                text_sha256=sha(text), ids_sha256=sha(json.dumps(ids)))


def load_eval():
    man = json.load(open(EVAL / 'manifest157.json'))
    convs = [json.loads(l) for l in open(EVAL / 'eval_nemochonk_11domain.jsonl') if l.strip()]
    return man, convs


def load_wt2():
    man = json.load(open(WT2 / 'manifest157.json'))
    z = np.load(WT2 / 'wt2_slice.npz')
    return man, z


def load_cal():
    z = np.load(CAL_NPZ)
    return z['tokens'].astype(np.int32)  # [5,40,2048]


def welq_stored_bytes(M, N, bpw):
    return int(M * N * bpw // 8 + (M + N) * 2 + 4)


def load_v146_info():
    infos = []
    from safetensors import safe_open
    for L in range(N_LAYERS):
        p = FROZEN146 / f'layer_{L:02d}.safetensors'
        with safe_open(str(p), framework='pt', device='cpu') as f:
            md = dict(f.metadata() or {})
        infos.append(json.loads(md['info']))
    return infos


def v146_layer_byte_fixed():
    """Exact raw+dense byte totals from frozen v146 layer infos (protected spine)."""
    infos = load_v146_info()
    raw = [int(x['raw_bytes']) for x in infos]
    dense = [int(x['dense_bytes']) for x in infos]
    exp = [int(x['expert_bytes']) for x in infos]
    return infos, raw, dense, exp


def tier_unit_budget(tier):
    infos, raw, dense, exp = v146_layer_byte_fixed()
    fixed = int(EMBED_BYTES) + 6150 + int(LM_HEAD_BYTES) + sum(raw) + sum(dense)
    base_rate = TIER_RATES[tier][0]
    base_expert = EXPERT_MATRICES * WELQ_BYTES[base_rate]
    avail = int(CEIL[tier]) - fixed - base_expert
    units = avail // EXPERT_UNIT
    assert units >= 0
    used = base_expert + units * EXPERT_UNIT
    total = fixed + used
    return dict(tier=tier, ceiling=int(CEIL[tier]), fixed_nonlayer=int(EMBED_BYTES) + 6150 + int(LM_HEAD_BYTES),
                raw_layer_bytes=sum(raw), dense_layer_bytes=sum(dense), fixed_layer_bytes=sum(raw) + sum(dense),
                base_rate=base_rate, base_expert_bytes=int(base_expert),
                extra_units=int(units), used_expert_bytes=int(used), total_text_bytes=int(total),
                slack_bytes=int(CEIL[tier]) - int(total), raw=raw, dense=dense, exp_v146=exp)
