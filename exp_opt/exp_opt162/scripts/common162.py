"""Shared paths/constants/helpers for exp162 (prose-anchored cal v2 + 3-tier rebuild)."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, re, shutil, collections
import numpy as np
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt162'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
EXP159 = ROOT / 'exp_opt/exp_opt159'
EXP159_WORK = EXP159 / 'work'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
SRC = WORK / 'src_shards'
SRC_ROOT = WORK / 'src_root'
META_SRC = WORK / 'meta_src'
EVAL = WORK / 'eval_suite'
WT2 = WORK / 'wt2'
CAL = WORK / 'cal_clean_nemochonk_v2'
CAL_NPZ = CAL / 'cal_clean_nemochonk_v2.npz'
CAL_MANIFEST = CAL / 'manifest162.json'
LEAK_AUDIT = RES / 'cal_leakage_audit162.json'
LEAK_INDEX = EVAL / 'leak_index162.json'
TEACHER = WORK / 'teacher_hidden'
HESS = WORK / 'hessians'
TMP = WORK / 'tmp'
CKPT_ROOT = WORK / 'ckpt'
CKPT = {t: CKPT_ROOT / f'welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '7.30')
os.environ.setdefault('WELQ_ATTN_SPLITS', '8')
os.environ.setdefault('WELQ_PF_BATCH_RATIO', '0.8')
os.environ.setdefault('WELQ_PF_DENSE8_PAIR', '0')
os.environ.setdefault('WELQ_VER_GRIDN', '8')
os.environ.setdefault('WELQ_DYN_T1_BUDGET_GIB', '14.58')
os.environ.setdefault('WELQ_DYN_T1_MAX_PROMPT', '512')
TIERS = ('2.50', '2.80', '3.00')
TAG = {'2.50': '250', '2.80': '280', '3.00': '300'}
TAGS = ('250', '280', '300')
TAG_TIER = {'250': '2.50', '280': '2.80', '300': '3.00'}
FROZEN146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
MIA11 = ROOT / 'welq/eval/data/mia11_full.jsonl'
MIA11_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
SRC_REPO = 'mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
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
FINEWEB_REVISION = None  # resolved and recorded by step0_cal162.py
WT2_REPO = 'Salesforce/wikitext'
WT2_CONFIG = 'wikitext-2-raw-v1'
WT2_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
# cal_clean_nemochonk_v2 layout: 307,200 total tokens = 125 chat windows + 25 prose windows.
CHAT_WIN_PER_SOURCE = 25
CHAT_H_WIN_PER_SOURCE = 24
PROSE_WIN = 25
PROSE_H_WIN = 22
WINDOW_LEN = 2048
TOTAL_TOKENS = (len(SOURCES) * CHAT_WIN_PER_SOURCE + PROSE_WIN) * WINDOW_LEN
H_WINDOWS = len(SOURCES) * CHAT_H_WIN_PER_SOURCE + PROSE_H_WIN
H_TOKENS = H_WINDOWS * WINDOW_LEN
CHAT_TOKENS = len(SOURCES) * CHAT_WIN_PER_SOURCE * WINDOW_LEN
PROSE_TOKENS = PROSE_WIN * WINDOW_LEN
# Guard splits: 5 chat + 5 prose sequences each; disjoint from H and from each other.
STAGE3_TR_SEG = 512
STAGE3_VA_SEG = 256
# Backwards-compatible aliases used by scripts adapted from exp159.
WIN_PER_SOURCE = CHAT_WIN_PER_SOURCE
H_WIN_PER_SOURCE = CHAT_H_WIN_PER_SOURCE
TRAIN_WIN = 24
VAL_WIN = 24
NSEQ = len(SOURCES) * CHAT_WIN_PER_SOURCE
BUILD_WIN_PER_SOURCE = CHAT_H_WIN_PER_SOURCE
SENS_WIN_PER_SOURCE = CHAT_H_WIN_PER_SOURCE
BUILD_WIN_PER_BUCKET = CHAT_H_WIN_PER_SOURCE
SENS_WIN_PER_BUCKET = CHAT_H_WIN_PER_SOURCE
# Locked byte ceilings and model geometry (unchanged from exp156/159).
HFHUB = ROOT / 'hf_cache' / 'hub'
CEIL = {'2.50': 31_002_202_991, '2.80': 34_383_875_730, '3.00': 36_839_048_866}
CEILING_SLACK_MAX = 2_000_000
EMBED_BYTES = 262144 * 3072 * 2
LM_HEAD_BYTES = 262144 * (3072 + 2)
FINAL_BYTES = 6150
DENSE8_LAYER_BYTES = 3_317_835_776
RAW_LAYER_BYTES = 143_854_008
FIXED_NONLAYER = EMBED_BYTES + FINAL_BYTES + LM_HEAD_BYTES
FIXED_TOTAL_BYTES = FIXED_NONLAYER + RAW_LAYER_BYTES + DENSE8_LAYER_BYTES
TIER_RATES = {
    '2.50': (2.0, 2.5, 3.0),
    '2.80': (2.0, 2.5, 3.0, 3.5),
    '3.00': (2.0, 2.5, 3.0, 3.5, 4.0),
}
ALL_RATES = (2.0, 2.5, 3.0, 3.5, 4.0)
WELQ_BYTES = {r: int(4096 * 768 * r // 8 + (4096 + 768) * 2 + 4) for r in ALL_RATES}
EXPERT_UNIT = 196608
N_LAYERS = 40
HIDDEN = 3072
VOCAB = 262144
N_EXPERTS = 512
N_MOE_LAYERS = 28
EXPERT_MATRICES = N_MOE_LAYERS * N_EXPERTS * 2
NOISE = {2.0: 0.0717, 2.5: 0.0366, 3.0: 0.0187, 3.5: 0.00943, 4.0: 0.00473}
for _d in (RES, WORK, SRC, SRC_ROOT, META_SRC, EVAL, WT2, CAL, TEACHER, HESS, TMP, CKPT_ROOT):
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


def load_tok(path=None):
    from transformers import AutoTokenizer
    p = str(path or SRC_ROOT)
    tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True, local_files_only=True)
    tpl = Path(p) / 'chat_template.jinja'
    if tpl.exists():
        tok.chat_template = tpl.read_text()
    return tok


def render_nemochonk(tok, messages, add_generation_prompt=False,
                     reasoning_effort='high', extra_tools=None):
    from welq.chat.nemochonk_v15 import render_nemochonk_text
    text, _norm = render_nemochonk_text(
        tok, messages, add_generation_prompt=add_generation_prompt,
        reasoning_effort=reasoning_effort, extra_tools=extra_tools)
    return text


def encode_conversation(tok, messages, add_generation_prompt=False,
                        reasoning_effort='high', extra_tools=None):
    from welq.chat.nemochonk_v15 import encode_nemochonk_conversation
    return encode_nemochonk_conversation(
        tok, messages, add_generation_prompt=add_generation_prompt,
        reasoning_effort=reasoning_effort, extra_tools=extra_tools)


def load_eval():
    man = json.load(open(EVAL / 'manifest159.json'))
    convs = [json.loads(l) for l in open(EVAL / 'eval_nemochonk_11domain.jsonl') if l.strip()]
    return man, convs


def load_wt2():
    man = json.load(open(WT2 / 'manifest159.json'))
    z = np.load(WT2 / 'wt2_slice.npz')
    return man, z


def load_cal_v2():
    z = np.load(CAL_NPZ)
    return dict(chat=z['chat'].astype(np.int32),
                prose=z['prose'].astype(np.int32),
                guard_chat_tr=z['guard_chat_tr'].astype(np.int32),
                guard_chat_va=z['guard_chat_va'].astype(np.int32),
                guard_prose_tr=z['guard_prose_tr'].astype(np.int32),
                guard_prose_va=z['guard_prose_va'].astype(np.int32))


def load_cal_h():
    """Flat H windows [142,2048] ordered 120 chat (5x24) then 22 prose."""
    d = load_cal_v2()
    hc = d['chat'][:, :CHAT_H_WIN_PER_SOURCE, :].reshape(-1, WINDOW_LEN)
    hp = d['prose'][:PROSE_H_WIN, :]
    out = np.concatenate([hc, hp], axis=0)
    assert out.shape == (H_WINDOWS, WINDOW_LEN), out.shape
    return out


def load_cal_guard():
    d = load_cal_v2()
    return (d['guard_chat_tr'], d['guard_chat_va'],
            d['guard_prose_tr'], d['guard_prose_va'])


def load_cal():
    """Compatibility shape: return chat+prose windows flattened into one array."""
    d = load_cal_v2()
    return np.concatenate([d['chat'].reshape(-1, WINDOW_LEN), d['prose']], axis=0)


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
    infos = load_v146_info()
    raw = [int(x['raw_bytes']) for x in infos]
    dense = [int(x['dense_bytes']) for x in infos]
    exp = [int(x['expert_bytes']) for x in infos]
    return infos, raw, dense, exp


def tier_unit_budget(tier):
    infos, raw, dense, exp = v146_layer_byte_fixed()
    assert sum(raw) == RAW_LAYER_BYTES, sum(raw)
    fixed = FIXED_NONLAYER + RAW_LAYER_BYTES + DENSE8_LAYER_BYTES
    assert fixed == FIXED_TOTAL_BYTES
    base_rate = 2.0
    assert TIER_RATES[tier][0] == base_rate
    base_expert = EXPERT_MATRICES * WELQ_BYTES[base_rate]
    avail = int(CEIL[tier]) - fixed - base_expert
    units = avail // EXPERT_UNIT
    assert units >= 0
    used = base_expert + units * EXPERT_UNIT
    total = fixed + used
    return dict(tier=tier, ceiling=int(CEIL[tier]), fixed_nonlayer=int(FIXED_NONLAYER),
                raw_layer_bytes=RAW_LAYER_BYTES, dense_layer_bytes=DENSE8_LAYER_BYTES,
                fixed_layer_bytes=RAW_LAYER_BYTES + DENSE8_LAYER_BYTES,
                fixed_total_bytes=int(fixed),
                base_rate=base_rate, base_expert_bytes=int(base_expert),
                extra_units=int(units), used_expert_bytes=int(used), total_text_bytes=int(total),
                slack_bytes=int(CEIL[tier]) - int(total), raw=raw, dense=dense, exp_v146=exp)


# --- Stage 3 candidate serialization (safetensors, zero pickle) -------------
def save_candidates_safetensors(path, cand):
    from safetensors.torch import save_file
    path = Path(path); meta = {'tier': cand.get('tier'), 'layers': {}}
    tensors = {}; idx = 0
    for Ls, cl in sorted(cand['layers'].items(), key=lambda x: int(x[0])):
        lm = {'dense': {}, 'exp': {}, 'mse_before': cl.get('mse_before'),
              'mse_after': cl.get('mse_after'), 'blocks_changed': cl.get('blocks_changed'),
              'matrices_tuned': cl.get('matrices_tuned')}
        for rel, upd in sorted(cl.get('dense', {}).items()):
            key = f't{idx:05d}'; idx += 1
            tensors[key] = upd['tensor'].contiguous().cpu()
            lm['dense'][rel] = {'field': upd['field'], 'key': key}
        for d, br in sorted(cl.get('exp', {}).items()):
            lm['exp'][d] = {}
            for rs, arr in sorted(br.items()):
                key = f't{idx:05d}'; idx += 1
                tensors[key] = arr.contiguous().cpu()
                lm['exp'][d][rs] = {'key': key}
        meta['layers'][str(Ls)] = lm
    save_file(tensors, str(path), metadata={'format': 'exp162_stage3_candidates'})
    mp = path.with_suffix('.json')
    mp.write_text(json.dumps(meta, sort_keys=True))
    return path, mp


def load_candidates_safetensors(path):
    from safetensors import safe_open
    path = Path(path); mp = path.with_suffix('.json')
    meta = json.loads(mp.read_text())
    cand = {'tier': meta.get('tier'), 'layers': {}}
    with safe_open(str(path), framework='pt', device='cpu') as f:
        for Ls, lm in sorted(meta['layers'].items(), key=lambda x: int(x[0])):
            cl = {'dense': {}, 'exp': {}, 'mse_before': lm.get('mse_before'),
                  'mse_after': lm.get('mse_after'), 'blocks_changed': lm.get('blocks_changed'),
                  'matrices_tuned': lm.get('matrices_tuned')}
            for rel, upd in lm.get('dense', {}).items():
                cl['dense'][rel] = {'field': upd['field'], 'tensor': f.get_tensor(upd['key']).clone()}
            for d, br in lm.get('exp', {}).items():
                cl['exp'][d] = {rs: f.get_tensor(upd['key']).clone() for rs, upd in br.items()}
            cand['layers'][int(Ls)] = cl
    return cand
