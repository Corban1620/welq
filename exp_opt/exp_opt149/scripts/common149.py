"""Shared paths/constants/helpers for exp149 (Phase 16A multi-BPW Qwen4 ultra).

Add-only rebuild of Qwen4-35B-A3B 2.25 bpw and 3.0 bpw zero-pickle safetensors tiers.
Frozen v127/v128 and 14 protected assets are never modified.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, re, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt149'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
for p in (ROOT, ROOT / 'exp_opt/exp_opt115/work/pydeps', ROOT / 'exp_opt/exp_opt118/scripts',
          ROOT / 'exp_opt/exp_opt119/scripts', ROOT / 'exp_opt/exp_opt120/scripts',
          ROOT / 'exp_opt/exp_opt121/scripts', ROOT / 'exp_opt/exp_opt123/scripts',
          ROOT / 'exp_opt/exp_opt124/scripts', ROOT / 'exp_opt/exp_opt125/scripts',
          ROOT / 'exp_opt/exp_opt127/scripts', ROOT / 'exp_opt/exp_opt128/scripts',
          SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
for d in (RES, WORK, WORK / 'data', WORK / 'cal', WORK / 'teacher', WORK / 'ckpt',
          WORK / 'warehouse', WORK / 'mia_v3_meta'):
    d.mkdir(parents=True, exist_ok=True)

PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
MIA = ROOT / 'hf_cache/hub/models--Qwen4-35B-A3B-EXL3-v3-3.0bpw'
MIA_LOCAL = ROOT / 'exp_opt/exp_opt149/work/m220.0'  # unused placeholder
# local Qwen4 tokenizer files (same tokenizer.json sha acfb8b5f... as cal_bal_qwen4)
TOKDIR = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
EOS_MASK = (248044, 248046)

# frozen anchors / reusable assets
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
ENG_V2_FULL = ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin'
COMPACT_FULL_V2 = ROOT / 'exp_opt/exp_opt124/work/compact_full_v2'
COMPACT_SMOKE_V2 = ROOT / 'exp_opt/exp_opt124/work/compact_smoke_v2'
CAL_BAL = ROOT / 'exp_opt/exp_opt127/work/cal_bal_qwen4.pt'
TCACHE_FULL = ROOT / 'exp_opt/exp_opt118/work/tcache_qwen4_full'
Q4_INPUTS_FULL = ROOT / 'exp_opt/exp_opt118/work/qwen4_full_inputs.json'

# new exp149 artifacts
CAL_SC = WORK / 'cal' / 'cal_sc_qwen4.pt'
CAL_SC_NPZ = WORK / 'cal' / 'cal_sc_qwen4.npz'
CAL_SC_MANIFEST = WORK / 'cal' / 'cal_sc_manifest149.json'
NGRAM_SC_DIR = WORK / 'cal' / 'ngram_sc'
NGRAM_SC_BF16 = NGRAM_SC_DIR / 'table_bf16.npy'
NGRAM_SC_UNIQ = NGRAM_SC_DIR / 'uniq.npy'
NGRAM_SC_V2 = NGRAM_SC_DIR / 'table_v2.npy'
CKPT_225 = WORK / 'ckpt' / 'welq_qwen4_35b_2.25bpw_ultra'
CKPT_30 = WORK / 'ckpt' / 'welq_qwen4_35b_3.0bpw_ultra'
CKPT_225_PT = WORK / 'ckpt' / 'build_pt_225'
CKPT_30_PT = WORK / 'ckpt' / 'build_pt_30'
CKPT_225_SAFE = CKPT_225
CKPT_30_SAFE = CKPT_30
BD = WORK / 'warehouse' / 'extbuild_viterbi149'

WRAP_STEPS = 32
EXPERTS = 256
BASE_RATE = 2.0
UNIT_BYTES = 98_304  # 0.25 bpw on 3,145,728 expert params
RATE_BYTES = {2.0: 797704, 2.25: 896008, 2.5: 994312, 2.75: 1092616,
              3.0: 1190920, 3.5: 1387528, 4.0: 1584136}
RATE_CODEC = {2.0: (4, 0, 10, 128), 2.25: (4, 5, 10, 1024), 2.5: (5, 0, 9, 1024),
              2.75: (5, 6, 10, 1024), 3.0: (6, 0, 8, 1024), 3.5: (7, 0, 8, 1024),
              4.0: (8, 0, 8, 1024)}
ALL_RATES = (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0)
# tiers: rate floor and allowed upgrade ladder
TIER_SPECS = {
    '2.25': dict(label='welq_qwen4_35b_2.25bpw_ultra', floor=2.0,
                 ladder=(2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0),
                 caps={2.25: 16, 2.75: 16, 3.5: 16, 4.0: 8}),
    '3.0': dict(label='welq_qwen4_35b_3.0bpw_ultra', floor=3.0,
                ladder=(3.0, 3.5, 4.0), caps={3.5: 32, 4.0: 8}),
}
# byte ceilings (GPU text = layers + embed + fixed_text; lm_head tracked separately)
# 2.25: exact given EXCL-LM_HEAD ceiling 11,907,796,992; flat layer budget 272,056,832 x40.
EXCL_225 = 11_907_796_992
EMBED_BYTES = 1_017_118_720
FIXED_BYTES = 8_404_992
LM_BYTES = 381_916_160
LAYER_CEIL_225 = EXCL_225 - EMBED_BYTES - FIXED_BYTES          # 10,882,273,280
LAYER_BUDGET_225 = LAYER_CEIL_225 // 40                        # 272,056,832 flat
assert LAYER_BUDGET_225 * 40 == LAYER_CEIL_225
INCL_225 = EXCL_225 + LM_BYTES
# 3.0: Mia v3 3.0bpw GPU text excl lm_head (from safetensors headers) = 14,924,656,400
EXCL_30 = 14_924_656_400
LAYER_CEIL_30 = EXCL_30 - EMBED_BYTES - FIXED_BYTES            # 13,899,132,688
INCL_30 = EXCL_30 + LM_BYTES
MIA_TEXT_EXCL = EXCL_30
MIA_TEXT_INCL = EXCL_30 + 381_920_260
MIA_LM_BYTES = 381_920_260
ENG_CEIL = 10_560_240_920
V113_MD5 = '92dadb945c5f714ed405a3332179406d'
V95_MD5 = 'd61571d4b6bd044944ffb57624b7d65d'

# calibration geometry: 4 buckets x 48 windows x 2048 = 393,216 tokens
# on-policy = 42 windows/bucket (87.5%), anchors = 6 windows/bucket (12.5%)
BUCKETS = ['B1_code_diffs_agentic', 'B2_math_formal', 'B3_tools_json', 'B4_web_multiturn_chat']
WINDOW_LEN = 2048
WIN_PER_BUCKET = 48
ONPOL_PER_BUCKET = 42
ANCHOR_PER_BUCKET = 6
BUCKET_TARGET = WIN_PER_BUCKET * WINDOW_LEN          # 98,304
TOTAL_TARGET = BUCKET_TARGET * 4                     # 393,216
ONPOL_TOKENS = ONPOL_PER_BUCKET * WINDOW_LEN * 4     # 344,064
ANCHOR_TOKENS = ANCHOR_PER_BUCKET * WINDOW_LEN * 4   # 49,152

GAMMA_P2 = (0.35, 0.06)
GAMMA_P4 = (0.45, 0.20, 0.08, 0.03)
SPINE_GAMMAS = GAMMA_P2
SPINE_BPW = 4.0


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def append(path, rec):
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def log(msg, **kw):
    print('[149]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def bucket_rate_bytes(rate):
    r = round(float(rate), 2)
    if r in RATE_BYTES:
        return RATE_BYTES[r]
    units = int(round((r - 2.0) / 0.25))
    assert abs(2.0 + units * 0.25 - r) < 1e-9, r
    return 797704 + units * UNIT_BYTES


def rate_step_units(r0, r1):
    return int(round((round(float(r1), 2) - round(float(r0), 2)) / 0.25))


def make_codecs(device=DEV, rates=ALL_RATES):
    from welq.quant.codec import Col256Codec
    out = {}
    for r in rates:
        L = RATE_CODEC[round(r, 2)][2]
        nl = RATE_CODEC[round(r, 2)][3]
        out[round(r, 2)] = Col256Codec(r, L, n_lut=nl, device=device, build_dir=str(BD), tb_mode=2)
    return out


def make_spine_codec(device=DEV):
    from welq.quant.codec import Col256Codec
    return Col256Codec(4.0, 8, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2)


def expected_expert_bytes(rates):
    return int(sum(bucket_rate_bytes(r) for r in rates))


# zero-leakage helpers (strict; same method as exp127)
def norm_text(s):
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def char64_set(s):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def load_manifest_leak_index():
    man = json.load(open(ROOT / 'welq/eval/MANIFEST.json'))
    raw_mia = [json.loads(l) for l in open(ROOT / 'welq/eval/data/mia11_full.jsonl') if l.strip()]
    assert len(raw_mia) == 160
    prompt_hashes = set(man['prompt_hashes'].values())
    row_hashes = set()
    for src in man['sources'].values():
        for r in src.get('rows', []):
            row_hashes.add(r.get('sha256'))
    texts_norm = []
    for r in raw_mia:
        if isinstance(r.get('messages'), list):
            txt = '\n'.join(str(m.get('content', '')) for m in r['messages'])
        else:
            txt = json.dumps(r, sort_keys=True)
        texts_norm.append(norm_text(txt))
    char64 = set()
    for nt in texts_norm:
        char64 |= {nt[i:i + 64] for i in range(max(0, len(nt) - 63))}
    return dict(manifest=man, prompt_hashes=prompt_hashes, row_hashes=row_hashes,
                texts_norm=texts_norm, char64=char64)


def detect_leak(txt, idx):
    nt = norm_text(txt)
    if not nt:
        return True, 'empty'
    if sha(nt) in idx['prompt_hashes'] or sha(txt) in idx['prompt_hashes']:
        return True, 'prompt_hash'
    if len(nt) >= 64:
        for i in range(len(nt) - 63):
            if nt[i:i + 64] in idx['char64']:
                return True, 'char64_overlap'
    else:
        if nt in idx['char64']:
            return True, 'char64_short_overlap'
    for mnt in idx['texts_norm']:
        if nt in mnt or mnt in nt:
            return True, 'substring'
    return False, ''


def load_qwen4_tok():
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    return load_qwen4_tokenizer(TOKDIR)


def files_snapshot(d):
    out = {}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat()
            out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out
