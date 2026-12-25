"""Shared paths/helpers for exp150 (Phase 16B add-only Muse-Glimmer multi-BPW ultra tiers)."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, re, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt150'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
META = WORK / 'meta'
TOKDIR = ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'
EVAL = WORK / 'eval_suite'
CAL = WORK / 'cal' / 'cal_sc_muse'
CAL_NPZ = CAL / 'cal_sc_muse.npz'
CAL_MANIFEST = CAL / 'cal_sc_manifest150.json'
TEACHER = WORK / 'teacher_logprobs'
HFHUB = ROOT / 'hf_cache' / 'hub'
BF16_REPO = 'meta-models/Muse-Glimmer-1.5-30B'
HONK20_REPO = 'Honkware/Muse-Glimmer-1.5-30B-exl3-SC-2.0bpw'
HONK25_REPO = 'Honkware/Muse-Glimmer-1.5-30B-exl3-SC-2.5bpw'
HONK30_REPO = 'Honkware/Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw'
BF16_SNAP = HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B' / 'snapshots'
HONK20_SNAP = HFHUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-SC-2.0bpw' / 'snapshots'
HONK25_SNAP = HFHUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-SC-2.5bpw' / 'snapshots'
HONK30_SNAP = HFHUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw' / 'snapshots'
FROZEN138 = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
ASSIST = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'
EVAL138 = ROOT / 'exp_opt/exp_opt138/work/eval_suite'
CAL138 = ROOT / 'exp_opt/exp_opt138/work/cal_bal_muse/cal_bal_muse.npz'
WT2_PARQUET = ROOT / 'exp_opt/exp_opt146/work/wt2/wikitext-2-raw-v1_test.parquet'
VBUILD = WORK / 'extbuild_viterbi150'
MUSE_BUILD = WORK / 'extbuild_muse150'
MR_BUILD = ROOT / 'exp_opt/exp_opt138/work/extbuild_muse_mr138'
GEMV_BUILD = ROOT / 'exp_opt/exp_opt148/work/gemv_build142'
WMMA_BUILD = ROOT / 'exp_opt/exp_opt148/work/wmma_build'
WH = WORK / 'wmma_build150'
CKPT_20 = WORK / 'ckpt' / 'welq_muse_glimmer_30b_2.0bpw'
CKPT_225 = WORK / 'ckpt' / 'welq_muse_glimmer_30b_2.25bpw'
CKPT_30 = WORK / 'ckpt' / 'welq_muse_glimmer_30b_3.0bpw'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
for d in (RES, WORK, META, EVAL, CAL, CAL.parent, TEACHER.parent, WH):
    d.mkdir(parents=True, exist_ok=True)

# Exact Honkware safetensors header tensor byte buckets (locked step0_meta150)
HONK = {
    '20': dict(text_layers=6_553_446_016, text_norm=13_312, lm_head=673_046_276,
               embed_tokens=2_689_662_976, vision=1_450_427_580,
               text_all_excl_vision=9_916_168_580, total=11_366_596_160),
    '25': dict(text_layers=7_879_534_208, text_norm=13_312, lm_head=1_009_360_644,
               embed_tokens=2_689_662_976, vision=1_450_427_580,
               text_all_excl_vision=11_578_571_140, total=13_028_998_720),
    '30': dict(text_layers=9_563_235_968, text_norm=13_312, lm_head=841_203_460,
               embed_tokens=2_689_662_976, vision=1_450_427_580,
               text_all_excl_vision=13_094_115_716, total=14_544_543_296),
}
FROZEN138_TEXT_BYTES = 11_577_705_728
TEXT_CEIL_20 = HONK['20']['text_all_excl_vision']
TEXT_CEIL_25 = HONK['25']['text_all_excl_vision']
# exact arithmetic midpoints: Honkware 2.0 vs Honkware 2.5 / vs frozen WELQ 2.5
TEXT_CEIL_225_HONK = (TEXT_CEIL_20 + TEXT_CEIL_25) // 2
TEXT_CEIL_225_FROZEN = (TEXT_CEIL_20 + FROZEN138_TEXT_BYTES) // 2
TEXT_CEIL_225 = TEXT_CEIL_225_FROZEN  # stricter; also <= Honkware midpoint
TEXT_CEIL_30 = HONK['30']['text_all_excl_vision']
EMBED_BYTES = 2_689_662_976
FINAL_NORM_BYTES = 13_312
LAYER_NORM_BYTES = 208 * 6656 * 2  # 2,768,896

BUCKETS = ['B1_code_diffs', 'B2_math_reasoning', 'B3_tools_json', 'B4_multiturn_chat']
WINDOW_LEN = 2048
WIN_PER_BUCKET = 48
ONPOL_PER_BUCKET = 42
ANCHOR_PER_BUCKET = 6
BUCKET_TARGET = WIN_PER_BUCKET * WINDOW_LEN
TOTAL_TARGET = BUCKET_TARGET * 4
ONPOL_TOKENS = ONPOL_PER_BUCKET * WINDOW_LEN * 4
ANCHOR_TOKENS = ANCHOR_PER_BUCKET * WINDOW_LEN * 4

RATES = (2.0, 2.5, 3.0, 4.0)  # integer rates natively supported by K=0 and MR kernels (zero fallback)
RATE_CODEC = {2.0: (4, 0, 10, 128), 2.5: (5, 0, 9, 1024), 3.0: (6, 0, 8, 1024), 4.0: (8, 0, 8, 1024)}
GAMMA_P4 = (0.45, 0.20, 0.08, 0.03)
MULT = 1.08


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


def append(path, rec):
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def find_snap(root: Path):
    if not root.exists():
        return None
    snaps = sorted(p for p in root.iterdir() if p.is_dir())
    return snaps[-1] if snaps else None


def load_tok(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or TOKDIR))


def render_muse(tok, messages, **kw):
    kw.setdefault('current_date', '2026-12-20')
    kw.setdefault('add_generation_prompt', False)
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def norm_text(s):
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def char64_set(s):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def matrix_bytes(M, N, r):
    v = int(M) * int(N) * float(r) / 8.0
    assert abs(v - round(v)) < 1e-6, (M, N, r, v)
    return int(round(v)) + 2 * (int(M) + int(N)) + 4
