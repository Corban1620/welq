"""Shared paths/constants/helpers for exp151 (Phase 16C Cascade-3 2.0/2.25/2.5 ultra tiers)."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, re, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt151'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
META = ROOT / 'exp_opt/exp_opt139/work/meta'
TOKDIR = META / 'bf16'
EVAL = ROOT / 'exp_opt/exp_opt139/work/eval_suite'
TEACHER = ROOT / 'exp_opt/exp_opt139/work/teacher_logprobs'
CAL_SRC = ROOT / 'exp_opt/exp_opt141/work/cal_bal_nemotron/cal_sc512_nemotron.npz'
CAL = WORK / 'cal_sc_cascade3'
CAL_NPZ = CAL / 'cal_sc_cascade3.npz'
CAL_MANIFEST = CAL / 'manifest151.json'
HFHUB = ROOT / 'hf_cache/hub'
BF16_REPO = 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
HONK20_REPO = 'Honkware/Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-2.0bpw-H4'
HONK25_REPO = 'Honkware/Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-2.5bpw-H4'
BF16_SNAP = HFHUB / 'models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B' / 'snapshots'
HONK20_SNAP = HFHUB / 'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-2.0bpw-H4' / 'snapshots'
HONK25_SNAP = HFHUB / 'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-2.5bpw-H4' / 'snapshots'
FROZEN141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
WT2_PARQUET = ROOT / 'exp_opt/exp_opt146/work/wt2/wikitext-2-raw-v1_test.parquet'
WT2 = WORK / 'wt2'
TEACHER_WT2 = WORK / 'teacher_wt2'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
VBUILD = WORK / 'extbuild_viterbi151'
NEMO_BUILD = WORK / 'extbuild_nemotron151'

for d in (RES, WORK, CAL, WT2, TEACHER_WT2):
    d.mkdir(parents=True, exist_ok=True)

# Locked exact Honkware SC-2.0/2.5-H4 tensor-storage buckets (from local snapshot metadata).
BUCKETS = {
    '2.0': dict(text_layers=8_042_636_496, lm_head=176_428_292,
                embed_tokens=704_643_072, final_norm=5_376, total=8_923_713_236),
    '2.5': dict(text_layers=10_035_132_624, lm_head=176_428_292,
                embed_tokens=704_643_072, final_norm=5_376, total=10_916_209_364),
}
BUCKETS['2.25'] = {k: (BUCKETS['2.0'][k] + BUCKETS['2.5'][k]) // 2 for k in BUCKETS['2.0']}
# Honkware index metadata total_size (includes non-tensor container bytes); record separately.
INDEX_TOTAL = {'2.0': 8_925_135_188, '2.5': 10_917_631_316,
               '2.25': (8_925_135_188 + 10_917_631_316) // 2}
EMBED_BYTES = 704_643_072
FNORM_BYTES = 5_376
FIXED_LAYERS = 25_642_112          # all fixed BF16/FP32 per-layer tensors incl. 7,913,472 dt rows (exact)
DT_ROWS = 7_913_472
LM_HEAD_BUCKET = 176_428_292
HEAD_BASE_RATE = 3.0               # Col128 3.0 trellis payload + 1-bit H-weighted residual
HEAD_RES_COLS = 2672
HEAD_BYTES = 176_428_292
HEAD_BASE_BYTES = 132_388_100      # payload 132,120,576 + su/sv/Delta 267,524
HEAD_RES_BYTES = 44_040_192        # signs 43,778,048 + rscale 262,144
assert HEAD_BASE_BYTES + HEAD_RES_BYTES == HEAD_BYTES
HIDDEN = 2688
N_LAYERS = 52
N_EXPERTS = 128
N_SPINE = 116
N_EXPERT_MATRICES = 5888
# Native WELQ Col128 rates: original {2.0,2.25,2.5,2.75,3.0,3.5,4.0}; exp151 adds
# native 1.5 (k=3,L=11) and 1.75 (k=3/4,L=11) to eliminate unstable 1.0 and bimodal 4.0.
EXPERT_RATES = (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5)
RATE_CODEC = {
    1.5: (3, 0, 11, 1024),
    1.75: (3, 4, 11, 1024),
    2.0: (4, 0, 10, 1024),
    2.25: (4, 5, 10, 1024),
    2.5: (5, 0, 9, 1024),
    2.75: (5, 6, 10, 1024),
    3.0: (6, 0, 8, 1024),
    3.5: (7, 0, 8, 1024),
    4.0: (8, 0, 8, 1024),
}
# Empirical relative MSE curve for Col128 trellis (calibrated exp141 probes + smooth
# extrapolation to 1.5/1.75/3.5/4.0); used only for the deterministic allocator.
NOISE_CURVE = {
    1.5: 0.0120, 1.75: 0.0080, 2.0: 0.0053, 2.25: 0.0036, 2.5: 0.00255,
    2.75: 0.00178, 3.0: 0.00125, 3.5: 0.00062, 4.0: 0.00032,
}
# Spine/shared choices: high-sensitivity INT8 LDLQ+BCD (8 bpw) or lower-sensitivity
# Col128 4.0 bpw. Both byte-exact.
SPINE_INT8_RATE = 8.0
SPINE_COL_RATE = 4.0
TIERS = ('2.0', '2.25', '2.5')
CKPT = {t: WORK / 'ckpt' / f'welq_nemotron_cascade3_30b_{t}bpw' for t in TIERS}
HEAD_DIR = WORK / 'head151'
HEAD_FILE = HEAD_DIR / 'lm_head_col128_3.0_res1.safetensors'
GAMMAS = (0.45, 0.20, 0.08, 0.03)
MULT = 1.04
BLK = 128
BLK_OUT = 128
WIN = 2048
NWIN_DEFAULT = 32      # 4 buckets x 8 windows for Hessians/streams
NWIN_STAGE3 = 16       # 4 buckets x 4 windows for Stage3 (disjoint selection below)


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
    return AutoTokenizer.from_pretrained(str(path or TOKDIR), trust_remote_code=True)


def render_nemotron(tok, messages, add_generation_prompt=False, **kw):
    kw.setdefault('add_generation_prompt', add_generation_prompt)
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def norm_text(s: str) -> str:
    return re.sub(r'\s+', ' ', s.lower()).strip()


def norm_text_64(s: str) -> str:
    """Exp149/150 style alnum-normalized text for strict 64-char overlap checks."""
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def char64_set(s: str):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def char64_set_alnum(s: str):
    s = norm_text_64(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def expert_bytes(rate: float, M: int = 1920, N: int = 2688) -> int:
    num = int(M) * int(N) * float(rate) / 8.0
    assert abs(num - round(num)) < 1e-6, (M, N, rate, num)
    return int(round(num)) + 2 * (int(M) + int(N)) + 4


def spine_int8_bytes(M: int, N: int) -> int:
    return int(M) * int(N) + 2 * int(M)


def spine_col_bytes(rate: float, M: int, N: int) -> int:
    num = int(M) * int(N) * float(rate) / 8.0
    assert abs(num - round(num)) < 1e-6, (M, N, rate, num)
    return int(round(num)) + 2 * (int(M) + int(N)) + 4


def matrix_bytes(kind: str, M: int, N: int, rate=None) -> int:
    if kind == 'int8':
        return spine_int8_bytes(M, N)
    r = float(rate)
    return int(round(int(M) * int(N) * r / 8.0)) + 2 * (int(M) + int(N)) + 4


# Deterministic cal selection helpers -------------------------------------------------
def cal_manifest():
    return json.load(open(CAL_MANIFEST)) if CAL_MANIFEST.exists() else {}


def select_windows(tokens, n_total: int, start: int = 0):
    """Balanced selection across 4 buckets, deterministic window indices."""
    arr = tokens
    nb, nw, wl = arr.shape
    per = [n_total // nb + (1 if b < n_total % nb else 0) for b in range(nb)]
    sel = []
    for b in range(nb):
        for w in range(start, min(start + per[b], nw)):
            sel.append((b, w))
    assert len(sel) == n_total, (len(sel), n_total)
    return sel


def bf16_layer_specs():
    """Return matrix geometry/name list per layer type for allocation."""
    out = {}
    for typ, names in {
        'mamba': [('mamba_in_proj', 10240, HIDDEN), ('mamba_out_proj', HIDDEN, 4096)],
        'attention': [('attn_q_proj', 4096, HIDDEN), ('attn_k_proj', 256, HIDDEN),
                      ('attn_v_proj', 256, HIDDEN), ('attn_o_proj', HIDDEN, 4096)],
        'moe': [('shared_up', 3712, HIDDEN), ('shared_down', HIDDEN, 3712)],
    }.items():
        out[typ] = names
    return out
