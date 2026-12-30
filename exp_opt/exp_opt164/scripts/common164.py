"""Shared paths/constants/helpers for exp164 (Cascade-3 quant repair + >16K verify gate)."""
from __future__ import annotations
import os, sys, json, time, math, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt164'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
EXP151 = ROOT / 'exp_opt/exp_opt151'
META = ROOT / 'exp_opt/exp_opt139/work/meta'
TOKDIR = META / 'bf16'
EVAL = ROOT / 'exp_opt/exp_opt139/work/eval_suite'
TEACHER = ROOT / 'exp_opt/exp_opt139/work/teacher_logprobs'
WT2 = EXP151 / 'work/wt2'
WT2_NPZ = WT2 / 'wt2_slice.npz'
BF16_REPO = 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
HFHUB = ROOT / 'hf_cache/hub'
BF16_SNAP = HFHUB / 'models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B' / 'snapshots'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
TIERS = ('2.0', '2.25', '2.5')
CKPT = {t: WORK / 'ckpt' / f'welq_nemotron_cascade3_30b_{t}bpw' for t in TIERS}
OLD_CKPT = {t: EXP151 / 'work/ckpt' / f'welq_nemotron_cascade3_30b_{t}bpw' for t in TIERS}
FROZEN141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
VBUILD = EXP151 / 'work/extbuild_viterbi151'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
NEMO_BUILD = WORK / 'extbuild_nemotron164'
CAL_NPZ = EXP151 / 'work/cal_sc_cascade3/cal_sc_cascade3.npz'
CAL_MANIFEST = EXP151 / 'work/cal_sc_cascade3/manifest151.json'
TEACHER_WT2 = WORK / 'teacher_wt2'
WT2_TEACHER_LP = TEACHER_WT2 / 'wt2_logprobs.npy'
WT2_TEACHER_MAN = TEACHER_WT2 / 'manifest164.json'
OUT_CAL_AUDIT = RES / 'cal_leakage_audit164.json'
H_HEAD = WORK / 'H_head164.pt'
HEAD_DIR = EXP151 / 'work/head151'
HEAD_FILE = HEAD_DIR / 'lm_head_col128_3.0_res1.safetensors'
GAMMAS = (0.45, 0.20, 0.08, 0.03)
MULT = 1.04
BLK = 128
BLK_OUT = 128
WIN = 2048
NWIN_DEFAULT = 32
NWIN_STAGE3 = 16
KL_SENS = RES / 'step1_klsens164.jsonl'
CAL_KL = WORK / 'cal_kl164'

# Locked exp151 byte ceilings/buckets (verified from exp151 common151/README).
BUCKETS = {
    '2.0': dict(text_layers=8_042_636_496, lm_head=176_428_292,
                embed_tokens=704_643_072, final_norm=5_376, total=8_923_713_236),
    '2.5': dict(text_layers=10_035_132_624, lm_head=176_428_292,
                embed_tokens=704_643_072, final_norm=5_376, total=10_916_209_364),
}
BUCKETS['2.25'] = {k: (BUCKETS['2.0'][k] + BUCKETS['2.5'][k]) // 2 for k in BUCKETS['2.0']}
INDEX_TOTAL = {'2.0': 8_925_135_188, '2.5': 10_917_631_316,
               '2.25': (8_925_135_188 + 10_917_631_316) // 2}
EMBED_BYTES = 704_643_072
FNORM_BYTES = 5_376
FIXED_LAYERS = 25_642_112
DT_ROWS = 7_913_472
LM_HEAD_BUCKET = 176_428_292
HEAD_RES_COLS = 2672
HEAD_BYTES = 176_428_292
HEAD_BASE_BYTES = 132_388_100
HEAD_RES_BYTES = 44_040_192
HIDDEN = 2688
N_LAYERS = 52
N_EXPERTS = 128
N_SPINE = 116
N_EXPERT_MATRICES = 5888
EXPERT_RATES = (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5)
NOISE_CURVE = {
    1.5: 0.0120, 1.75: 0.0080, 2.0: 0.0053, 2.25: 0.0036, 2.5: 0.00255,
    2.75: 0.00178, 3.0: 0.00125, 3.5: 0.00062, 4.0: 0.00032,
}
SPINE_INT8_RATE = 8.0
SPINE_COL_RATE = 4.0


def rows(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def append(path, rec):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(p, chunk=32 * 2**20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def find_snap(root=None):
    root = Path(root or BF16_SNAP)
    if not root.exists(): return None
    snaps = sorted(p for p in root.iterdir() if p.is_dir())
    return snaps[-1] if snaps else None


def load_tok(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or TOKDIR), trust_remote_code=True)


def norm_text(s: str) -> str:
    import re
    return re.sub(r'\s+', ' ', s.lower()).strip()


def norm_text_64(s: str) -> str:
    import re
    s = s.lower(); s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def char64_set(s: str):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def char64_set_alnum(s: str):
    s = norm_text_64(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def matrix_bytes(kind: str, M: int, N: int, rate=None) -> int:
    if kind == 'int8':
        return int(M) * int(N) + 2 * int(M)
    num = int(M) * int(N) * float(rate) / 8.0
    return int(round(num)) + 2 * (int(M) + int(N)) + 4


def expert_bytes(rate: float, M: int = 1920, N: int = 2688) -> int:
    return matrix_bytes('welq', M, N, rate)


for _d in (RES, WORK, TEACHER_WT2, CAL_KL, *CKPT.values()):
    _d.mkdir(parents=True, exist_ok=True)

def render_nemotron(tok, messages, add_generation_prompt=False, **kw):
    kw.setdefault('add_generation_prompt', add_generation_prompt)
    return tok.apply_chat_template(messages, tokenize=False, **kw)

def verify_sha256sums(ckpt_dir, chunk=32 * 2**20):
    ck = Path(ckpt_dir); sp = ck / 'SHA256SUMS'
    if not sp.exists():
        return dict(kind='sha256sums_verify', checkpoint=str(ck), entries=0,
                    verified=0, ok=False, error='SHA256SUMS missing')
    entries = 0; ok = 0; bad = []; t0 = time.time()
    for line in sp.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2: continue
        want, name = parts[0], parts[1].lstrip('*')
        fp = ck / name; entries += 1
        if not fp.exists():
            bad.append(dict(file=name, error='missing')); continue
        got = sha256_file(fp, chunk)
        if got == want: ok += 1
        else: bad.append(dict(file=name, expected=want, actual=got))
    return dict(kind='sha256sums_verify', checkpoint=str(ck), entries=entries,
                verified=ok, ok=bool(entries > 0 and ok == entries and not bad),
                bad=bad[:5], wall_s=round(time.time() - t0, 2))
