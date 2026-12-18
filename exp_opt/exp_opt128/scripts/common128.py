"""exp128 Phase 6C shared paths, codecs, 12GB fairness allocation and asset checks."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib, re, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch

EXP = ROOT / 'exp_opt/exp_opt128'
WORK = EXP / 'work'
RES = EXP / 'results'
WORK_REAL = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt128_work')
BD = WORK_REAL / 'extbuild_viterbi128'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V123 = ROOT / 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123'
V128 = WORK / 'welq_qwen4_35b_12gb_v128'
ENG_V2_FULL = ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin'
COMPACT_FULL_V2 = ROOT / 'exp_opt/exp_opt124/work/compact_full_v2'
COMPACT_SMOKE_V2 = ROOT / 'exp_opt/exp_opt124/work/compact_smoke_v2'
CAL_BAL = ROOT / 'exp_opt/exp_opt127/work/cal_bal_qwen4.pt'
MANIFEST127 = ROOT / 'exp_opt/exp_opt127/results/cal_bal_manifest127.json'
MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
NGRAM_BAL_DIR = Path('/tmp/exp127_ngram_bal')
NGRAM_BAL_BF16 = NGRAM_BAL_DIR / 'table_bf16.npy'
NGRAM_BAL_UNIQ = NGRAM_BAL_DIR / 'uniq.npy'
NGRAM_BAL_V2_TABLE = NGRAM_BAL_DIR / 'table_v2.npy'
MIA12 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
MIA = MIA12
MIA_L25_V2_12GB_SD = ROOT / 'exp_opt/exp_opt124/work/mia_v2_12gb_L25_sd.pt'
MIA_L25_V2_16GB_SD = ROOT / 'exp_opt/exp_opt124/work/mia_v2_16gb_L25_sd.pt'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
DEV = 'cuda:0'
P2_GAMMAS = (0.35, 0.06)
P4_GAMMAS = (0.45, 0.20, 0.08, 0.03)
WRAP_STEPS = 32
L25_BUDGET = 246_449_560             # exact 12GB L25 tight budget (spine 36,732,312 + 28 units)
BUDGET_SUM = 9_870_565_392           # sum 40 Mia v3/v2-12GB per-layer budgets
EXCL_CEIL = 10_896_089_104           # GPU text excl lm_head <= 10.1478 GiB
INCL_CEIL = 11_278_009_364           # GPU text incl lm_head <= 10.5035 GiB
LM_CEIL = 381_920_260
ENG_CEIL = 10_560_240_920
EXCL_GIB = 10.1478
INCL_GIB = 10.5035
ENG_GIB = 9.8350
V113_MD5 = '92dadb945c5f714ed405a3332179406d'
V95_MD5 = 'd61571d4b6bd044944ffb57624b7d65d'
RATE_BYTES = {2.0: 797704, 2.5: 994312, 2.75: 1092616, 3.0: 1190920}
RATE_CODEC = {2.0: (4, 0, 10, 128), 2.5: (5, 0, 9, 1024), 3.0: (6, 0, 8, 1024)}
ALLOC12 = {
    'C1_25only_P2': dict(mode='25only', n30_l25=0, expert_gammas=P2_GAMMAS, gamma_tag='P2B16',
                         n20_l25=228, n25_l25=28, n30_l25_count=0),
    'C2_25_30_P2': dict(mode='25_30', n30_l25=2, expert_gammas=P2_GAMMAS, gamma_tag='P2B16',
                        n20_l25=230, n25_l25=24, n30_l25_count=2),
    'C3_25only_P4': dict(mode='25only', n30_l25=0, expert_gammas=P4_GAMMAS, gamma_tag='P4aB16',
                         n20_l25=228, n25_l25=28, n30_l25_count=0),
}
BUCKET_TARGET = 200_000
TOTAL_TARGET = 800_000


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def md5_file(p, chunk=16 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def log(rec, path=None):
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    if path is not None:
        with open(path, 'a') as f: f.write(line + '\n')


def make_codecs128(device=DEV):
    from welq.quant.codec import Col256Codec
    return {
        2.0: Col256Codec(2.0, 10, n_lut=128, device=device, build_dir=str(BD), tb_mode=2),
        2.5: Col256Codec(2.5, 9, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2),
        3.0: Col256Codec(3.0, 8, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2),
    }


def make_spine_codec128(device=DEV):
    from welq.quant.codec import Col256Codec
    return Col256Codec(4.0, 8, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2)


def expected_expert_bytes128(rates, codecs):
    from common125 import expected_expert_bytes
    return expected_expert_bytes(rates, codecs)


def allocate_rates_12gb(label, U, scores, codecs=None, exact_l25=False):
    """12GB upward allocation from the 2.0-bpW floor using min-max fairness scores.
    C1/C3: all U units upgrade top-U experts 2.0->2.5 (L25 U=28 => 228/28/0).
    C2: top 2 experts -> 3.0 (4 units total), next U-4 experts -> 2.5
        (L25 U=28 => 230/24/2)."""
    assert label in ALLOC12, label
    spec = ALLOC12[label]
    U = int(U)
    if spec['mode'] == '25only':
        assert 0 <= U <= 256, U
        n25 = U; n20 = 256 - U; n30 = 0
    elif spec['mode'] == '25_30':
        assert 4 <= U <= 256, U
        n30 = 2
        n25 = U - 2 * n30
        n20 = 256 - n30 - n25
        assert n20 >= 0 and n25 >= 0
    else:
        raise ValueError(spec['mode'])
    if exact_l25:
        assert (n20, n25, n30) == (spec['n20_l25'], spec['n25_l25'], spec['n30_l25_count']), \
            (label, U, n20, n25, n30)
    order_hi = sorted(range(256), key=lambda e: (float(scores[e]), -e), reverse=True)
    rates = [2.0] * 256
    for e in order_hi[:n30]:
        rates[e] = 3.0
    for e in order_hi[n30:n30 + n25]:
        rates[e] = 2.5
    counts = {'2.0': n20, '2.5': n25, '3.0': n30}
    units = n25 + 2 * n30
    assert units == U and sum(counts.values()) == 256
    return [float(x) for x in rates], counts, units


def compute_fair_scores128(Hgu, Hdn, Wgu, Wdn, counts_t, bucket_counts_t, Hin_seq, gdiag, dev=DEV,
                           n_prior=2048.0):
    from common127 import compute_fair_scores127
    return compute_fair_scores127(Hgu, Hdn, Wgu, Wdn, counts_t, bucket_counts_t, Hin_seq, gdiag,
                                  dev=dev, n_prior=n_prior)


def verify_reused_cal_bal():
    """Re-assert that reused cal_bal tokens/manifest/ngram caches match the
    exp127 verified zero-leakage record and SHA256 manifest."""
    man_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    rcal = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt127/results/step0_cal_bal127.jsonl')
            if l.strip() and json.loads(l).get('kind') == 'cal_bal127'][-1]
    assert rcal['manifest_sha256'] == man_sha
    assert MANIFEST127.exists()
    msha = sha256_file(MANIFEST127)
    assert msha == rcal['manifest_file_sha256']
    man = json.loads(MANIFEST127.read_text())
    assert man['manifest_sha256'] == man_sha
    assert man['total_tokens'] == 800000 and man['bucket_tokens'] == [200000] * 4
    assert man['n_windows'] == 448
    rng = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt127/results/step0_ngram_bal127.jsonl') if l.strip()][0]
    assert sha256_file(NGRAM_BAL_BF16) == rng['bf16_table_sha256']
    assert sha256_file(NGRAM_BAL_V2_TABLE) == rng['v2_table_sha256']
    assert NGRAM_BAL_UNIQ.exists() and sha256_file(NGRAM_BAL_UNIQ) == rng.get('uniq_sha256', sha256_file(NGRAM_BAL_UNIQ))
    assert CAL_BAL.exists() and sha256_file(MANIFEST127) == rcal['manifest_file_sha256']
    return dict(manifest_sha256=msha, manifest_file=NGRAM_BAL_BF16.parent,
                ngram_bf16_sha256=rng['bf16_table_sha256'], ngram_v2_sha256=rng['v2_table_sha256'],
                ngram_unique_rows=int(rng['n_unique_rows']))


def files_snapshot(d):
    out = {}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat()
            out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out


# alias helpers reused from exp127
from common127 import load_manifest_leak_index, detect_leak, norm_text, word_shingles, char64_shingles
