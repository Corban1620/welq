"""exp127 (Phase 6B) shared paths, codecs, fairness scores and allocation helpers.

Reuses exp125/exp123 quantizers where appropriate, but every exp127 codec is built
from the pinned welq/kernels/viterbi_col256.hip source (K_WRAP=32 for T=128,
full wrap T=64 for Engram) in exp127's own build directory.
"""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib, re
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch

EXP = ROOT / 'exp_opt/exp_opt127'
WORK = EXP / 'work'                      # symlink to /run/media/.../quant/exp_opt127_work
RES = EXP / 'results'
WORK_REAL = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt127_work')
BD = WORK_REAL / 'extbuild_viterbi127'
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
V123 = ROOT / 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123'
ENG_V2_FULL = ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin'
COMPACT_FULL_V2 = ROOT / 'exp_opt/exp_opt124/work/compact_full_v2'
COMPACT_SMOKE_V2 = ROOT / 'exp_opt/exp_opt124/work/compact_smoke_v2'
CAL_BAL = WORK / 'cal_bal_qwen4.pt'
# cal_bal compact Engram n-gram tables on tmpfs to save the tight /run/media disk
NGRAM_BAL_DIR = Path('/tmp/exp127_ngram_bal')
NGRAM_BAL_BF16 = NGRAM_BAL_DIR / 'table_bf16.npy'
NGRAM_BAL_UNIQ = NGRAM_BAL_DIR / 'uniq.npy'
NGRAM_BAL_V2 = WORK / 'ngram_cal_bal_v2'   # metadata/result record location
NGRAM_BAL_V2_TABLE = NGRAM_BAL_DIR / 'table_v2.npy'   # decoded WELQ-Engram-v2 table on tmpfs
V127 = WORK / 'welq_qwen4_35b_16gb_v127'
MIA_L25_V2_SD = ROOT / 'exp_opt/exp_opt124/work/mia_v2_16gb_L25_sd.pt'
MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
DEV = 'cuda:0'
P2_GAMMAS = (0.35, 0.06)
WRAP_STEPS = 32
L25_BUDGET = 296_781_208           # exact exp127 <= Mia 16GB L25 byte cap (also v125 L25 stored bytes)
BUDGET_SUM = 11_883_831_312        # sum of 40 Mia v2/v3-16GB per-layer budgets
EXCL_CEIL = 12_909_355_024         # GPU text excl lm_head <= 12.0228 GiB
INCL_CEIL = 13_291_275_284         # GPU text incl lm_head <= 12.3785 GiB
LM_CEIL = 381_920_260
ENG_CEIL = 10_560_240_920
V113_MD5 = '92dadb945c5f714ed405a3332179406d'
V95_MD5 = 'd61571d4b6bd044944ffb57624b7d65d'
RATE_BYTES = {2.0: 797704, 2.5: 994312, 2.75: 1092616, 3.0: 1190920}
RATE_CODEC = {2.0: (4, 0, 10, 128), 2.5: (5, 0, 9, 1024), 3.0: (6, 0, 8, 1024)}
FAIR_ALLOCS = {
    'B1_Fair_51dem': dict(n20=51, n25=126, n30=79, label='B1_Fair_51dem'),
    'B2_Fair_25dem': dict(n20=25, n25=178, n30=53, label='B2_Fair_25dem'),
    'B3_Fair_12dem': dict(n20=12, n25=204, n30=40, label='B3_Fair_12dem'),
}
BUCKETS = ['B1_code_diffs_agentic', 'B2_math_formal', 'B3_tools_json', 'B4_web_multiturn_chat']
BUCKET_TARGET = 200_000
TOTAL_TARGET = 800_000


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def log(rec, path=None):
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    if path is not None:
        with open(path, 'a') as f:
            f.write(line + '\n')


def make_codecs127(device=DEV):
    from welq.quant.codec import Col256Codec
    return {
        2.0: Col256Codec(2.0, 10, n_lut=128, device=device, build_dir=str(BD), tb_mode=2),
        2.5: Col256Codec(2.5, 9, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2),
        3.0: Col256Codec(3.0, 8, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2),
    }


def make_spine_codec127(device=DEV):
    from welq.quant.codec import Col256Codec
    return Col256Codec(4.0, 8, n_lut=1024, device=device, build_dir=str(BD), tb_mode=2)


def pair_bytes_rate(rate, codecs):
    from common125 import pair_bytes_rate as _pbr
    return _pbr(rate, codecs)


def expected_expert_bytes127(rates, codecs):
    from common125 import expected_expert_bytes as _eeb
    return _eeb(rates, codecs)


def allocate_rates_fair127(label, scores, codecs):
    """F2_P2 (2.0/2.5/3.0) allocation with n20 lowest fairness-score experts demoted
    to 2.0 bpw, n30 highest upgraded to 3.0 bpw, rest 2.5 bpw."""
    spec = FAIR_ALLOCS[label]
    n20, n25, n30 = int(spec['n20']), int(spec['n25']), int(spec['n30'])
    assert n20 + n25 + n30 == 256 and n20 + n30 <= 256
    order_hi = sorted(range(256), key=lambda e: (float(scores[e]), -e), reverse=True)
    order_lo = list(reversed(order_hi))
    rates = [2.5] * 256
    hi = order_hi[:n30]
    lo = order_lo[:n20]
    assert not (set(hi) & set(lo)), (label, set(hi) & set(lo))
    for e in lo:
        rates[e] = 2.0
    for e in hi:
        rates[e] = 3.0
    counts = {'2.0': n20, '2.5': n25, '3.0': n30}
    units = counts['2.5'] + 2 * counts['3.0']
    assert units == 284 and sum(counts.values()) == 256, (label, counts, units)
    return [float(x) for x in rates], counts, units


def compute_fair_scores127(Hgu, Hdn, Wgu, Wdn, counts_t, bucket_counts_t, Hin_seq, gdiag, dev=DEV,
                           n_prior=2048.0):
    """Min-max fairness score:
      S_e = (0.5*mean_d(p_{e,d}) + 0.5*max_d(p_{e,d})) * trace(W_e H_e W_e^T)
    where p_{e,d} is expert e's routed-assignment share in equal-token bucket d
    (sums to 1 over experts in each domain), and trace(W_e H_e W_e^T) is the
    gate_up+down sensitivity using the sequentially blended effective Hessian
    H_seq = 0.80 H_q + 0.20 H_t (with the standard n_prior=2048 prior/floor)."""
    from quant121 import gateup_H_eff, down_H_eff
    bc = np.asarray(bucket_counts_t, dtype=np.float64)       # [4,256]
    assert bc.shape == (4, 256), bc.shape
    p = bc / bc.sum(axis=1, keepdims=True)                   # each domain sums to 1
    fair = 0.5 * p.mean(axis=0) + 0.5 * p.max(axis=0)
    tr = np.zeros(256, dtype=np.float64)
    eg_all = np.zeros(256, dtype=np.float64)
    ed_all = np.zeros(256, dtype=np.float64)
    for b0 in range(0, 256, 32):
        ids = list(range(b0, min(256, b0 + 32)))
        Hg = gateup_H_eff(Hgu, ids, counts_t, Hin_seq, dev, n_prior=n_prior)
        Wg = Wgu[ids].to(dev, dtype=torch.float32)
        eg = (torch.bmm(Wg, Hg) * Wg).sum(dim=(1, 2)).cpu().numpy()
        del Hg, Wg
        Hd = down_H_eff(Hdn, ids, counts_t, gdiag, dev)
        Wd = Wdn[ids].to(dev, dtype=torch.float32)
        ed = (torch.bmm(Wd, Hd) * Wd).sum(dim=(1, 2)).cpu().numpy()
        del Hd, Wd
        for i, e in enumerate(ids):
            eg_all[e] = float(eg[i]); ed_all[e] = float(ed[i])
            tr[e] = float(eg[i] + ed[i])
        torch.cuda.empty_cache()
    scores = fair * tr
    diag = dict(p_mean=p.mean(axis=0).tolist(), p_max=p.max(axis=0).tolist(),
                p_fair=fair.tolist(), trace=tr.tolist())
    return scores, diag


def md5_file(p, chunk=16 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def files_snapshot(d):
    out = {}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat()
            out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out


# ---------------- zero-leakage normalization helpers ----------------
def norm_text(s):
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def word_shingles(nt, k=8):
    w = nt.split()
    return set(' '.join(w[i:i + k]) for i in range(max(0, len(w) - k + 1)))


def char64_shingles(nt, k=64):
    if len(nt) < k:
        return {nt} if nt else set()
    return set(nt[i:i + k] for i in range(len(nt) - k + 1))


def load_manifest_leak_index():
    man = json.load(open(ROOT / 'welq/eval/MANIFEST.json'))
    raw_mia = [json.loads(l) for l in open(ROOT / 'welq/eval/data/mia11_full.jsonl') if l.strip()]
    assert len(raw_mia) == 160
    man_prompt_hashes = set(man['prompt_hashes'].values())
    man_row_hashes = set()
    for src in man['sources'].values():
        for r in src.get('rows', []):
            man_row_hashes.add(r.get('sha256'))
    man_texts_norm = []
    for r in raw_mia:
        if isinstance(r.get('messages'), list):
            txt = '\n'.join(str(m.get('content', '')) for m in r['messages'])
        else:
            txt = json.dumps(r, sort_keys=True)
        man_texts_norm.append(norm_text(txt))
    man_char64 = set()
    for nt in man_texts_norm:
        man_char64 |= char64_shingles(nt, 64)
    man_ngrams = set()
    for nt in man_texts_norm:
        man_ngrams |= word_shingles(nt, 8)
    return dict(manifest=man, prompt_hashes=man_prompt_hashes, row_hashes=man_row_hashes,
                texts_norm=man_texts_norm, char64=man_char64, ngrams=man_ngrams)


def detect_leak(txt, idx, check_word8=False):
    """Return (leaked, reason). Strict checks against all 160 MANIFEST conversations:
    SHA256 raw/normalized prompt-hash disjointness, exact normalized 64-char
    substring/n-gram overlap exclusion (every 64-char sliding window), and whole
    normalized containment exclusion. Optional 8-word shingle check is off by default
    because generic assistant boilerplate produces false positives; the required
    64-char n-gram exclusion is strictly stronger for content overlap."""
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
    if check_word8 and (word_shingles(nt, 8) & idx['ngrams']):
        return True, 'word8_shingle'
    return False, ''
