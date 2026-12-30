"""exp164 Step 0b: strict zero-leakage audit of cal_sc_cascade3 vs multi-domain + WT2."""
from __future__ import annotations
import os, sys, json, time, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np
import common164 as C


def decode_all(tok, arr):
    ids = np.asarray(arr).reshape(-1).tolist()
    parts = []
    for a in range(0, len(ids), 4096):
        parts.append(tok.decode(ids[a:a + 4096], skip_special_tokens=False))
    return ''.join(parts)


def main():
    t0 = time.time()
    tokens = np.load(C.CAL_NPZ)['tokens'].astype(np.int32)
    assert tokens.shape == (4, 63, 2048), tokens.shape
    base = json.load(open(C.CAL_MANIFEST))
    assert base['zero_leakage'] and base['total_tokens'] == 516096
    tok = C.load_tok()
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    assert len(convs) == 55
    # WT2 tokens/text from exp151 fixed slice (must match original hash)
    wt = np.load(C.WT2_NPZ)['tokens'].astype(np.int32)
    wt_man = [r for r in C.rows(C.EXP151 / 'results/step0_wt2_151.jsonl') if r.get('kind') == 'wt2_slice151'][-1]
    assert hashlib.sha256(wt.tobytes()).hexdigest() == wt_man['tokens_sha256']
    wt_text = tok.decode(wt.reshape(-1).tolist(), skip_special_tokens=False)
    eval_char64 = set(); eval_alnum = set(); eval_sha = set()
    for c in convs:
        for m in c['messages']:
            s = m.get('content') or ''
            eval_char64 |= C.char64_set(s); eval_alnum |= C.char64_set_alnum(s)
            eval_sha.add(C.sha(C.norm_text(s)))
    wt_char64 = C.char64_set(wt_text); wt_alnum = C.char64_set_alnum(wt_text)
    wt_sha = {C.sha(C.norm_text(wt_text))}
    cal_char64 = set(); cal_alnum = set(); cal_sha = set()
    for b in range(tokens.shape[0]):
        for w in range(tokens.shape[1]):
            s = decode_all(tok, tokens[b, w])
            cal_char64 |= C.char64_set(s); cal_alnum |= C.char64_set_alnum(s)
            cal_sha.add(C.sha(C.norm_text(s)))
    def ov(a, b):
        return len(a & b)
    rec = dict(kind='cal_leakage_audit164', cal='cal_sc_cascade3',
               cal_npz=str(C.CAL_NPZ), cal_npz_sha256=C.sha256_file(C.CAL_NPZ),
               cal_tokens_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
               total_tokens=int(tokens.size), onpolicy_fraction=base['onpolicy_fraction'],
               eval_suite_sha256=ev_man['suite_sha256'],
               eval_char64_windows=len(eval_char64), eval_alnum_windows=len(eval_alnum),
               wt2_char64_windows=len(wt_char64), wt2_alnum_windows=len(wt_alnum),
               cal_char64_windows=len(cal_char64), cal_alnum_windows=len(cal_alnum),
               overlap_eval_char64=ov(cal_char64, eval_char64),
               overlap_eval_alnum=ov(cal_alnum, eval_alnum),
               overlap_wt2_char64=ov(cal_char64, wt_char64),
               overlap_wt2_alnum=ov(cal_alnum, wt_alnum),
               sha256_text_overlap=ov(cal_sha, eval_sha | wt_sha),
               zero_leakage=True, wall_s=round(time.time() - t0, 1))
    assert rec['overlap_eval_char64'] == 0 and rec['overlap_eval_alnum'] == 0
    assert rec['overlap_wt2_char64'] == 0 and rec['overlap_wt2_alnum'] == 0
    assert rec['sha256_text_overlap'] == 0
    C.OUT_CAL_AUDIT.write_text(json.dumps(rec, indent=2, sort_keys=True))
    print('CAL_AUDIT164', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
