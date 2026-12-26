"""exp151 Step 0: lock metadata/ceilings, clean calibration copy, WT2 slice, zero-leakage checks."""
from __future__ import annotations
import os, sys, json, time, hashlib, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import numpy as np
import common151 as C


def decode_all(tok, arr):
    ids = np.asarray(arr).reshape(-1).tolist()
    parts = []
    for a in range(0, len(ids), 4096):
        parts.append(tok.decode(ids[a:a + 4096], skip_special_tokens=False))
    return ''.join(parts)


def main():
    t0 = time.time(); out_meta = C.RES / 'step0_meta151.jsonl'
    if out_meta.exists(): out_meta.unlink()
    snap_bf = C.find_snap(C.BF16_SNAP)
    # ceiling lock from metadata files if present (even before weights finish downloading)
    h20 = C.find_snap(C.HONK20_SNAP); h25 = C.find_snap(C.HONK25_SNAP)
    meta = dict(kind='meta151', buckets=C.BUCKETS, index_total=C.INDEX_TOTAL,
                embed_bytes=C.EMBED_BYTES, final_norm_bytes=C.FNORM_BYTES,
                lm_head_bucket=C.LM_HEAD_BUCKET, lm_head_format='col128_3.0_res1_hweighted',
                lm_head_base_bytes=C.HEAD_BASE_BYTES, lm_head_residual_bytes=C.HEAD_RES_BYTES,
                lm_head_residual_cols=C.HEAD_RES_COLS, lm_head_eff_bits=3.0 + C.HEAD_RES_COLS / C.HIDDEN,
                expert_rates=list(C.EXPERT_RATES), spine_int8_rate=C.SPINE_INT8_RATE,
                spine_col_rate=C.SPINE_COL_RATE,
                native_151_kernels=dict(viterbi='welq/kernels/viterbi_col256_151.hip',
                                        decode='welq/kernels/nemotron_decode151.hip'),
                bf16_snapshot=str(snap_bf) if snap_bf else None,
                honk20_snapshot=str(h20) if h20 else None,
                honk25_snapshot=str(h25) if h25 else None,
                calibrated_zero_leakage_target='cal_sc_cascade3', timestamp=time.time())
    assert meta['lm_head_base_bytes'] + meta['lm_head_residual_bytes'] == C.LM_HEAD_BUCKET == 176_428_292
    C.append(out_meta, meta)

    # -------- WT2 clean slice: 10 x 2048 tokens, Nemotron tokenizer --------
    import pandas as pd
    df = pd.read_parquet(str(C.WT2_PARQUET))
    col = next(c for c in df.columns if c in ('text', 'text_col', 'content'))
    raw = '\n\n'.join(str(x) for x in df[col].fillna('').tolist())
    tok = C.load_tok()
    all_ids = [int(x) for x in tok(raw, add_special_tokens=False)['input_ids']]
    assert len(all_ids) >= 10 * 2048, len(all_ids)
    wt_tokens = np.asarray(all_ids[:10 * 2048], dtype=np.int32).reshape(10, 2048)
    np.savez_compressed(C.WT2 / 'wt2_slice.npz', tokens=wt_tokens)
    wt_text = tok.decode(wt_tokens.reshape(-1).tolist(), skip_special_tokens=False)
    (C.WT2 / 'wt2_slice.txt').write_text(wt_text)
    wt_meta = dict(kind='wt2_slice151', source_parquet=str(C.WT2_PARQUET),
                   source_sha256=C.sha256_file(C.WT2_PARQUET), windows=10, window_len=2048,
                   total_tokens=int(wt_tokens.size), tokens_sha256=hashlib.sha256(wt_tokens.tobytes()).hexdigest(),
                   tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
                   text_sha256=C.sha(C.sha256_file(C.WT2 / 'wt2_slice.txt')))
    C.append(C.RES / 'step0_wt2_151.jsonl', wt_meta)

    # -------- copy cal_sc512 -> cal_sc_cascade3 and strict zero-leakage --------
    src = np.load(C.CAL_SRC)
    tokens = src['tokens'].astype(np.int32)
    assert tokens.shape == (4, 63, 2048), tokens.shape
    C.CAL.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.CAL_NPZ, tokens=tokens)
    assert np.array_equal(np.load(C.CAL_NPZ)['tokens'], tokens)
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    assert len(convs) == 55
    eval_char64 = set(); eval_alnum = set(); eval_prompt_hashes = set(); eval_text_hashes = set()
    for c in convs:
        eval_prompt_hashes.add(c.get('prompt_sha256', ''))
        for m in c['messages']:
            s = m.get('content') or ''
            eval_char64 |= C.char64_set(s); eval_alnum |= C.char64_set_alnum(s)
            eval_text_hashes.add(C.sha(C.norm_text(s)))
    wt_char64 = C.char64_set(wt_text); wt_alnum = C.char64_set_alnum(wt_text)
    wt_text_hashes = {C.sha(C.norm_text(wt_text))}
    cal_dec = []
    cal_char64 = set(); cal_alnum = set()
    for b in range(tokens.shape[0]):
        for w in range(tokens.shape[1]):
            s = decode_all(tok, tokens[b, w])
            cal_dec.append(s)
            cal_char64 |= C.char64_set(s); cal_alnum |= C.char64_set_alnum(s)
    ov_e = cal_char64 & eval_char64; ov_a = cal_alnum & eval_alnum
    ov_we = cal_char64 & wt_char64; ov_wa = cal_alnum & wt_alnum
    assert not ov_e and not ov_a, (len(ov_e), len(ov_a))
    assert not ov_we and not ov_wa, (len(ov_we), len(ov_wa))
    cal_hashes = {C.sha(C.norm_text(s)) for s in cal_dec}
    assert not (cal_hashes & eval_text_hashes)
    assert not (cal_hashes & wt_text_hashes)
    onpol_w = 55; anchor_w = 8
    onpol_tok = onpol_w * 2048 * 4; anch_tok = anchor_w * 2048 * 4
    man = dict(kind='cal_sc_cascade3_151', name='cal_sc_cascade3',
               source_npz=str(C.CAL_SRC), source_sha256=C.sha256_file(C.CAL_SRC),
               buckets=4, windows_per_bucket=63, window_len=2048,
               total_tokens=int(tokens.size), onpolicy_windows_per_bucket=onpol_w,
               static_windows_per_bucket=anchor_w, onpolicy_tokens=int(onpol_tok),
               static_tokens=int(anch_tok), onpolicy_fraction=round(onpol_tok / tokens.size, 4),
               tokens_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
               per_bucket_sha256=[hashlib.sha256(tokens[b].tobytes()).hexdigest() for b in range(4)],
               tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
               eval_suite_sha256=ev_man['suite_sha256'],
               wt2_slice_sha256=wt_meta['tokens_sha256'],
               zero_leakage=True, leakage_overlap=0,
               eval_char64_windows=len(eval_char64), eval_alnum_windows=len(eval_alnum),
               wt2_char64_windows=len(wt_char64), wt2_alnum_windows=len(wt_alnum),
               cal_char64_windows=len(cal_char64), cal_alnum_windows=len(cal_alnum),
               sha256_text_overlap=0)
    assert man['onpolicy_fraction'] >= 0.85 and man['total_tokens'] >= 384_000
    C.CAL_MANIFEST.write_text(json.dumps(man, indent=2, sort_keys=True))
    C.append(C.RES / 'step0_prep_cal151.jsonl', man)
    print('STEP0_151 DONE', json.dumps(dict(cal_tokens=int(tokens.size), onpolicy_fraction=man['onpolicy_fraction'],
          wt2_tokens=int(wt_tokens.size), zero_leakage=True, wall_s=round(time.time() - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
