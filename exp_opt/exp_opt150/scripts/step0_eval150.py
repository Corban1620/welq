"""exp150 Step 0: freeze eval suite copy + Muse-tokenized WikiText-2 32x2048 slice + leakage index."""
from __future__ import annotations
import os, sys, json, time, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import common150 as C


def main():
    t0 = time.time()
    out = C.RES / 'step0_eval150.jsonl'
    if out.exists(): out.unlink()
    src = C.EVAL138 / 'eval_muse_11domain.jsonl'
    dst = C.EVAL / 'eval_muse_11domain.jsonl'
    man138 = json.load(open(C.EVAL138 / 'manifest138.json'))
    assert C.sha256_file(src) == man138['suite_sha256']
    dst.write_bytes(src.read_bytes())
    convs = [json.loads(l) for l in open(dst) if l.strip()]
    assert len(convs) == man138['n_conversations']
    tok = C.load_tok()
    tok_sha = C.sha256_file(C.TOKDIR / 'tokenizer.json')
    tpl_sha = C.sha256_file(C.TOKDIR / 'chat_template.jinja')
    # re-tokenize official WikiText-2 raw test parquet with Muse tokenizer
    import pyarrow.parquet as pq
    texts = pq.read_table(str(C.WT2_PARQUET)).column('text').to_pylist()
    raw_text = '\n\n'.join(texts)
    ids = [int(x) for x in tok(raw_text, add_special_tokens=False)['input_ids']]
    NWIN, WLEN = 32, 2048
    assert len(ids) >= NWIN * WLEN, len(ids)
    arr = np.asarray([ids[i*WLEN:(i+1)*WLEN] for i in range(NWIN)], dtype=np.int32)
    scored = np.ones_like(arr, dtype=np.uint8); scored[:, 0] = 0
    assert arr.shape == (32, 2048)
    npz = C.EVAL / 'wt2_slice.npz'
    np.savez_compressed(npz, tokens=arr, scored_mask=scored,
                        starts=np.asarray([i*WLEN for i in range(NWIN)], dtype=np.int64))
    slice_text = tok.decode(arr.reshape(-1).tolist(), skip_special_tokens=False)
    wt_hash = hashlib.sha256(arr.tobytes()).hexdigest()
    # cross-slice check: wt2 windows must not duplicate each other (hash unique)
    win_hashes = [C.sha(tok.decode(arr[i].tolist(), skip_special_tokens=False)) for i in range(NWIN)]
    assert len(set(win_hashes)) == NWIN
    manifest = dict(
        kind='eval_suite150', eval_file='eval_muse_11domain.jsonl',
        eval_sha256=C.sha256_file(dst), eval_n_conversations=len(convs),
        eval_n_domains=len(man138['per_domain']),
        eval_assistant_tokens=man138['assistant_tokens'],
        eval_total_tokens=man138['total_tokens'],
        wt2_file='wt2_slice.npz', wt2_sha256=C.sha256_file(npz),
        wt2_source_parquet=str(C.WT2_PARQUET.relative_to(ROOT)),
        wt2_source_parquet_sha256=C.sha256_file(C.WT2_PARQUET),
        wt2_n_windows=NWIN, wt2_window_len=WLEN, wt2_total_tokens=NWIN*WLEN,
        wt2_scored_tokens=NWIN*(WLEN-1), wt2_tokens_sha256=wt_hash,
        wt2_raw_text_sha256=C.sha(slice_text), wt2_n_source_tokens=len(ids),
        tokenizer_sha256=tok_sha, template_sha256=tpl_sha,
        current_date='2026-12-20')
    (C.EVAL / 'manifest150.json').write_text(json.dumps(manifest, indent=2, sort_keys=True))
    # leakage index frozen for calibration zero-leakage checks
    eval_char64 = set()
    for r in convs:
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    wt_char64 = C.char64_set(slice_text)
    leak = dict(kind='leak_index150', eval_char64=sorted(eval_char64), wt2_char64=sorted(wt_char64),
                eval_prompt_hashes=sorted({r['prompt_sha256'] for r in convs}),
                eval_text_hashes=sorted({C.sha(r['ids_sha256']) for r in convs}),
                wt2_window_hashes=sorted(win_hashes),
                eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt_char64))
    (C.EVAL / 'leak_index150.json').write_text(json.dumps(leak))
    rec = dict(kind='eval_suite150', eval_convs=len(convs), eval_assistant_tokens=man138['assistant_tokens'],
               wt2_windows=NWIN, wt2_window_len=WLEN, wt2_tokens=NWIN*WLEN,
               wt2_scored_tokens=NWIN*(WLEN-1), eval_sha256=manifest['eval_sha256'],
               wt2_sha256=manifest['wt2_sha256'], wt2_tokens_sha256=wt_hash,
               tokenizer_sha256=tok_sha, eval_char64_windows=len(eval_char64),
               wt2_char64_windows=len(wt_char64), wt2_source_tokens=len(ids),
               wall_s=round(time.time()-t0, 1))
    C.append(out, rec)
    print('STEP0 EVAL150 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
