"""exp158 Step 0 data: freeze/copy the same 42-conv 11-domain eval suite and WT2 32x2048 slice,
build strict leakage index used by the fresh public-source calibration."""
from __future__ import annotations
import os, sys, json, time, hashlib, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import numpy as np
import common158 as C


def main():
    t0 = time.time()
    out = C.RES / 'step0_data158.jsonl'; out.unlink(missing_ok=True)
    ev_man = json.load(open(C.EVAL / 'manifest158.json'))
    rows = [json.loads(l) for l in open(C.EVAL / 'eval_nemochonk_11domain.jsonl') if l.strip()]
    assert len(rows) == 42
    doms = collections.defaultdict(lambda: dict(conversations=0, assistant_tokens=0, total_tokens=0))
    eval_char64 = set(); total_a = total_t = 0
    for r in rows:
        d = doms[r['domain']]
        d['conversations'] += 1; d['assistant_tokens'] += int(r['assistant_tokens'])
        d['total_tokens'] += int(r['n_tokens'])
        total_a += int(r['assistant_tokens']); total_t += int(r['n_tokens'])
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    assert len(doms) == 11 and total_a == 24317 and total_t == 41182, (len(doms), total_a, total_t)
    wm = json.load(open(C.WT2 / 'manifest158.json'))
    z = np.load(C.WT2 / 'wt2_slice.npz')
    wt2_tokens = z['tokens'].astype(np.int32)
    assert wt2_tokens.shape == (32, 2048)
    tok = C.load_tok(C.SRC_ROOT)
    wt2_text = tok.decode(wt2_tokens.reshape(-1).tolist(), skip_special_tokens=False)
    wt2_char64 = C.char64_set(wt2_text)
    wt2_win_hashes = [C.sha(tok.decode(wt2_tokens[i].tolist(), skip_special_tokens=False)) for i in range(32)]
    leak = dict(kind='leak_index158',
                eval_char64=sorted(eval_char64), wt2_char64=sorted(wt2_char64),
                eval_prompt_hashes=sorted({r['prompt_sha256'] for r in rows}),
                eval_text_hashes=sorted({r['text_sha256'] for r in rows}),
                eval_ids_hashes=sorted({r['ids_sha256'] for r in rows}),
                eval_content_hashes=sorted({C.sha(m['content']) for r in rows for m in r['messages']}),
                eval_message_norm_hashes=sorted({C.sha(C.norm_text(m['content'])) for r in rows for m in r['messages']}),
                wt2_window_hashes=sorted(set(wt2_win_hashes)),
                wt2_tokens_sha256=wm['tokens_sha256'],
                eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64))
    leak_path = C.EVAL / 'leak_index158.json'
    leak_path.write_text(json.dumps(leak))
    rec = dict(kind='step0_data158',
               eval_conversations=len(rows), eval_domains=len(doms),
               eval_assistant_tokens=int(total_a), eval_total_tokens=int(total_t),
               eval_domains_counts={k: dict(v) for k, v in doms.items()},
               eval_suite_sha256=ev_man['suite_sha256'],
               eval_manifest_sha256=C.sha256_file(C.EVAL / 'manifest158.json'),
               wt2_windows=32, wt2_window_len=2048, wt2_tokens=int(wt2_tokens.size),
               wt2_scored_tokens=65504, wt2_tokens_sha256=wm['tokens_sha256'],
               wt2_sha256=wm['npz_sha256'], wt2_sha256_rebuilt=hashlib.sha256(wt2_tokens.tobytes()).hexdigest(),
               tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
               eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64),
               leak_index_sha256=C.sha256_file(leak_path),
               disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 2))
    assert rec['wt2_tokens_sha256'] == rec['wt2_sha256_rebuilt']
    C.append(out, rec)
    print('STEP0_DATA158 DONE', json.dumps({k: rec[k] for k in (
        'eval_conversations','eval_domains','eval_assistant_tokens','eval_total_tokens',
        'wt2_tokens','wt2_scored_tokens','eval_char64_windows','wt2_char64_windows',
        'eval_suite_sha256','wt2_sha256')}, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
