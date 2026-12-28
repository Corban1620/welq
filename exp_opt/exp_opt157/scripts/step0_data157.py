"""exp157 Step 0 data: frozen 11-domain eval (exp146 suite + No-Call), WT2 32x2048, leakage index."""
from __future__ import annotations
import os, sys, json, time, hashlib, collections, shutil, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import common157 as C


def prepare_src_root():
    C.SRC_ROOT.mkdir(parents=True, exist_ok=True)
    for fn in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
               'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json',
               'modeling_nemochonk.py'):
        src = C.SRC / fn
        if not src.exists(): src = ROOT / 'exp_opt/exp_opt146/work/src_root' / fn
        assert src.exists(), src
        dst = C.SRC_ROOT / fn
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)


def build_wt2(tok, tok_sha):
    import pyarrow.parquet as pq
    C.WT2.mkdir(parents=True, exist_ok=True)
    pq_path = C.WT2 / 'wikitext-2-raw-v1_test.parquet'
    if not pq_path.exists():
        shutil.copy2(C.WT2_PARQUET, pq_path)
    pq_sha = C.sha256_file(pq_path)
    texts = pq.read_table(str(pq_path)).column('text').to_pylist()
    text = '\n\n'.join(texts)
    raw_sha = C.sha(text)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    NWIN, WLEN = 32, 2048
    assert len(ids) >= NWIN * WLEN, len(ids)
    arr = np.asarray([ids[i * WLEN:(i + 1) * WLEN] for i in range(NWIN)], dtype=np.int32)
    scored = np.ones_like(arr, dtype=np.uint8); scored[:, 0] = 0
    npz = C.WT2 / 'wt2_slice.npz'
    np.savez_compressed(npz, tokens=arr, scored_mask=scored,
                        starts=np.asarray([i * WLEN for i in range(NWIN)], dtype=np.int64))
    slice_text = tok.decode(arr.reshape(-1).tolist(), skip_special_tokens=False)
    tokens_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    win_hashes = [C.sha(tok.decode(arr[i].tolist(), skip_special_tokens=False)) for i in range(NWIN)]
    man = dict(kind='wt2_slice157', name='wt2_slice_exp157',
               source_url=('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
                           'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet'),
               source_revision='b08601e04326c79dfdd32d625aee71d232d685c3',
               source_parquet=pq_path.name, source_parquet_bytes=pq_path.stat().st_size,
               source_parquet_sha256=pq_sha, raw_text_sha256=raw_sha,
               text_join='\n\n', n_windows=NWIN, window_len=WLEN, total_tokens=int(arr.size),
               scored_tokens=int(scored.sum()), starts=[i * WLEN for i in range(NWIN)],
               n_source_tokens=len(ids), tokens_sha256=tokens_sha,
               scored_mask_sha256=hashlib.sha256(scored.tobytes()).hexdigest(),
               npz_file=npz.name, npz_sha256=C.sha256_file(npz),
               tokenizer_sha256=tok_sha, slice_text_sha256=C.sha(slice_text),
               window_hashes=win_hashes)
    (C.WT2 / 'manifest157.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    return man, slice_text, C.char64_set(slice_text), set(win_hashes)


def build_eval(tok):
    C.EVAL.mkdir(parents=True, exist_ok=True)
    old_man = json.load(open(C.EXP146_EVAL / 'manifest146.json'))
    old_rows = [json.loads(l) for l in open(C.EXP146_EVAL / 'eval_nemochonk.jsonl') if l.strip()]
    eval_ids = {r['id'] for r in old_rows}
    # extend exp146 suite with Tools (No-Call) conversations to cover all 11 Mia-11 domains
    src = [json.loads(l) for l in open(C.MIA11) if l.strip()]
    nocall = sorted([r for r in src if r['domain'] == 'Tools (No-Call)' and r['id'] not in eval_ids],
                    key=lambda r: r['id'])[:4]
    assert len(nocall) == 4
    rows = []
    DOMAIN_LABEL = {
        'Code Generation': 'Code Generation', 'Code Editing': 'Code Editing',
        'Agentic Coding': 'Agentic Coding', 'Tools (Parallel)': 'Tools (Parallel)',
        'Tools (Single)': 'Tools (Single)', 'Tools (Multi-Step)': 'Tools (Multi-Step)',
        'Tools (No-Call)': 'Tools (No-Call)', 'Mathematics': 'Mathematics',
        'General Chat': 'General Chat', 'Multi-Turn Chat': 'Multi-Turn Chat',
        'Short Chat': 'Short Chat',
    }
    for r in old_rows:
        d = DOMAIN_LABEL[r['subdomain']]
        rows.append(dict(r, domain=d, subdomain=r['subdomain'], source='exp146_eval_suite',
                         bucket=r.get('domain')))
    for c in nocall:
        msgs = [{'role': m['role'], 'content': m['content']} for m in c['messages']]
        e = C.encode_conversation(tok, msgs)
        assert e['assistant_tokens'] > 0
        rows.append(dict(id=c['id'], domain='Tools (No-Call)', subdomain='Tools (No-Call)',
                         bucket='Tools/JSON', source='mia11_full_nocall_extension',
                         messages=msgs, ids=e['ids'], mask=e['mask'], tpos=e['tpos'],
                         assistant_tokens=e['assistant_tokens'], n_tokens=e['n_tokens'],
                         prompt_sha256=e['prompt_sha256'], text_sha256=e['text_sha256'],
                         ids_sha256=e['ids_sha256']))
    suite_path = C.EVAL / 'eval_nemochonk_11domain.jsonl'
    with open(suite_path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    per_dom = collections.defaultdict(lambda: dict(conversations=0, assistant_tokens=0, total_tokens=0))
    eval_char64 = set(); total_a = 0; total_t = 0
    for r in rows:
        d = per_dom[r['domain']]
        d['conversations'] += 1; d['assistant_tokens'] += int(r['assistant_tokens'])
        d['total_tokens'] += int(r['n_tokens'])
        total_a += int(r['assistant_tokens']); total_t += int(r['n_tokens'])
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    assert len(per_dom) == 11, len(per_dom)
    tok_sha = C.sha256_file(C.SRC_ROOT / 'tokenizer.json')
    man = dict(kind='eval_suite157', name='eval_nemochonk_11domain_exp157',
               source='exp146 38-conv eval suite + 4 Tools (No-Call) Mia-11 convs',
               source_sha256=json.load(open(C.MIA11_MANIFEST))['data_sha256'],
               source_manifest_sha256=old_man.get('suite_sha256'),
               suite_file=suite_path.name, suite_sha256=C.sha256_file(suite_path),
               n_conversations=len(rows), n_domains=len(per_dom),
               assistant_tokens=total_a, total_tokens=total_t,
               per_domain={k: dict(v) for k, v in per_dom.items()},
               tokenizer_files_sha256={fn: C.sha256_file(C.SRC_ROOT / fn) for fn in
                                       ('tokenizer.json', 'tekken.json', 'chat_template.jinja', 'tokenizer_config.json')},
               eval_char64_windows=len(eval_char64),
               conversations=[dict(id=r['id'], domain=r['domain'], bucket=r.get('bucket'),
                                   assistant_tokens=r['assistant_tokens'], n_tokens=r['n_tokens'],
                                   prompt_sha256=r['prompt_sha256'], ids_sha256=r['ids_sha256'],
                                   text_sha256=r['text_sha256']) for r in rows])
    (C.EVAL / 'manifest157.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    return man, rows, eval_char64


def main():
    t0 = time.time()
    out = C.RES / 'step0_data157.jsonl'
    if out.exists(): out.unlink()
    prepare_src_root()
    tok = C.load_tok(C.SRC_ROOT)
    tok_sha = C.sha256_file(C.SRC_ROOT / 'tokenizer.json')
    em, rows, eval_char64 = build_eval(tok)
    wm, slice_text, wt2_char64, wt2_win_hashes = build_wt2(tok, tok_sha)
    leak = dict(kind='leak_index157',
                eval_char64=sorted(eval_char64), wt2_char64=sorted(wt2_char64),
                eval_prompt_hashes=sorted({r['prompt_sha256'] for r in rows}),
                eval_text_hashes=sorted({r['text_sha256'] for r in rows}),
                eval_ids_hashes=sorted({r['ids_sha256'] for r in rows}),
                wt2_window_hashes=sorted(wt2_win_hashes),
                wt2_tokens_sha256=wm['tokens_sha256'],
                eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64))
    (C.EVAL / 'leak_index157.json').write_text(json.dumps(leak))
    rec = dict(kind='step0_data157',
               eval_conversations=len(rows), eval_domains=len(em['per_domain']),
               eval_assistant_tokens=em['assistant_tokens'], eval_total_tokens=em['total_tokens'],
               eval_suite_sha256=em['suite_sha256'], eval_manifest_sha256=C.sha256_file(C.EVAL / 'manifest157.json'),
               eval_domains_counts=em['per_domain'],
               wt2_windows=wm['n_windows'], wt2_window_len=wm['window_len'],
               wt2_tokens=wm['total_tokens'], wt2_scored_tokens=wm['scored_tokens'],
               wt2_tokens_sha256=wm['tokens_sha256'], wt2_sha256=wm['npz_sha256'],
               tokenizer_sha256=tok_sha,
               eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64),
               leak_index_sha256=C.sha256_file(C.EVAL / 'leak_index157.json'),
               disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 2))
    C.append(out, rec)
    print('STEP0_DATA157 DONE', json.dumps({k: rec[k] for k in (
        'eval_conversations', 'eval_domains', 'eval_assistant_tokens', 'eval_total_tokens',
        'wt2_tokens', 'wt2_scored_tokens', 'eval_char64_windows', 'wt2_char64_windows')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
