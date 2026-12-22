"""exp144 Step 0 data freeze: held-out 4-domain Qwen3-4B eval suite, tail subset,
off-policy balanced calibration, and self-cal prompt bank. Zero downloads."""
from __future__ import annotations
import os, sys, json, time, hashlib, collections, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np
import common144 as C

SRC = ROOT / 'welq/eval/data/mia11_full.jsonl'
SRC_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
EVAL_DOMAINS = ['Code Generation', 'Mathematics', 'Tools (Parallel)', 'Multi-Turn Chat']
WIN = 2048
OFF_TARGET = 131072      # 64 windows x 2048 (inside required 128-256k)
TAIL_WINDOWS = 2         # 4096 tokens disjoint tail calibration subset


def main():
    t0 = time.time(); out = C.RES / 'step0_data144.jsonl'
    if out.exists(): out.unlink()
    snap = C.find_snap(); tok = C.load_tok(snap)
    src_man = json.load(open(SRC_MANIFEST))
    assert C.sha256_file(SRC) == src_man['data_sha256']
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    bd = collections.defaultdict(list)
    for r in rows: bd[r['domain']].append(r)

    # ---- frozen eval suite: 4 domains, held-out conversations, assistant targets ----
    eval_sel = []
    for dom in EVAL_DOMAINS:
        for r in bd[dom][:6]:  # deterministic first 6 per domain
            eval_sel.append(r)
    eval_rows = []; per_dom = collections.defaultdict(lambda: dict(convs=0, assistant_tokens=0, total_tokens=0))
    total_a = total_t = 0
    for r in eval_sel:
        msgs = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        ids, mask, ph, nt, text = C.encode_qwen3_conversation(tok, msgs)
        tpos = [i for i, x in enumerate(mask) if x]
        assert nt == len(tpos) and nt > 0 and tpos[0] >= 1
        rec = dict(id=r['id'], domain=r['domain'], messages=msgs, prompt_sha256=ph,
                   n_tokens=len(ids), assistant_tokens=nt, ids=ids, mask=mask,
                   tpos=tpos, ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                   text_sha256=hashlib.sha256(text.encode()).hexdigest())
        eval_rows.append(rec)
        d = per_dom[r['domain']]
        d['convs'] += 1; d['assistant_tokens'] += nt; d['total_tokens'] += len(ids)
        total_a += nt; total_t += len(ids)
    assert 16000 <= total_a <= 24000, total_a
    eval_ids = {r['id'] for r in eval_rows}
    eval_prompts = {r['prompt_sha256'] for r in eval_rows}
    eval_texts = {r['text_sha256'] for r in eval_rows}
    eval_char64 = set()
    for r in eval_rows:
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    epath = C.EVAL / 'eval_qwen3_4domain.jsonl'
    with open(epath, 'w') as f:
        for r in eval_rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    eman = dict(name='eval_qwen3_4domain_exp144', source='welq/eval/data/mia11_full.jsonl',
                source_sha256=src_man['data_sha256'], suite_file=epath.name,
                suite_sha256=C.sha256_file(epath), n_conversations=len(eval_rows),
                n_domains=len(per_dom), assistant_tokens=total_a, total_tokens=total_t,
                per_domain={k: dict(v) for k, v in per_dom.items()},
                tokenizer_sha256=C.sha256_file(snap / 'tokenizer.json'),
                template_sha256=C.sha256_file(snap / 'tokenizer_config.json'))
    (C.EVAL / 'manifest144.json').write_text(json.dumps(eman, indent=2, sort_keys=True))

    # ---- remaining (non-eval) conversations rendered with Qwen3 template ----
    rest = [r for r in rows if r['id'] not in eval_ids]
    rest_enc = []
    skipped_leak = 0
    for r in rest:
        msgs = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        ids, mask, ph, nt, text = C.encode_qwen3_conversation(tok, msgs)
        c64 = C.char64_set(text)
        if (c64 & eval_char64) or ph in eval_prompts:
            skipped_leak += 1
            continue
        rest_enc.append(dict(row=r, ids=ids, mask=mask, ph=ph, text=text,
                             bucket=C.bucket_of_domain(r['domain'])))
    assert len(rest_enc) >= 75, len(rest_enc)

    # ---- tail calibration subset: deterministic 2 windows from last non-eval conversations ----
    # Choose from a domain not in eval ("General Chat") to maximize diversity and disjointness.
    tail_pool = [x for x in rest_enc if x['row']['domain'] == 'General Chat']
    tail_ids = []; tail_src = []
    target_tail = TAIL_WINDOWS * WIN
    for x in reversed(tail_pool):
        if len(tail_ids) >= target_tail: break
        # take beginning segment of each conversation until full
        seg = x['ids'][:max(0, target_tail - len(tail_ids))]
        tail_ids.extend(seg); tail_src.append(x['row']['id'])
    assert len(tail_ids) == target_tail, len(tail_ids)
    tail_text = tok.decode(tail_ids, skip_special_tokens=False)
    tail_char64 = C.char64_set(tail_text)
    assert not (tail_char64 & eval_char64), 'tail leaks eval'
    tail_ids_sha = hashlib.sha256(json.dumps(tail_ids).encode()).hexdigest()
    tail_path = C.TAIL / 'tail_qwen3.npz'
    np.savez_compressed(tail_path, tokens=np.asarray(tail_ids, dtype=np.int32).reshape(TAIL_WINDOWS, WIN))
    tman = dict(name='tail_qwen3_exp144', windows=TAIL_WINDOWS, window_len=WIN,
                total_tokens=target_tail, source_convs=tail_src,
                tokens_sha256=hashlib.sha256(tail_ids_sha.encode()).hexdigest(),
                raw_ids_sha256=tail_ids_sha, text_sha256=C.sha(tail_text),
                eval_suite_sha256=eman['suite_sha256'], zero_leakage_vs_eval=True,
                tail_char64_windows=len(tail_char64))
    (C.TAIL / 'manifest144.json').write_text(json.dumps(tman, indent=2, sort_keys=True))
    tail_set_ids = set(tail_src)
    tail_prompts = {x['ph'] for x in tail_pool if x['row']['id'] in tail_set_ids}

    # ---- off-policy balanced calibration from remaining conversations (disjoint eval+tail) ----
    off_pool = [x for x in rest_enc if x['row']['id'] not in tail_set_ids]
    buckets_streams = {b: [] for b in range(4)}
    off_used = []
    skipped_off = 0
    for x in off_pool:
        if (C.char64_set(x['text']) & eval_char64) or (C.char64_set(x['text']) & tail_char64):
            skipped_off += 1; continue
        if x['ph'] in eval_prompts or x['ph'] in tail_prompts:
            skipped_off += 1; continue
        buckets_streams[x['bucket']].extend(x['ids'])
        off_used.append(dict(id=x['row']['id'], domain=x['row']['domain'], bucket=x['bucket'],
                             tokens=len(x['ids']), prompt_sha256=x['ph']))
    # balance to equal windows per bucket; enough for 64 windows total (16/bucket = 32768 tok)
    NWIN_OFF = 16
    need = NWIN_OFF * WIN
    avail = {b: len(buckets_streams[b]) for b in range(4)}
    off_buckets = np.zeros((4, NWIN_OFF, WIN), dtype=np.int32)
    off_repeats = {}
    for b in range(4):
        base = list(buckets_streams[b])
        assert len(base) > 0, b
        reps = 0
        arr = []
        while len(arr) < need:
            arr.extend(base); reps += 1
        off_repeats[str(b)] = dict(unique_tokens=len(base), repeats=reps)
        off_buckets[b] = np.asarray(arr[:need], dtype=np.int32).reshape(NWIN_OFF, WIN)
    # verify decoded char64 disjointness vs eval+tail
    all_off_ids = off_buckets.reshape(-1).tolist()
    off_char64 = set()
    for a in range(0, len(all_off_ids), 4096):
        off_char64 |= C.char64_set(tok.decode(all_off_ids[a:a+4096], skip_special_tokens=False))
    assert not (off_char64 & eval_char64), len(off_char64 & eval_char64)
    assert not (off_char64 & tail_char64), len(off_char64 & tail_char64)
    opath = C.CAL_OFF / 'cal_bal_qwen3.npz'
    np.savez_compressed(opath, tokens=off_buckets)
    oman = dict(kind='cal_bal_qwen3_offpolicy144', name='cal_bal_qwen3_offpolicy',
                buckets=C.BUCKET_NAMES, n_buckets=4, windows_per_bucket=NWIN_OFF,
                window_len=WIN, total_tokens=int(off_buckets.size),
                tokens_sha256=hashlib.sha256(off_buckets.tobytes()).hexdigest(),
                per_bucket_sha256=[hashlib.sha256(off_buckets[b].tobytes()).hexdigest() for b in range(4)],
                tokenizer_sha256=eman['tokenizer_sha256'], eval_suite_sha256=eman['suite_sha256'],
                tail_raw_ids_sha256=tail_ids_sha, zero_leakage=True,
                leakage_method='normalized 64-char substring sets disjoint (decoded cal vs eval messages + tail text) + prompt SHA256 disjoint',
                offpolicy_used_convs=len(off_used), skipped_leakage=skipped_off,
                source_convs=off_used, source_available_tokens=avail,
                bucket_cycles=off_repeats)
    (C.CAL_OFF / 'manifest144.json').write_text(json.dumps(oman, indent=2, sort_keys=True))

    # ---- self-cal prompt bank: from non-eval non-tail non-offused? Use same non-eval prompts but exclude eval+tail ----
    prompts = []
    seen_prompt_texts = set()
    for x in off_pool:
        # optionally use earlier user turns as additional prompts
        msgs = x['row']['messages']
        for cut in range(len(msgs)):
            if msgs[cut]['role'] != 'user': continue
            prefix = [{'role': m['role'], 'content': m['content']} for m in msgs[:cut + 1]]
            ids, text = C.split_prompt_for_selfcal(tok, prefix, max_prompt_tokens=1024)
            if not ids: continue
            ph = C.sha(json.dumps(prefix, sort_keys=True, ensure_ascii=False))
            if ph in eval_prompts or ph in tail_prompts: continue
            c64 = C.char64_set(text)
            if (c64 & eval_char64) or (c64 & tail_char64): continue
            if text in seen_prompt_texts: continue
            seen_prompt_texts.add(text)
            prompts.append(dict(bucket=C.bucket_of_domain(x['row']['domain']),
                                domain=x['row']['domain'], conv_id=x['row']['id'],
                                prompt_sha256=ph, n_tokens=len(ids), prompt_ids=ids))
    # keep up to 120 prompts per bucket, sanitize
    prompts_by_bucket = {b: [p for p in prompts if p['bucket'] == b][:120] for b in range(4)}
    man_prompt = dict(kind='selfcal_prompts144', n_prompts=sum(len(v) for v in prompts_by_bucket.values()),
                      per_bucket={str(b): len(prompts_by_bucket[b]) for b in range(4)},
                      eval_suite_sha256=eman['suite_sha256'], tail_raw_ids_sha256=tail_ids_sha,
                      zero_leakage_vs_eval_tail=True,
                      prompts_by_bucket=prompts_by_bucket)
    (C.CAL / 'prompts144.json').write_text(json.dumps(man_prompt, sort_keys=True))

    # ---- summary ----
    rec = dict(kind='data144', eval_assistant_tokens=total_a, eval_total_tokens=total_t,
               eval_convs=len(eval_rows), eval_domains=eman['per_domain'],
               tail_tokens=target_tail, tail_sources=tail_src,
               offpolicy_tokens=int(off_buckets.size), offpolicy_buckets=C.BUCKET_NAMES,
               offpolicy_available_per_bucket=avail, offpolicy_bucket_cycles=off_repeats, offpolicy_used_convs=len(off_used),
               skipped_leakage=skipped_leak, prompts=man_prompt['n_prompts'],
               prompts_per_bucket=man_prompt['per_bucket'],
               eval_suite_sha256=eman['suite_sha256'], tail_ids_sha256=tail_ids_sha,
               cal_offpolicy_sha256=oman['tokens_sha256'],
               eval_char64_windows=len(eval_char64), tail_char64_windows=len(tail_char64),
               off_char64_windows=len(off_char64),
               zero_leakage=True, wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('DATA144 DONE', json.dumps({k: rec[k] for k in ('eval_assistant_tokens','eval_total_tokens','tail_tokens','offpolicy_tokens','offpolicy_available_per_bucket','prompts','skipped_leakage','wall_s')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
