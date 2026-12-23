#!/usr/bin/env python3
"""exp146 Step 0 data freeze: NemoChonk multi-domain eval suite, frozen WikiText-2
slice, and strictly zero-leakage balanced off-policy calibration bank.

No GPU needed; tokenization is CPU-only.  Writes:
  work/eval_suite/eval_nemochonk.jsonl + manifest146.json
  work/wt2/wt2_slice.npz + manifest146.json (+ frozen source parquet)
  work/cal_nemochonk/cal_nemochonk.npz + manifest146.json
  results/step0_data146.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt146'
WORK = EXP / 'work'
RES = EXP / 'results'
RES.mkdir(parents=True, exist_ok=True)
SRC_ROOT = WORK / 'src_root'
META_SRC = WORK / 'meta_src'
EVAL_DIR = WORK / 'eval_suite'
WT2_DIR = WORK / 'wt2'
CAL_DIR = WORK / 'cal_nemochonk'
for d in (EVAL_DIR, WT2_DIR, CAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

SRC_DATA = ROOT / 'welq/eval/data/mia11_full.jsonl'
SRC_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'

# Pinned Salesforce/wikitext commit b08601e04326c79dfdd32d625aee71d232d685c3.
WT2_REV = 'b08601e04326c79dfdd32d625aee71d232d685c3'
WT2_URL = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
           f'{WT2_REV}/wikitext-2-raw-v1/test-00000-of-00001.parquet')
WT2_FILE = 'wikitext-2-raw-v1_test.parquet'
WT2_NWIN = 32
WT2_WIN = 1024

# 4 aggregate eval/cal domains -> 11 mia11 source subdomains.
BUCKET_DOMAINS = {
    'Code': ['Code Generation', 'Code Editing', 'Agentic Coding'],
    'Tools/JSON': ['Tools (Parallel)', 'Tools (Single)', 'Tools (Multi-Step)', 'Tools (No-Call)'],
    'Math/Reasoning': ['Mathematics'],
    'General Chat': ['General Chat', 'Multi-Turn Chat', 'Short Chat'],
}
# Eval selection excludes Tools (No-Call) because its shared 60+ char system prompt
# and the shared function-calling bootstrap sentence make all Tools subdomains collide
# at the 64-char level.  Holding out Tools (No-Call) leaves disjoint JSON-function-call
# eval conversations and a disjoint No-Call calibration pool.
BUCKET_EVAL_DOMAINS = {
    'Code': BUCKET_DOMAINS['Code'],
    'Tools/JSON': ['Tools (Parallel)', 'Tools (Single)', 'Tools (Multi-Step)'],
    'Math/Reasoning': BUCKET_DOMAINS['Math/Reasoning'],
    'General Chat': BUCKET_DOMAINS['General Chat'],
}
BUCKET_NAMES = list(BUCKET_DOMAINS)
DOMAIN_TO_BUCKET = {d: b for b, ds in BUCKET_DOMAINS.items() for d in ds}

EVAL_TARGET_PER_BUCKET = 5200     # round-robin until >= target -> ~23k assistant tokens
CAL_WIN = 2048
CAL_NWIN = 32                     # 4 x 32 x 2048 = 262,144 tokens


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(path: Path, chunk: int = 32 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def disk_free_gib(path: Path = ROOT) -> float:
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def char64_set(s: str) -> set[str]:
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def prepare_tokenizer_dir():
    """Copy small tokenizer/config/chat-template files into work/src_root if missing."""
    for fn in ('config.json', 'tokenizer_config.json', 'chat_template.jinja',
               'configuration_nemochonk.py'):
        src = META_SRC / fn
        dst = SRC_ROOT / fn
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
    for fn in ('tokenizer.json', 'tekken.json', 'chat_template.jinja'):
        assert (SRC_ROOT / fn).exists(), f'missing tokenizer asset {SRC_ROOT / fn}'


def load_tokenizer():
    prepare_tokenizer_dir()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(SRC_ROOT), trust_remote_code=True,
                                        local_files_only=True)
    # Explicitly load the frozen chat template from disk.
    tok.chat_template = (SRC_ROOT / 'chat_template.jinja').read_text()
    return tok


def render_nemochonk(tok, messages, add_generation_prompt=False):
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=add_generation_prompt)


def encode_conversation(tok, messages, add_generation_prompt=False):
    """Encode a conversation with the NemoChonk template and find assistant spans.

    Analogous to exp144/common144.encode_qwen3_conversation: offset mapping maps
    tokenizer tokens back to character spans in the rendered text; assistant
    content spans are marked as scored target tokens (target i scored by logits at i-1).
    """
    msgs = [{'role': m['role'], 'content': m['content']} for m in messages]
    text = render_nemochonk(tok, msgs, add_generation_prompt=add_generation_prompt)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc['input_ids']]
    offs = enc['offset_mapping']
    spans = []
    search = 0
    for m in msgs:
        c = m.get('content', '')
        if not isinstance(c, str):
            c = str(c)
        if not c:
            continue
        idx = text.find(c, search)
        if idx < 0:
            idx = text.find(c)
        if idx < 0:
            raise ValueError(f'content not found in NemoChonk template: {c[:60]!r}')
        end = idx + len(c)
        if m.get('role') == 'assistant' and not add_generation_prompt:
            spans.append((idx, end))
        search = end
    mask = [0] * len(ids)
    for i, (s, e) in enumerate(offs):
        if e <= s:
            continue
        for a, b in spans:
            if s >= a and s < b:
                mask[i] = 1
                break
    if mask:
        mask[0] = 0
    tpos = [i for i, x in enumerate(mask) if x]
    ph = sha_text(json.dumps(msgs, sort_keys=True, ensure_ascii=False))
    return dict(ids=ids, mask=mask, tpos=tpos, prompt_sha256=ph,
                assistant_tokens=len(tpos), n_tokens=len(ids), text=text,
                text_sha256=sha_text(text),
                ids_sha256=sha_text(json.dumps(ids)))


def tokenizer_hashes():
    out = {}
    for fn in ('tokenizer.json', 'tekken.json', 'chat_template.jinja', 'tokenizer_config.json'):
        p = SRC_ROOT / fn
        if p.exists():
            out[fn] = sha256_file(p)
    return out


def dl_wt2_parquet() -> Path:
    path = WT2_DIR / WT2_FILE
    if path.exists() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(path.suffix + '.part')
    t0 = time.time()
    with urllib.request.urlopen(WT2_URL, timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1024 * 1024)
            if not b:
                break
            f.write(b)
    tmp.rename(path)
    print(f'wt2 downloaded {path.stat().st_size} B in {time.time()-t0:.1f}s', flush=True)
    return path


def build_wt2(tok, tokenizer_sha):
    pq_path = dl_wt2_parquet()
    pq_sha = sha256_file(pq_path)
    import pyarrow.parquet as pq
    texts = pq.read_table(pq_path).column('text').to_pylist()
    text = '\n\n'.join(texts)
    raw_text_sha = sha_text(text)
    enc = tok(text, add_special_tokens=False)
    ids = [int(x) for x in enc['input_ids']]
    needed = WT2_NWIN * WT2_WIN
    assert len(ids) >= needed, f'wt2 tokens {len(ids)} < {needed}'
    starts = [i * WT2_WIN for i in range(WT2_NWIN)]
    arr = [ids[s:s + WT2_WIN] for s in starts]
    import numpy as np
    tokens = np.asarray(arr, dtype=np.int32)
    scored_mask = np.ones_like(tokens, dtype=np.uint8)
    scored_mask[:, 0] = 0  # no left context for token 0 in an independent window
    npz_path = WT2_DIR / 'wt2_slice.npz'
    np.savez_compressed(npz_path, tokens=tokens, scored_mask=scored_mask,
                        starts=np.asarray(starts, dtype=np.int64))
    slice_text = tok.decode(tokens.reshape(-1).tolist(), skip_special_tokens=False)
    tokens_sha = hashlib.sha256(tokens.tobytes()).hexdigest()
    man = dict(
        kind='wt2_slice146', name='wt2_slice_exp146',
        source_url=WT2_URL, source_revision=WT2_REV,
        source_parquet=WT2_FILE, source_parquet_bytes=pq_path.stat().st_size,
        source_parquet_sha256=pq_sha, raw_text_sha256=raw_text_sha,
        text_join='\n\n',
        n_windows=WT2_NWIN, window_len=WT2_WIN, total_tokens=int(tokens.size),
        starts=starts, n_source_tokens=len(ids),
        tokens_sha256=tokens_sha,
        scored_mask_sha256=hashlib.sha256(scored_mask.tobytes()).hexdigest(),
        scored_positions=dict(mode='causal_prev_token', scored_per_window=WT2_WIN - 1,
                              first=1, last=WT2_WIN - 1,
                              total_scored=int(scored_mask.sum())),
        npz_file=npz_path.name, npz_sha256=sha256_file(npz_path),
        tokenizer_sha256=tokenizer_sha,
        slice_text_sha256=sha_text(slice_text),
    )
    (WT2_DIR / 'manifest146.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    return man, npz_path, slice_text, char64_set(slice_text)


def select_eval_rows(rows):
    """Deterministic round-robin over source subdomains until bucket token target."""
    per_bucket = {}
    for b, ds in BUCKET_EVAL_DOMAINS.items():
        subs = {d: sorted([r for r in rows if r['domain'] == d], key=lambda r: r['id'])
                for d in ds}
        ptr = {d: 0 for d in ds}
        picked = []
        toks = 0
        while toks < EVAL_TARGET_PER_BUCKET:
            progressed = False
            for d in ds:
                if toks >= EVAL_TARGET_PER_BUCKET:
                    break
                if ptr[d] < len(subs[d]):
                    r = subs[d][ptr[d]]
                    ptr[d] += 1
                    picked.append(r)
                    toks += int(r.get('assistant_tokens', 0))
                    progressed = True
            if not progressed:
                break
        per_bucket[b] = picked
    return per_bucket


def load_on_policy_bank(path: Path, tok):
    """Optional replacement hook: JSONL rows with bucket + messages (or ids) + conv_id.

    Returns per-record items carrying token ids and content/sha fields for the same
    zero-leakage audit applied to the held-out off-policy bank.
    """
    items = []
    for line in open(path):
        if not line.strip():
            continue
        rec = json.loads(line)
        b = rec.get('bucket')
        if isinstance(b, int):
            b = BUCKET_NAMES[b]
        assert b in BUCKET_NAMES, b
        msgs = rec.get('messages') or []
        if rec.get('ids') is not None:
            ids = [int(x) for x in rec['ids']]
            text = tok.decode(ids, skip_special_tokens=False)
        else:
            msgs = [{'role': m['role'], 'content': m['content']} for m in msgs]
            e = encode_conversation(tok, msgs)
            ids, text = e['ids'], e['text']
        content64 = set()
        for m in msgs:
            content64 |= char64_set(m.get('content', ''))
        if not content64:
            content64 = char64_set(text)
        prompt_sha = rec.get('prompt_sha256') or sha_text(
            json.dumps(msgs, sort_keys=True, ensure_ascii=False))
        items.append(dict(
            conv_id=rec.get('conv_id', rec.get('id')), bucket=b,
            ids=ids, tokens=len(ids), n_tokens=len(ids), content64=content64,
            prompt_sha256=prompt_sha, text_sha256=sha_text(text),
            ids_sha256=sha_text(json.dumps(ids)),
        ))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--on-policy-bank', default=None,
                    help='optional JSONL hook to replace held-out off-policy cal stream')
    args = ap.parse_args()
    t0 = time.time()
    assert disk_free_gib() >= 15.0, f'disk free too low: {disk_free_gib()} GiB'
    free_start = disk_free_gib()

    tok = load_tokenizer()
    tok_sha = tokenizer_hashes()
    src_man = json.load(open(SRC_MANIFEST))
    assert sha256_file(SRC_DATA) == src_man['data_sha256'], 'mia11_full sha mismatch'
    rows = [json.loads(l) for l in open(SRC_DATA) if l.strip()]

    # ------------------------------------------------------------------ eval suite
    sel = select_eval_rows(rows)
    eval_sel = []
    for b in BUCKET_NAMES:
        for r in sel[b]:
            eval_sel.append((b, r))
    assert len({r['id'] for _, r in eval_sel}) == len(eval_sel), 'duplicate eval conv'

    eval_rows = []
    per_dom = collections.defaultdict(lambda: dict(conversations=0, assistant_tokens=0,
                                                    total_tokens=0, subdomains={}))
    per_sub = collections.Counter()
    eval_char64 = set()
    eval_contents = []
    total_a = total_t = 0
    for b, r in eval_sel:
        msgs = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        e = encode_conversation(tok, msgs)
        assert e['assistant_tokens'] > 0
        rec = dict(
            id=r['id'], domain=b, subdomain=r['domain'], source_domain=r['domain'],
            messages=msgs,
            ids=e['ids'], mask=e['mask'], tpos=e['tpos'],
            assistant_tokens=e['assistant_tokens'], n_tokens=e['n_tokens'],
            prompt_sha256=e['prompt_sha256'], text_sha256=e['text_sha256'],
            ids_sha256=e['ids_sha256'],
        )
        eval_rows.append(rec)
        d = per_dom[b]
        d['conversations'] += 1
        d['assistant_tokens'] += e['assistant_tokens']
        d['total_tokens'] += e['n_tokens']
        d['subdomains'][r['domain']] = d['subdomains'].get(r['domain'], 0) + 1
        per_sub[r['domain']] += e['assistant_tokens']
        total_a += e['assistant_tokens']
        total_t += e['n_tokens']
        for m in msgs:
            eval_contents.append(m['content'])
    # Content-level 64-char leakage reference set for eval suite.
    for c in eval_contents:
        eval_char64 |= char64_set(c)
    eval_prompts = {r['prompt_sha256'] for r in eval_rows}
    eval_texts = {r['text_sha256'] for r in eval_rows}
    eval_ids_sha = {r['ids_sha256'] for r in eval_rows}
    eval_conv_ids = {r['id'] for r in eval_rows}
    eval_suite_text = '\n'.join(eval_contents)
    eval_content_sha = sha_text(eval_suite_text)

    assert total_a >= 16000, f'eval assistant tokens {total_a} < 16000'
    epath = EVAL_DIR / 'eval_nemochonk.jsonl'
    with open(epath, 'w') as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    eman = dict(
        kind='eval_suite146', name='eval_nemochonk_4domain_exp146',
        source='welq/eval/data/mia11_full.jsonl',
        source_sha256=src_man['data_sha256'],
        suite_file=epath.name, suite_sha256=sha256_file(epath),
        n_conversations=len(eval_rows), n_domains=len(per_dom),
        assistant_tokens=total_a, total_tokens=total_t,
        tokens_source='NemoChonk chat template via tokenizer.json + chat_template.jinja',
        per_domain={k: dict(v) for k, v in per_dom.items()},
        per_subdomain_assistant_tokens=dict(per_sub),
        tokenizer_files_sha256=tok_sha,
        eval_content_sha256=eval_content_sha,
        eval_char64_windows=len(eval_char64),
        conversations=[dict(id=r['id'], domain=r['domain'], subdomain=r['subdomain'],
                            assistant_tokens=r['assistant_tokens'], n_tokens=r['n_tokens'],
                            prompt_sha256=r['prompt_sha256'], ids_sha256=r['ids_sha256'],
                            text_sha256=r['text_sha256']) for r in eval_rows],
    )
    (EVAL_DIR / 'manifest146.json').write_text(json.dumps(eman, indent=2, sort_keys=True))
    print(f'eval suite: {len(eval_rows)} convs, {total_a} assistant tokens, '
          f'{total_t} total tokens', flush=True)

    # ------------------------------------------------------------------ WT2 slice
    wman, wt2_path, wt2_slice_text, wt2_char64 = build_wt2(tok, tok_sha['tokenizer.json'])
    print(f'wt2 slice: {wman["total_tokens"]} tokens, scored {wman["scored_positions"]["total_scored"]}',
          flush=True)

    # ------------------------------------------------------------------ calibration
    rest = [r for r in rows if r['id'] not in eval_conv_ids]
    skipped = []
    held_enc = []
    for r in rest:
        msgs = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        e = encode_conversation(tok, msgs)
        content64 = set()
        for m in msgs:
            content64 |= char64_set(m['content'])
        leaks_eval = content64 & eval_char64
        leaks_wt2 = content64 & wt2_char64
        if leaks_eval or leaks_wt2:
            skipped.append(dict(id=r['id'], reason='content_char64_' +
                                ('eval' if leaks_eval else '') + ('+wt2' if leaks_wt2 else ''),
                                n_eval=len(leaks_eval), n_wt2=len(leaks_wt2)))
            continue
        if e['prompt_sha256'] in eval_prompts or e['text_sha256'] in eval_texts or \
                e['ids_sha256'] in eval_ids_sha:
            skipped.append(dict(id=r['id'], reason='sha256_overlap'))
            continue
        held_enc.append(dict(row=r, enc=e, bucket=DOMAIN_TO_BUCKET[r['domain']],
                             msgs=msgs, content64=content64))

    on_policy_meta = []
    op_enc = []
    buckets_ids = {b: [] for b in BUCKET_NAMES}
    used = {b: [] for b in BUCKET_NAMES}
    if args.on_policy_bank:
        op_items = load_on_policy_bank(Path(args.on_policy_bank), tok)
        for x in op_items:
            le = x['content64'] & eval_char64
            lw = x['content64'] & wt2_char64
            if le or lw:
                skipped.append(dict(id=x['conv_id'], reason='on_policy_content_char64_' +
                                    ('eval' if le else '') + ('+wt2' if lw else ''),
                                    n_eval=len(le), n_wt2=len(lw)))
                continue
            if x['prompt_sha256'] in eval_prompts or x['text_sha256'] in eval_texts or \
                    x['ids_sha256'] in eval_ids_sha:
                skipped.append(dict(id=x['conv_id'], reason='on_policy_sha256_overlap'))
                continue
            op_enc.append(x)
            b = x['bucket']
            buckets_ids[b].extend(x['ids'])
            used[b].append(dict(id=x['conv_id'], domain=b, subdomain=b,
                                tokens=x['n_tokens'], assistant_tokens=None,
                                prompt_sha256=x['prompt_sha256'],
                                text_sha256=x['text_sha256'],
                                ids_sha256=x['ids_sha256']))
            on_policy_meta.append(dict(
                conv_id=x['conv_id'], bucket=b, tokens=x['tokens'],
                prompt_sha256=x['prompt_sha256'], text_sha256=x['text_sha256'],
                ids_sha256=x['ids_sha256']))
        cal_source = 'on_policy_external_bank'
    else:
        for x in held_enc:
            b = x['bucket']
            buckets_ids[b].extend(x['enc']['ids'])
            r = x['row']
            used[b].append(dict(id=r['id'], domain=r['domain'], subdomain=r['domain'],
                                tokens=x['enc']['n_tokens'],
                                assistant_tokens=x['enc']['assistant_tokens'],
                                prompt_sha256=x['enc']['prompt_sha256'],
                                text_sha256=x['enc']['text_sha256'],
                                ids_sha256=x['enc']['ids_sha256']))
        cal_source = 'held_out_mia11_offpolicy'
    assert all(len(buckets_ids[b]) > 0 for b in BUCKET_NAMES), \
        {b: len(buckets_ids[b]) for b in BUCKET_NAMES}

    need = CAL_NWIN * CAL_WIN
    import numpy as np
    cal_buckets = np.zeros((len(BUCKET_NAMES), CAL_NWIN, CAL_WIN), dtype=np.int32)
    cycles = {}
    for bi, b in enumerate(BUCKET_NAMES):
        base = list(buckets_ids[b])
        arr = []
        reps = 0
        while len(arr) < need:
            arr.extend(base)
            reps += 1
        cycles[b] = dict(unique_tokens=len(base), repeats=reps,
                         tokens_available=len(base), tokens_needed=need,
                         unique_conversations=len(used[b]))
        cal_buckets[bi] = np.asarray(arr[:need], dtype=np.int32).reshape(CAL_NWIN, CAL_WIN)

    # Leakage audit on final calibration tokens: decoded char64 vs eval content + WT2 slice
    cal_decoded_char64 = set()
    for bi in range(len(BUCKET_NAMES)):
        flat = cal_buckets[bi].reshape(-1).tolist()
        # decode per bucket in chunks to keep memory bounded
        txt = tok.decode(flat, skip_special_tokens=False)
        cal_decoded_char64 |= char64_set(txt)
    hold_content64 = set()
    if args.on_policy_bank:
        for x in op_enc:
            hold_content64 |= x['content64']
        held_prompts = {x['prompt_sha256'] for x in op_enc}
        held_texts = {x['text_sha256'] for x in op_enc}
        held_ids_shas = {x['ids_sha256'] for x in op_enc}
        held_conv_ids = {x['conv_id'] for x in op_enc}
        manifest_convs = [dict(id=x['conv_id'], domain=x['bucket'],
                               bucket=x['bucket'], n_tokens=x['n_tokens'],
                               assistant_tokens=None,
                               prompt_sha256=x['prompt_sha256'],
                               text_sha256=x['text_sha256'],
                               ids_sha256=x['ids_sha256']) for x in op_enc]
    else:
        for x in held_enc:
            hold_content64 |= x['content64']
        held_prompts = {x['enc']['prompt_sha256'] for x in held_enc}
        held_texts = {x['enc']['text_sha256'] for x in held_enc}
        held_ids_shas = {x['enc']['ids_sha256'] for x in held_enc}
        held_conv_ids = {x['row']['id'] for x in held_enc}
        manifest_convs = [
            dict(id=x['row']['id'], domain=x['row']['domain'],
                 bucket=x['bucket'], n_tokens=x['enc']['n_tokens'],
                 assistant_tokens=x['enc']['assistant_tokens'],
                 prompt_sha256=x['enc']['prompt_sha256'],
                 text_sha256=x['enc']['text_sha256'],
                 ids_sha256=x['enc']['ids_sha256']) for x in held_enc
        ]
    eval_overlap = cal_decoded_char64 & eval_char64
    wt2_overlap = cal_decoded_char64 & wt2_char64
    content_eval_overlap = hold_content64 & eval_char64
    content_wt2_overlap = hold_content64 & wt2_char64
    assert not eval_overlap, f'cal leaks eval: {len(eval_overlap)} windows'
    assert not wt2_overlap, f'cal leaks wt2: {len(wt2_overlap)} windows'
    assert not content_eval_overlap, 'held-out content leaks eval'
    assert not content_wt2_overlap, 'held-out content leaks wt2'

    # sha-disjoint proofs
    assert not (held_prompts & eval_prompts)
    assert not (held_texts & eval_texts)
    assert not (held_ids_shas & eval_ids_sha)
    assert not (held_conv_ids & eval_conv_ids)

    npz_path = CAL_DIR / 'cal_nemochonk.npz'
    np.savez_compressed(npz_path, tokens=cal_buckets)
    tokens_sha = hashlib.sha256(cal_buckets.tobytes()).hexdigest()
    per_bucket_sha = [hashlib.sha256(cal_buckets[b].tobytes()).hexdigest()
                      for b in range(len(BUCKET_NAMES))]
    cal_man = dict(
        kind='cal_nemochonk146', name='cal_nemochonk_4bucket_exp146',
        npz_file=npz_path.name, npz_sha256=sha256_file(npz_path),
        buckets=BUCKET_NAMES, n_buckets=len(BUCKET_NAMES),
        windows_per_bucket=CAL_NWIN, window_len=CAL_WIN,
        shape=list(cal_buckets.shape), dtype='int32',
        total_tokens=int(cal_buckets.size),
        tokens_sha256=tokens_sha, per_bucket_sha256=per_bucket_sha,
        calibration_source=cal_source,
        eval_suite_sha256=eman['suite_sha256'],
        wt2_tokens_sha256=wman['tokens_sha256'],
        tokenizer_files_sha256=tok_sha,
        bucket_cycles=cycles,
        held_out_conversations=manifest_convs,
        skipped_leakage=skipped,
        skipped_leakage_count=len(skipped),
        leakage_audit=dict(
            zero_leakage=True,
            method=('normalized 64-char substring sets disjoint: cal held-out message '
                    'contents and decoded cal token windows vs eval message contents and '
                    'WT2 frozen slice decoded text; prompt/text/ids SHA256 disjoint; '
                    'conversation ids disjoint'),
            eval_content_char64_windows=len(eval_char64),
            wt2_slice_char64_windows=len(wt2_char64),
            held_out_content_char64_windows=len(hold_content64),
            cal_decoded_char64_windows=len(cal_decoded_char64),
            cal_decoded_vs_eval_content_overlap=len(eval_overlap),
            cal_decoded_vs_wt2_char64_overlap=len(wt2_overlap),
            held_content_vs_eval_content_overlap=len(content_eval_overlap),
            held_content_vs_wt2_char64_overlap=len(content_wt2_overlap),
            prompt_sha256_overlap=len(held_prompts & eval_prompts),
            text_sha256_overlap=len(held_texts & eval_texts),
            ids_sha256_overlap=len(held_ids_shas & eval_ids_sha),
            conversation_id_overlap=len(held_conv_ids & eval_conv_ids),
        ),
        on_policy=dict(
            status='not_generated' if args.on_policy_bank is None else 'external_bank_used',
            reason=('on-policy generation from NemoChonk-Nano-95B is expensive; this bank '
                    'is a deterministic balanced held-out off-policy placeholder'),
            replacement_hook=dict(
                script='exp_opt/exp_opt146/scripts/step0_data146.py',
                cli='--on-policy-bank <path.jsonl>',
                record_schema=dict(conv_id='str', bucket='int|str', messages='list[dict]',
                                   optional_ids='list[int]', prompt_sha256='str'),
                post_conditions=['zero leakage vs eval_suite + WT2',
                                 '4 balanced buckets x 32 windows x 2048 tokens',
                                 'record generator model/revision/seed/temperature in manifest'],
                on_policy_meta=on_policy_meta,
            ),
        ),
    )
    (CAL_DIR / 'manifest146.json').write_text(json.dumps(cal_man, indent=2, sort_keys=True))
    print(f'cal: shape {cal_buckets.shape}, buckets cycles '
          f'{ {b: cycles[b]["repeats"] for b in BUCKET_NAMES} }', flush=True)

    # ------------------------------------------------------------------ summary result row
    free_end = disk_free_gib()
    assert free_end >= 15.0, f'disk free fell below 15 GiB: {free_end}'
    rec = dict(
        kind='step0_data146',
        eval_conversations=len(eval_rows),
        eval_assistant_tokens=total_a,
        eval_total_tokens=total_t,
        eval_domains={k: dict(v) for k, v in per_dom.items()},
        eval_suite_file=str(epath.relative_to(EXP)),
        eval_suite_sha256=eman['suite_sha256'],
        eval_manifest_sha256=sha256_file(EVAL_DIR / 'manifest146.json'),
        wt2_windows=WT2_NWIN, wt2_window_len=WT2_WIN,
        wt2_tokens=wman['total_tokens'],
        wt2_scored_tokens=wman['scored_positions']['total_scored'],
        wt2_tokens_sha256=wman['tokens_sha256'],
        wt2_parquet_sha256=wman['source_parquet_sha256'],
        wt2_raw_text_sha256=wman['raw_text_sha256'],
        wt2_manifest_sha256=sha256_file(WT2_DIR / 'manifest146.json'),
        cal_buckets=BUCKET_NAMES,
        cal_windows_per_bucket=CAL_NWIN, cal_window_len=CAL_WIN,
        cal_shape=list(cal_buckets.shape),
        cal_tokens=int(cal_buckets.size),
        cal_tokens_sha256=tokens_sha,
        cal_bucket_cycles={b: cycles[b]['repeats'] for b in BUCKET_NAMES},
        cal_unique_tokens={b: cycles[b]['unique_tokens'] for b in BUCKET_NAMES},
        cal_manifest_sha256=sha256_file(CAL_DIR / 'manifest146.json'),
        cal_npz_sha256=sha256_file(npz_path),
        held_out_conversations=len(manifest_convs),
        skipped_leakage=len(skipped),
        zero_leakage=True,
        leakage_audit=cal_man['leakage_audit'],
        tokenizer_files_sha256=tok_sha,
        calibration_source=cal_source,
        disk_free_gib_start=free_start,
        disk_free_gib_end=free_end,
        wall_s=round(time.time() - t0, 2),
    )
    out = RES / 'step0_data146.jsonl'
    out.write_text(json.dumps(rec, sort_keys=True) + '\n')
    print('STEP0_DATA146 DONE', json.dumps({k: rec[k] for k in (
        'eval_assistant_tokens', 'eval_total_tokens', 'wt2_tokens', 'cal_tokens',
        'cal_shape', 'skipped_leakage', 'zero_leakage', 'wall_s')}, sort_keys=True),
        flush=True)


if __name__ == '__main__':
    main()
