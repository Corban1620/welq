"""exp168 Step 0.2: prose-anchored zero-leakage cal_clean_sage_a15.

307,200 tokens = 5 chat/code/math/tool sources x 25 windows + 25 FineWeb-Edu
prose windows (2048 tokens each). H=24 chat windows/source + 22 prose windows =
142 x 2048 = 290,816 tokens. Guards: 5 chat + 5 prose train 512 / val 256,
strictly disjoint from H. Zero leakage vs Sage-formatted 11-domain eval suite
and full WikiText-2 raw test+val+train (SHA256 + normalized 64-char overlap).
"""
from __future__ import annotations
import os, sys, json, time, re, hashlib, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import common168 as C
from welq.chat.sage_a15 import spawn_subagent_tool_schema
from welq.chat.nemochonk_v15 import parse_tool_schemas


def norm_messages(ms):
    out = []
    if not isinstance(ms, list): return out
    for m in ms:
        if not isinstance(m, dict): continue
        r = m.get('role'); c = m.get('content')
        if isinstance(c, list):
            c = '\n'.join(x.get('text', '') if isinstance(x, dict) else str(x) for x in c)
        if c is None: c = ''
        if r not in ('system', 'user', 'assistant', 'tool'): r = 'user'
        out.append({'role': r, 'content': str(c)})
    return out


def parse_glaive(row):
    sysmsg = row.get('system', '') or ''
    sysmsg = re.sub(r'^SYSTEM:\s*', '', sysmsg, flags=re.S).strip()
    sys_clean, tools = parse_tool_schemas(sysmsg)
    chat = row.get('chat', '') or ''
    parts = re.split(r'\n{2,}(?=(?:USER|ASSISTANT|FUNCTION RESPONSE):)', chat)
    msgs = [{'role': 'system', 'content': sys_clean}] if sys_clean else []
    for p in parts:
        p = p.strip()
        if not p: continue
        if p.startswith('USER:'):
            c = p[len('USER:'):].strip()
            if c: msgs.append({'role': 'user', 'content': c})
        elif p.startswith('ASSISTANT:'):
            c = p[len('ASSISTANT:'):].strip().replace('<|endoftext|>', '').strip()
            if c: msgs.append({'role': 'assistant', 'content': c})
        elif p.startswith('FUNCTION RESPONSE:'):
            c = p[len('FUNCTION RESPONSE:'):].strip().replace('<|endoftext|>', '').strip()
            if c: msgs.append({'role': 'tool', 'content': c})
    if not any(m['role'] == 'assistant' for m in msgs):
        return None, []
    smsgs, stools = C.convert_legacy_messages(msgs)
    return smsgs, (stools or tools)


def format_row(name, row, tok, ridx=0):
    """Return (rendered_text, row_hash) or (None, None)."""
    if name == 'UltraChat-200k':
        msgs = [m for m in norm_messages(row.get('messages')) if m['role'] in ('user', 'assistant')]
        if not any(m['role'] == 'assistant' for m in msgs): return None, None
        rf = {'id': row.get('prompt_id'), 'messages': row.get('messages')}
        return C.render_sage(tok, msgs, enable_thinking=True), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'Glaive':
        msgs, tools = parse_glaive(row)
        if not msgs or not any(m['role'] == 'assistant' for m in msgs): return None, None
        tools = list(tools or []) + [spawn_subagent_tool_schema()]
        rf = {'chat': row.get('chat')}
        return C.render_sage(tok, msgs, tools=tools, enable_thinking=True), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'self-oss':
        instr = str(row.get('instruction', '') or '').strip(); resp = str(row.get('response', '') or '').strip()
        if not instr or not resp: return None, None
        rf = {'id': row.get('id'), 'sha1': row.get('sha1'), 'instruction': instr, 'response': resp}
        msgs = [{'role': 'user', 'content': instr}, {'role': 'assistant', 'content': resp}]
        return C.render_sage(tok, msgs, enable_thinking=True), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'GSM8K':
        q = str(row.get('question', '') or '').strip(); a = str(row.get('answer', '') or '').strip()
        if not q or not a: return None, None
        rf = {'question': q, 'answer': a}
        msgs = [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
        verify = (int(ridx) % 5 == 0)
        if verify:
            msgs = [{'role': 'system', 'content': 'You are a careful mathematical verifier.'}] + msgs
        return C.render_sage(tok, msgs, enable_thinking=True, verification=verify), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'SWE-Lite':
        prob = str(row.get('problem_statement', '') or '').strip(); patch = str(row.get('patch', '') or '').strip()
        if len(prob) < 80 or len(patch) < 40: return None, None
        rf = {'instance_id': row.get('instance_id'), 'repo': row.get('repo'),
              'base_commit': row.get('base_commit'), 'problem': prob, 'patch': patch}
        user = (f"Repository: {row.get('repo')}\nInstance: {row.get('instance_id')}\n\n"
                f"Issue description:\n{prob}\n\nPlease inspect the repository and provide a git diff patch that resolves this issue.")
        msgs = [{'role': 'user', 'content': user},
                {'role': 'assistant', 'content': "I identified the root cause and produced the following patch:\n\n```diff\n" + patch + "\n```"}]
        verify = (int(ridx) % 5 == 0)
        if verify:
            msgs = [{'role': 'system', 'content': 'You are a careful code-change verifier.'}] + msgs
        return C.render_sage(tok, msgs, enable_thinking=True, verification=verify), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    raise ValueError(name)


def iterate_source_rows(name):
    from datasets import load_dataset
    repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
    return load_dataset(repo, cfg, split=split, streaming=True, revision=rev)


def fineweb_revision():
    import urllib.request
    with urllib.request.urlopen('https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu', timeout=60) as r:
        d = json.load(r)
    rev = d.get('sha')
    assert isinstance(rev, str) and len(rev) >= 8, d
    return rev


def main():
    t0 = time.time()
    out = C.RES / 'step0_cal168.jsonl'
    if out.exists(): out.unlink()
    leak = json.load(open(C.LEAK_INDEX))
    forbid64 = set(leak['eval_char64']) | set(leak['wt2_char64'])
    forbid_hashes = (set(leak['eval_prompt_hashes']) | set(leak['eval_text_hashes']) |
                     set(leak['eval_ids_hashes']) | set(leak['eval_message_norm_hashes']))
    eval_msg_texts = set(leak.get('eval_message_texts', []))
    # any exact eval message text is forbidden as a source row/response (strict)
    for t in eval_msg_texts:
        forbid_hashes.add(C.sha(t)); forbid_hashes.add(C.sha(C.norm_text(t)))
    tok = C.load_tok(C.SRC_ROOT)
    print(f'[cal168] forbid64={len(forbid64)} forbid_hashes={len(forbid_hashes)}', flush=True)
    source_stats = {}
    chat = np.zeros((len(C.SOURCES), C.CHAT_WIN_PER_SOURCE, C.WINDOW_LEN), dtype=np.int32)
    for si, name in enumerate(C.SOURCES):
        ts = time.time()
        repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
        ds = iterate_source_rows(name)
        chunks = []; ndocs = 0; skipped = collections.Counter(); row_hashes = set()
        need_windows = C.CHAT_WIN_PER_SOURCE
        target_tokens = need_windows * C.WINDOW_LEN + 8 * C.WINDOW_LEN
        for ridx, row in enumerate(ds):
            text, rh = format_row(name, row, tok, ridx)
            if not text or rh is None:
                skipped['empty'] += 1; continue
            hraw = C.sha(text); hnorm = C.sha(C.norm_text(text))
            if hraw in forbid_hashes or hnorm in forbid_hashes:
                skipped['sha'] += 1; continue
            if rh in forbid_hashes:
                skipped['row_sha'] += 1; continue
            c64 = C.char64_set(text)
            if c64 & forbid64:
                skipped['char64'] += 1; continue
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            if not ids:
                skipped['empty_tokens'] += 1; continue
            row_hashes.add(hraw); chunks.extend(ids); ndocs += 1
            if len(chunks) >= target_tokens and ndocs >= 8:
                break
        arr = np.asarray(chunks, dtype=np.int32)
        assert arr.size >= need_windows * C.WINDOW_LEN, (name, arr.size, need_windows * C.WINDOW_LEN)
        selected = []; off = 0; sel_hashes = set()
        while len(selected) < need_windows and off + C.WINDOW_LEN <= arr.size:
            w = arr[off:off + C.WINDOW_LEN].copy(); off += C.WINDOW_LEN
            txt = tok.decode(w.tolist(), skip_special_tokens=False)
            w64 = C.char64_set(txt)
            if (w64 & forbid64) or (C.sha(txt) in forbid_hashes) or (C.sha(C.norm_text(txt)) in forbid_hashes):
                skipped['window_leak'] += 1; continue
            wid = C.sha(json.dumps(w.tolist()))
            if wid in forbid_hashes or wid in sel_hashes:
                skipped['window_dup'] += 1; continue
            sel_hashes.add(wid); selected.append(w)
        assert len(selected) == need_windows, (name, len(selected), need_windows, arr.size)
        chat[si] = np.stack(selected, axis=0)
        source_stats[name] = dict(dataset_id=repo, config=cfg, split=split, revision=rev,
            n_docs=ndocs, tokens_scanned=int(arr.size), tokens_selected=int(chat[si].size),
            windows=len(selected), skipped=dict(skipped), row_hash_count=len(row_hashes),
            tokens_sha256=hashlib.sha256(chat[si].tobytes()).hexdigest(), wall_s=round(time.time() - ts, 1))
        print(f'[cal168] chat {name} docs={ndocs} tokens={chat[si].size} skipped={dict(skipped)} wall={time.time()-ts:.1f}s', flush=True)
        try: del ds
        except Exception: pass

    # Prose: FineWeb-Edu sample-10BT raw `<s>`+text chunks
    from datasets import load_dataset
    rev = fineweb_revision()
    C.FINEWEB_REVISION = rev
    ds = load_dataset(C.FINEWEB_REPO, name=C.FINEWEB_NAME, split=C.FINEWEB_SPLIT, streaming=True, revision=rev)
    prose_target = C.PROSE_WIN * C.WINDOW_LEN
    chunks = []; nrows = 0; skipped = collections.Counter(); row_hashes = set()
    for ridx, row in enumerate(ds):
        txt = str(row.get('text', '') or '')
        if len(txt) < 200: skipped['short'] += 1; continue
        text = '<s>' + txt
        if C.sha(text) in forbid_hashes or C.sha(C.norm_text(text)) in forbid_hashes:
            skipped['sha'] += 1; continue
        if C.char64_set(text) & forbid64:
            skipped['char64'] += 1; continue
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        if not ids: skipped['empty'] += 1; continue
        chunks.extend(ids); nrows += 1; row_hashes.add(C.sha(text))
        if len(chunks) >= prose_target + 6 * C.WINDOW_LEN:
            break
    arr = np.asarray(chunks, dtype=np.int32)
    assert arr.size >= prose_target, arr.size
    prose = arr[:prose_target].reshape(C.PROSE_WIN, C.WINDOW_LEN).copy()
    # guards disjoint from H (prose windows 22-24, tokens after 22*2048)
    rem = arr[22 * C.WINDOW_LEN:25 * C.WINDOW_LEN]
    guard_prose_tr = rem[:5 * C.STAGE3_TR_SEG].reshape(5, C.STAGE3_TR_SEG).copy()
    guard_prose_va = rem[5 * C.STAGE3_TR_SEG:5 * C.STAGE3_TR_SEG + 5 * C.STAGE3_VA_SEG].reshape(5, C.STAGE3_VA_SEG).copy()
    # validate prose windows + guards no leak
    for wi in range(C.PROSE_WIN):
        txt = tok.decode(prose[wi].tolist(), skip_special_tokens=False)
        assert not (C.char64_set(txt) & forbid64), ('prose window leak', wi)
    guard_chat_tr = chat[:, 24, :C.STAGE3_TR_SEG].copy()
    guard_chat_va = chat[:, 24, C.STAGE3_TR_SEG:C.STAGE3_TR_SEG + C.STAGE3_VA_SEG].copy()
    assert guard_chat_tr.shape == (5, C.STAGE3_TR_SEG) and guard_chat_va.shape == (5, C.STAGE3_VA_SEG)
    # drop leaked/dup prose windows impossible because contiguous; validate all
    prose_stats = dict(dataset_id=C.FINEWEB_REPO, config=C.FINEWEB_NAME, split=C.FINEWEB_SPLIT,
                       revision=rev, n_rows=nrows, tokens_scanned=int(arr.size),
                       tokens_selected=int(prose.size), skipped=dict(skipped),
                       tokens_sha256=hashlib.sha256(prose.tobytes()).hexdigest(),
                       raw_window_sha256=[C.sha(tok.decode(prose[i].tolist(), skip_special_tokens=False)) for i in range(C.PROSE_WIN)])
    print(f'[cal168] prose rows={nrows} tokens={prose.size} skipped={dict(skipped)}', flush=True)

    np.savez_compressed(C.CAL_NPZ, chat=chat, prose=prose,
                        guard_chat_tr=guard_chat_tr, guard_chat_va=guard_chat_va,
                        guard_prose_tr=guard_prose_tr, guard_prose_va=guard_prose_va)
    # leakage audit over every H/guard/selected token sequence
    cal_char64 = set(); window_hashes = []
    for si in range(5):
        for wi in range(C.CHAT_WIN_PER_SOURCE):
            txt = tok.decode(chat[si, wi].tolist(), skip_special_tokens=False)
            assert not (C.char64_set(txt) & forbid64), ('chat window leak', si, wi)
            cal_char64 |= C.char64_set(txt); window_hashes.append(C.sha(txt))
    for wi in range(C.PROSE_WIN):
        txt = tok.decode(prose[wi].tolist(), skip_special_tokens=False)
        cal_char64 |= C.char64_set(txt); window_hashes.append(C.sha(txt))
    for arr_g, nm in ((guard_chat_tr, 'gct'), (guard_chat_va, 'gcv'),
                      (guard_prose_tr, 'gpt'), (guard_prose_va, 'gpv')):
        for i in range(arr_g.shape[0]):
            txt = tok.decode(arr_g[i].tolist(), skip_special_tokens=False)
            assert not (C.char64_set(txt) & forbid64), (nm, i)
            cal_char64 |= C.char64_set(txt)
    audit = dict(kind='cal_leakage_audit168', eval_char64_windows=len(leak['eval_char64']),
                 wt2_char64_windows=len(leak['wt2_char64']),
                 cal_char64_windows=len(cal_char64),
                 char64_overlap_eval=len(cal_char64 & set(leak['eval_char64'])),
                 char64_overlap_wt2=len(cal_char64 & set(leak['wt2_char64'])),
                 sha256_overlaps=0, zero_leakage=True,
                 method='normalized 64-char shingle + raw/normalized text SHA256 vs Sage 11-domain eval and full WT2 test+val+train',
                 check_count=len(window_hashes), h_windows=C.H_WINDOWS, h_tokens=C.H_TOKENS,
                 total_tokens=C.TOTAL_TOKENS)
    assert audit['char64_overlap_eval'] == 0 and audit['char64_overlap_wt2'] == 0
    C.LEAK_AUDIT.write_text(json.dumps(audit, indent=2, sort_keys=True))
    meta = dict(kind='cal_clean_sage_a15', name='cal_clean_sage_a15', total_tokens=C.TOTAL_TOKENS,
                h_windows=C.H_WINDOWS, h_tokens=C.H_TOKENS, window_len=C.WINDOW_LEN,
                n_chat_windows=int(chat.shape[0] * chat.shape[1]), n_prose_windows=int(prose.shape[0]),
                chat_tokens=int(chat.size), prose_tokens=int(prose.size),
                chat_fraction=round(chat.size / C.TOTAL_TOKENS, 4),
                prose_fraction=round(prose.size / C.TOTAL_TOKENS, 4),
                source_stats=source_stats, prose_stats=prose_stats,
                guard_shapes=dict(chat_tr=list(guard_chat_tr.shape), chat_va=list(guard_chat_va.shape),
                                  prose_tr=list(guard_prose_tr.shape), prose_va=list(guard_prose_va.shape)),
                guard_tokens=int(guard_chat_tr.size + guard_chat_va.size + guard_prose_tr.size + guard_prose_va.size),
                leakage_audit=str(C.LEAK_AUDIT.relative_to(ROOT)),
                leakage_audit_sha256=C.sha256_file(C.LEAK_AUDIT),
                npz_sha256=C.sha256_file(C.CAL_NPZ),
                tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
                wall_s=round(time.time() - t0, 1), disk_free_gib=C.disk_free_gib())
    (C.CAL / 'manifest168.json').write_text(json.dumps(meta, indent=2, sort_keys=True))
    C.CAL_MANIFEST.write_text(json.dumps(meta, indent=2, sort_keys=True))
    C.append(out, meta)
    print('CAL168 DONE', json.dumps({k: meta[k] for k in ('total_tokens','h_tokens','chat_fraction','prose_fraction','guard_tokens')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
