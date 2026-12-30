"""exp162 Step 0: prose-anchored zero-leakage cal_clean_nemochonk_v2.

Mixture: 82-85% canonical Mistral-v15 chat/tool/code/math from the exact
5-source exp159 mix (25 windows/source = 125 windows) + 15-18% raw
FineWeb-Edu (`sample-10BT`) `<s>` + text prose (25 windows) = 307,200 tokens.
H uses 24 chat windows/source + 22 prose windows = 142 x 2048 = 290,816 tokens.
Held-out guards (disjoint from H): chat train 5x512 + chat val 5x256 at window 24;
prose train 5x512 + prose val 5x256 carved from prose windows 22-24.

Strict zero leakage: 0 SHA256 matches and 0 normalized 64-char overlaps against
the 42-conv 11-domain eval suite AND full WikiText-2 raw test+validation+train.
"""
from __future__ import annotations
import os, sys, json, time, re, hashlib, urllib.request, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import common162 as C


def parse_glaive(row):
    from welq.chat.nemochonk_v15 import parse_tool_schemas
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
    return msgs, tools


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


def iterate_source_rows(name):
    from datasets import load_dataset
    repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
    return load_dataset(repo, cfg, split=split, streaming=True, revision=rev)


def format_row(name, row, tok):
    if name == 'UltraChat-200k':
        msgs = [m for m in norm_messages(row.get('messages')) if m['role'] in ('user', 'assistant')]
        if not any(m['role'] == 'assistant' for m in msgs): return None, None
        rf = {'id': row.get('prompt_id'), 'messages': row.get('messages')}
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'Glaive':
        msgs, tools = parse_glaive(row)
        if not msgs or not any(m['role'] == 'assistant' for m in msgs): return None, None
        rf = {'chat': row.get('chat')}
        return C.render_nemochonk(tok, msgs, extra_tools=tools), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'self-oss':
        instr = str(row.get('instruction', '') or '').strip(); resp = str(row.get('response', '') or '').strip()
        if not instr or not resp: return None, None
        rf = {'id': row.get('id'), 'sha1': row.get('sha1'), 'instruction': instr, 'response': resp}
        msgs = [{'role': 'user', 'content': instr}, {'role': 'assistant', 'content': resp}]
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'GSM8K':
        q = str(row.get('question', '') or '').strip(); a = str(row.get('answer', '') or '').strip()
        if not q or not a: return None, None
        rf = {'question': q, 'answer': a}
        msgs = [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'SWE-Lite':
        prob = str(row.get('problem_statement', '') or '').strip(); patch = str(row.get('patch', '') or '').strip()
        if len(prob) < 80 or len(patch) < 40: return None, None
        rf = {'instance_id': row.get('instance_id'), 'repo': row.get('repo'),
              'base_commit': row.get('base_commit'), 'problem': prob, 'patch': patch}
        user = (f"Repository: {row.get('repo')}\nInstance: {row.get('instance_id')}\n\n"
                f"Issue description:\n{prob}\n\nPlease inspect the repository and provide a git diff patch that resolves this issue.")
        msgs = [{'role': 'user', 'content': user},
                {'role': 'assistant', 'content': "I identified the root cause and produced the following patch:\n\n```diff\n" + patch + "\n```"}]
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    raise ValueError(name)


def fineweb_revision():
    with urllib.request.urlopen('https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu', timeout=60) as r:
        d = json.load(r)
    rev = d.get('sha')
    assert isinstance(rev, str) and len(rev) >= 8, d
    return rev


def main():
    t0 = time.time()
    out = C.RES / 'step0_cal162.jsonl'; out.unlink(missing_ok=True)
    leak = json.load(open(C.LEAK_INDEX))
    forbid64 = set(leak['eval_char64']) | set(leak['wt2_char64'])
    forbid_hashes = (set(leak['eval_prompt_hashes']) | set(leak['eval_text_hashes']) |
                     set(leak['eval_ids_hashes']) | set(leak['wt2_row_hashes']) |
                     set(leak.get('eval_message_norm_hashes', [])))
    man = json.load(open(C.MIA11_MANIFEST))
    man_row_hashes = set()
    for src in man.get('sources', {}).values():
        if isinstance(src, dict):
            for rr in src.get('rows', []) or []:
                if isinstance(rr, dict) and rr.get('sha256'):
                    man_row_hashes.add(rr['sha256'])
    tok = C.load_tok(C.SRC_ROOT)
    print(f'[cal162] forbid64={len(forbid64)} forbid_hashes={len(forbid_hashes)}', flush=True)
    source_stats = {}; http_status = {}
    chat = np.zeros((len(C.SOURCES), C.CHAT_WIN_PER_SOURCE, C.WINDOW_LEN), dtype=np.int32)
    for name in C.SOURCES:
        repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/README.md'
        with urllib.request.urlopen(url, timeout=60) as r:
            http_status[name] = int(getattr(r, 'status', r.getcode()))
            assert http_status[name] == 200, (name, http_status[name])
    print('[cal162] pinned chat HTTP-200 sources verified', http_status, flush=True)
    for si, name in enumerate(C.SOURCES):
        ts = time.time()
        repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
        ds = iterate_source_rows(name)
        chunks = []; ndocs = 0; skipped = collections.Counter(); row_hashes = set()
        need_windows = C.CHAT_WIN_PER_SOURCE
        target_tokens = need_windows * C.WINDOW_LEN + 6 * C.WINDOW_LEN
        for ridx, row in enumerate(ds):
            text, rh = format_row(name, row, tok)
            if not text or rh is None:
                skipped['empty'] += 1; continue
            if rh in man_row_hashes:
                skipped['manifest_row_sha'] += 1; continue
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
        selected = []; off = 0
        while len(selected) < need_windows and off + C.WINDOW_LEN <= arr.size:
            w = arr[off:off + C.WINDOW_LEN].copy(); off += C.WINDOW_LEN
            ids = w.tolist(); txt = tok.decode(ids, skip_special_tokens=False)
            w64 = C.char64_set(txt)
            if (w64 & forbid64) or (C.sha(txt) in forbid_hashes) or (C.sha(C.norm_text(txt)) in forbid_hashes):
                skipped['window_leak'] += 1; continue
            id_sha = C.sha(json.dumps(ids))
            if id_sha in forbid_hashes or id_sha in {C.sha(json.dumps([int(x) for x in ww])) for ww in selected}:
                skipped['window_dup'] += 1; continue
            selected.append(w)
        assert len(selected) == need_windows, (name, len(selected), need_windows, arr.size)
        chat[si] = np.stack(selected, axis=0)
        source_stats[name] = dict(dataset_id=repo, config=cfg, split=split, revision=rev,
            http_status=http_status[name], n_docs=ndocs, tokens_scanned=int(arr.size),
            tokens_selected=int(chat[si].size), windows=len(selected), skipped=dict(skipped),
            row_hash_count=len(row_hashes),
            tokens_sha256=hashlib.sha256(chat[si].tobytes()).hexdigest(),
            window_hashes=[C.sha(tok.decode(chat[si, wi].tolist(), skip_special_tokens=False))
                           for wi in range(need_windows)],
            wall_s=round(time.time() - ts, 1))
        print(f'[cal162] chat {name} docs={ndocs} tokens={chat[si].size} skipped={dict(skipped)} wall={time.time()-ts:.1f}s', flush=True)
        try: del ds
        except Exception: pass
    # --- prose: FineWeb-Edu sample-10BT, raw '<s>' + text blocks ---
    rev = fineweb_revision()
    C.FINEWEB_REVISION = rev
    url = f'https://huggingface.co/datasets/{C.FINEWEB_REPO}/resolve/{rev}/README.md'
    with urllib.request.urlopen(url, timeout=60) as r:
        fw_http = int(getattr(r, 'status', r.getcode())); assert fw_http == 200, fw_http
    print(f'[cal162] FineWeb-Edu pinned revision={rev} http={fw_http}', flush=True)
    from datasets import load_dataset
    ds = load_dataset(C.FINEWEB_REPO, name=C.FINEWEB_NAME, split=C.FINEWEB_SPLIT,
                      streaming=True, revision=rev)
    ts = time.time(); chunks = []; ndocs = 0; skipped = collections.Counter(); fw_row_hashes = set()
    need_windows = C.PROSE_WIN; target_tokens = need_windows * C.WINDOW_LEN + 12 * C.WINDOW_LEN
    for ridx, row in enumerate(ds):
        raw = str(row.get('text', '') or '').strip()
        if len(raw) < 80:
            skipped['short'] += 1; continue
        text = '<s>' + raw
        rh = C.sha(json.dumps({'id': row.get('id'), 'url': row.get('url'), 'text': raw},
                              sort_keys=True, ensure_ascii=False))
        if rh in man_row_hashes or rh in forbid_hashes:
            skipped['row_sha'] += 1; continue
        hraw = C.sha(text); hnorm = C.sha(C.norm_text(text))
        if hraw in forbid_hashes or hnorm in forbid_hashes:
            skipped['sha'] += 1; continue
        if C.char64_set(text) & forbid64:
            skipped['char64'] += 1; continue
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        if not ids:
            skipped['empty_tokens'] += 1; continue
        fw_row_hashes.add(hraw); chunks.extend(ids); ndocs += 1
        if len(chunks) >= target_tokens and ndocs >= 8:
            break
    arr = np.asarray(chunks, dtype=np.int32)
    assert arr.size >= need_windows * C.WINDOW_LEN, ('FineWeb', arr.size, need_windows * C.WINDOW_LEN)
    prose_sel = []; off = 0
    while len(prose_sel) < need_windows and off + C.WINDOW_LEN <= arr.size:
        w = arr[off:off + C.WINDOW_LEN].copy(); off += C.WINDOW_LEN
        ids = w.tolist(); txt = tok.decode(ids, skip_special_tokens=False)
        if (C.char64_set(txt) & forbid64) or (C.sha(txt) in forbid_hashes) or (C.sha(C.norm_text(txt)) in forbid_hashes):
            skipped['window_leak'] += 1; continue
        id_sha = C.sha(json.dumps(ids))
        if id_sha in forbid_hashes or id_sha in {C.sha(json.dumps([int(x) for x in ww])) for ww in prose_sel}:
            skipped['window_dup'] += 1; continue
        prose_sel.append(w)
    assert len(prose_sel) == need_windows, ('FineWeb', len(prose_sel), need_windows, arr.size)
    prose = np.stack(prose_sel, axis=0)
    prose_stat = dict(dataset_id=C.FINEWEB_REPO, config=C.FINEWEB_NAME, split=C.FINEWEB_SPLIT,
        revision=rev, http_status=fw_http, n_docs=ndocs, tokens_scanned=int(arr.size),
        tokens_selected=int(prose.size), windows=len(prose_sel), skipped=dict(skipped),
        row_hash_count=len(fw_row_hashes), tokens_sha256=hashlib.sha256(prose.tobytes()).hexdigest(),
        window_hashes=[C.sha(tok.decode(prose[wi].tolist(), skip_special_tokens=False))
                       for wi in range(need_windows)],
        formatting="raw '<s>' + text per document, tokenized without chat template; concatenated stream windowed at 2048 tokens",
        wall_s=round(time.time() - ts, 1))
    print(f'[cal162] prose FineWeb-Edu docs={ndocs} tokens={prose.size} skipped={dict(skipped)} wall={time.time()-ts:.1f}s', flush=True)
    try: del ds
    except Exception: pass
    # --- guard splits carved disjoint from H windows ---
    guard_chat_tr = chat[:, C.TRAIN_WIN, :C.STAGE3_TR_SEG].copy()
    guard_chat_va = chat[:, C.VAL_WIN, C.STAGE3_TR_SEG:C.STAGE3_TR_SEG + C.STAGE3_VA_SEG].copy()
    gp = prose[C.PROSE_H_WIN:C.PROSE_H_WIN + 3]  # windows 22,23,24
    guard_prose_tr = np.stack([
        gp[0, 0:512], gp[0, 512:1024], gp[0, 1024:1536], gp[0, 1536:2048], gp[1, 0:512]
    ], axis=0).astype(np.int32)
    guard_prose_va = gp[2, :5 * 256].reshape(5, 256).astype(np.int32)
    assert guard_chat_tr.shape == (5, 512) and guard_chat_va.shape == (5, 256)
    assert guard_prose_tr.shape == (5, 512) and guard_prose_va.shape == (5, 256)
    # strict zero-leakage audit on all 150 public mixture windows (captures H + guards)
    cal_char64 = set(); cal_text_hashes = set(); cal_ids_hashes = set(); win_hash_set = set()
    all_windows = []
    for i in range(chat.shape[0]):
        for wi in range(chat.shape[1]):
            all_windows.append(('chat', i, wi, chat[i, wi]))
    for wi in range(prose.shape[0]):
        all_windows.append(('prose', 0, wi, prose[wi]))
    assert len(all_windows) == C.CHAT_WIN_PER_SOURCE * len(C.SOURCES) + C.PROSE_WIN
    for label, i, wi, win in all_windows:
        ids = [int(x) for x in win.tolist()]
        txt = tok.decode(ids, skip_special_tokens=False)
        c64 = C.char64_set(txt)
        assert not (c64 & forbid64), (label, i, wi, '64-char overlap')
        h = C.sha(txt); hn = C.sha(C.norm_text(txt)); hi = C.sha(json.dumps(ids))
        assert h not in forbid_hashes and hn not in forbid_hashes and hi not in forbid_hashes, (label, i, wi, 'sha overlap')
        assert h not in win_hash_set, (label, i, wi, 'duplicate window')
        assert hi not in cal_ids_hashes, (label, i, wi, 'duplicate ids')
        cal_char64 |= c64; cal_text_hashes.add(h); cal_ids_hashes.add(hi); win_hash_set.add(h)
    assert len(win_hash_set) == C.CHAT_WIN_PER_SOURCE * len(C.SOURCES) + C.PROSE_WIN
    # verify guards are disjoint sequence slices from H windows by construction:
    # chat H uses windows 0..23/source, guards use window 24; prose H uses windows
    # 0..21, guards use windows 22..24. Also verify guard sha hashes are unique.
    assert C.CHAT_H_WIN_PER_SOURCE == 24 and C.TRAIN_WIN == 24 and C.VAL_WIN == 24
    assert C.PROSE_H_WIN == 22 and C.PROSE_WIN == 25
    assert C.STAGE3_TR_SEG + C.STAGE3_VA_SEG <= C.WINDOW_LEN
    guard_hashes = set()
    for g in (guard_chat_tr, guard_chat_va, guard_prose_tr, guard_prose_va):
        for row in g:
            hh = C.sha(json.dumps([int(x) for x in row.tolist()]))
            assert hh not in guard_hashes, 'duplicate guard slice'
            assert hh not in cal_ids_hashes, 'guard slice equals main token window'
            guard_hashes.add(hh)
    # save npz
    np.savez_compressed(C.CAL_NPZ, chat=chat, prose=prose,
                        guard_chat_tr=guard_chat_tr, guard_chat_va=guard_chat_va,
                        guard_prose_tr=guard_prose_tr, guard_prose_va=guard_prose_va)
    tokens_sha = hashlib.sha256(chat.tobytes() + prose.tobytes()).hexdigest()
    per_src_sha = [hashlib.sha256(chat[i].tobytes()).hexdigest() for i in range(len(C.SOURCES))]
    prose_sha = hashlib.sha256(prose.tobytes()).hexdigest()
    # canonical Mistral-v15 control-token counts (chat subset and full mixture)
    ctl_names = ('[THINK]', '[/THINK]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]',
                 '[TOOL_CALLS]', '[ARGS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]',
                 '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]')
    token_audit_chat = {}
    token_audit_all = {}
    all_tokens = np.concatenate([chat.reshape(-1), prose.reshape(-1)])
    for nm in ctl_names:
        tid = int(tok.convert_tokens_to_ids(nm))
        token_audit_chat[nm] = int((chat == tid).sum())
        token_audit_all[nm] = int((all_tokens == tid).sum())
    e159 = json.loads(open(C.EXP159 / 'results/step0_cal159.jsonl').read().strip())
    e159_audit = e159['token_audit']
    ratio = {nm: (token_audit_chat[nm] / max(1, int(e159_audit[nm]))) for nm in ctl_names}
    token_audit = token_audit_all
    per_source_audit = {}
    for si, srcname in enumerate(C.SOURCES):
        per_source_audit[srcname] = {
            nm: int((chat[si] == int(tok.convert_tokens_to_ids(nm))).sum())
            for nm in ('[THINK]', '[/THINK]', '[AVAILABLE_TOOLS]', '[TOOL_CALLS]',
                       '[ARGS]', '[TOOL_RESULTS]')}
    assert token_audit['[THINK]'] > 0 and token_audit['[/THINK]'] == token_audit['[THINK]'], token_audit
    # Fixed 2048-token windows truncate concatenated chat streams at the final source
    # boundary; allow <=0.5% open/close marker skew at those cut points while requiring
    # full-scale canonical control presence and exact tool-result/call pairing.
    ms_open = token_audit['[MODEL_SETTINGS]']; ms_close = token_audit['[/MODEL_SETTINGS]']
    assert ms_open > 0 and ms_close > 0 and abs(ms_open - ms_close) <= max(2, int(0.005 * ms_open)), token_audit
    assert token_audit['[AVAILABLE_TOOLS]'] == token_audit['[/AVAILABLE_TOOLS]'] > 0, token_audit
    assert token_audit['[TOOL_CALLS]'] == token_audit['[ARGS]'] > 0, token_audit
    assert token_audit['[TOOL_RESULTS]'] == token_audit['[/TOOL_RESULTS]'] > 0, token_audit
    token_audit_boundary = dict(model_settings_open=ms_open, model_settings_close=ms_close,
                                delta=ms_open - ms_close,
                                note='fixed-window truncation may split final template marker; <=0.5% allowed')
    # prose `<s>` count audit
    bos_id = int(tok.convert_tokens_to_ids('<s>'))
    prose_bos = int((prose == bos_id).sum())
    assert prose_bos >= C.PROSE_H_WIN, (prose_bos, bos_id)
    eval_man = json.load(open(C.EVAL / 'manifest159.json'))
    wm = json.load(open(C.WT2 / 'manifest159.json'))
    chat_tokens = int(chat.size); prose_tokens = int(prose.size)
    h_tokens = ((C.CHAT_H_WIN_PER_SOURCE * len(C.SOURCES) + C.PROSE_H_WIN) * C.WINDOW_LEN)
    manifest = dict(
        kind='cal_clean_nemochonk_v2_162', name='cal_clean_nemochonk_v2',
        sources=C.SOURCES, source_revisions=C.SOURCE_REVISIONS,
        prose_source=dict(repo=C.FINEWEB_REPO, config=C.FINEWEB_NAME, split=C.FINEWEB_SPLIT,
                          revision=rev, http_status=fw_http, formatting=prose_stat['formatting']),
        shape=dict(chat=list(chat.shape), prose=list(prose.shape),
                   guard_chat_tr=list(guard_chat_tr.shape), guard_chat_va=list(guard_chat_va.shape),
                   guard_prose_tr=list(guard_prose_tr.shape), guard_prose_va=list(guard_prose_va.shape)),
        total_tokens=C.TOTAL_TOKENS, chat_tokens=chat_tokens, prose_tokens=prose_tokens,
        chat_fraction=chat_tokens / C.TOTAL_TOKENS, prose_fraction=prose_tokens / C.TOTAL_TOKENS,
        h_tokens=h_tokens, h_windows=C.H_WINDOWS, chat_h_windows=len(C.SOURCES) * C.CHAT_H_WIN_PER_SOURCE,
        prose_h_windows=C.PROSE_H_WIN, window_len=C.WINDOW_LEN,
        guard_tokens=dict(chat_tr=5 * 512, chat_va=5 * 256, prose_tr=5 * 512, prose_va=5 * 256),
        tokens_sha256=tokens_sha, per_source_sha256=per_src_sha, prose_sha256=prose_sha,
        zero_leakage=True, overlap_char64=0, overlap_sha256=0,
        token_audit=token_audit, token_audit_chat=token_audit_chat,
        token_audit_exp159_reference=e159_audit, token_audit_chat_vs_exp159_ratio=ratio,
        per_source_token_audit=per_source_audit, prose_bos_count=prose_bos,
        token_audit_boundary=token_audit_boundary,
        format_version='nemochonk_mistral_v15_canonical_161',
        leakage_method='normalized 64-char substring sets + raw/normalized/window SHA256 + prompt/text/ids hashes + manifest row hashes vs frozen 42-conv 11-domain eval and full WikiText-2 raw test+validation+train',
        eval_suite_sha256=eval_man['suite_sha256'], wt2_sha256=wm['npz_sha256'],
        wt2_splits=leak['wt2_split_stats'], leak_index_sha256=C.sha256_file(C.LEAK_INDEX),
        tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
        cal_char64_windows=len(cal_char64), eval_char64_windows=len(leak['eval_char64']),
        wt2_char64_windows=len(leak['wt2_char64']),
        source_stats={'chat': source_stats, 'prose': prose_stat},
        generation='static public-source text, zero model rollouts')
    C.CAL_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    audit = dict(kind='cal_leakage_audit162', name='cal_clean_nemochonk_v2',
        zero_leakage=True, overlap_char64=0, overlap_sha256=0,
        total_tokens=C.TOTAL_TOKENS, chat_tokens=chat_tokens, prose_tokens=prose_tokens,
        chat_fraction=chat_tokens / C.TOTAL_TOKENS, prose_fraction=prose_tokens / C.TOTAL_TOKENS,
        h_tokens=h_tokens, h_windows=C.H_WINDOWS, h_prose_fraction=C.PROSE_H_WIN * C.WINDOW_LEN / h_tokens,
        h_chat_tokens=C.CHAT_H_WIN_PER_SOURCE * len(C.SOURCES) * C.WINDOW_LEN,
        h_prose_tokens=C.PROSE_H_WIN * C.WINDOW_LEN,
        cal_val_chat_tokens=5 * 256, cal_val_prose_tokens=5 * 256,
        cal_tr_chat_tokens=5 * 512, cal_tr_prose_tokens=5 * 512,
        guard_disjoint_from_h=True,
        eval_char64_windows=len(leak['eval_char64']),
        wt2_char64_windows=len(leak['wt2_char64']),
        wt2_split_stats=leak['wt2_split_stats'],
        cal_char64_windows=len(cal_char64),
        eval_suite_sha256=eval_man['suite_sha256'], wt2_sha256=wm['npz_sha256'],
        tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
        tokens_sha256=tokens_sha,
        cal_npz_sha256=C.sha256_file(C.CAL_NPZ),
        manifest_sha256=C.sha256_file(C.CAL_MANIFEST),
        token_audit=token_audit, token_audit_chat=token_audit_chat,
        token_audit_exp159_reference=e159_audit,
        token_audit_chat_vs_exp159_ratio=ratio,
        token_audit_boundary=token_audit_boundary,
        prose_bos_count=prose_bos,
        sources=C.SOURCES, prose_source=manifest['prose_source'],
        http_status=http_status, source_stats=source_stats, prose_stat={k: v for k, v in prose_stat.items() if k != 'window_hashes'},
        leakage_method=manifest['leakage_method'],
        wall_s=round(time.time() - t0, 1))
    C.LEAK_AUDIT.write_text(json.dumps(audit, indent=2, sort_keys=True))
    rec = dict(kind='step0_cal162', cal_path=str(C.CAL_NPZ),
               manifest_path=str(C.CAL_MANIFEST), audit_path=str(C.LEAK_AUDIT),
               total_tokens=C.TOTAL_TOKENS, chat_tokens=chat_tokens, prose_tokens=prose_tokens,
               chat_fraction=chat_tokens / C.TOTAL_TOKENS, prose_fraction=prose_tokens / C.TOTAL_TOKENS,
               h_tokens=h_tokens, h_windows=C.H_WINDOWS, h_prose_fraction=C.PROSE_H_WIN * C.WINDOW_LEN / h_tokens,
               guard_tokens=5120 + 1280 + 5120 + 1280,
               cal_val_chat_tokens=1280, cal_val_prose_tokens=1280,
               zero_leakage=True, overlap_char64=0, overlap_sha256=0,
               cal_char64_windows=len(cal_char64), eval_char64_windows=len(leak['eval_char64']),
               wt2_char64_windows=len(leak['wt2_char64']),
               token_audit=token_audit, token_audit_chat=token_audit_chat,
               token_audit_chat_vs_exp159_ratio=ratio, token_audit_boundary=token_audit_boundary,
               prose_bos_count=prose_bos,
               tokens_sha256=tokens_sha, per_source_sha256=per_src_sha, prose_sha256=prose_sha,
               cal_npz_sha256=C.sha256_file(C.CAL_NPZ), manifest_sha256=C.sha256_file(C.CAL_MANIFEST),
               audit_sha256=C.sha256_file(C.LEAK_AUDIT),
               sources=C.SOURCES, prose_source=manifest['prose_source'],
               http_status=http_status, prose_http_status=fw_http,
               source_stats={k: {kk: vv for kk, vv in v.items() if kk != 'window_hashes'}
                             for k, v in source_stats.items()},
               prose_stat={k: v for k, v in prose_stat.items() if k != 'window_hashes'},
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('CAL_CLEAN_V2_162 DONE', json.dumps({k: rec[k] for k in (
        'total_tokens','chat_tokens','prose_tokens','chat_fraction','prose_fraction','h_tokens',
        'h_prose_fraction','zero_leakage','cal_char64_windows','wt2_char64_windows','wall_s')}, sort_keys=True), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
