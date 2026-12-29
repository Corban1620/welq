"""exp159 Step 1: fresh zero-leakage 5-source public calibration cal_clean_nemochonk.

Builds 5 source-balanced blocks from the pinned public datasets (no model rollout,
no greedy v146 self-generation):
  UltraChat-200k  8049631c  HuggingFaceH4/ultrachat_200k (train_sft)
  Glaive          e7f4b645  glaiveai/glaive-function-calling-v2 (train)
  self-oss        356bb069  bigcode/self-oss-instruct-sc2-exec-filter-50k (train)
  GSM8K           740312ad  openai/gsm8k main/train
  SWE-Lite        6ec7bb89  princeton-nlp/SWE-bench_Lite (test)
Each source supplies 28 x 2048 = 57,344 tokens: windows 0..25 are used directly for
H = X^T X (266,240 tokens >= 262,144), window 26 is stage3/final-norm train and
window 27 held-out calibration val.  Strict zero overlap asserted against the
42-conv 11-domain eval suite and WT2 32x2048: normalized 64-char shingles,
raw/normalized/window SHA256 hashes, prompt/text/ids hashes, row hashes.
"""
from __future__ import annotations
import os, sys, json, time, re, hashlib, argparse, urllib.request, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt159/scripts')]
import numpy as np
import common159 as C


def parse_glaive(row):
    """Parse legacy Glaive text into canonical raw messages + wrapped tools.

    Tool schemas in the legacy system prompt are extracted into [AVAILABLE_TOOLS];
    assistant <functioncall> text is kept for the canonical loader to rewrite as
    native tool_calls; FUNCTION RESPONSE blocks become role='tool' messages.
    """
    from welq.eval.nemochonk_chat import parse_tool_schemas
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
    ds = load_dataset(repo, cfg, split=split, streaming=True, revision=rev)
    return ds


def format_row(name, row, tok):
    """Return (text, row_hash) or (None, None)."""
    if name == 'UltraChat-200k':
        msgs = [m for m in norm_messages(row.get('messages')) if m['role'] in ('user', 'assistant')]
        if not any(m['role'] == 'assistant' for m in msgs): return None, None
        rf = {'id': row.get('prompt_id'), 'messages': row.get('messages')}
        text = C.render_nemochonk(tok, msgs)
        return text, C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'Glaive':
        msgs, tools = parse_glaive(row)
        if not msgs: return None, None
        if not any(m['role'] == 'assistant' for m in msgs): return None, None
        rf = {'chat': row.get('chat')}
        text = C.render_nemochonk(tok, msgs, extra_tools=tools)
        return text, C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'self-oss':
        instr = str(row.get('instruction', '') or '').strip()
        resp = str(row.get('response', '') or '').strip()
        if not instr or not resp: return None, None
        rf = {'id': row.get('id'), 'sha1': row.get('sha1'), 'instruction': instr, 'response': resp}
        msgs = [{'role': 'user', 'content': instr}, {'role': 'assistant', 'content': resp}]
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'GSM8K':
        q = str(row.get('question', '') or '').strip()
        a = str(row.get('answer', '') or '').strip()
        if not q or not a: return None, None
        rf = {'question': q, 'answer': a}
        msgs = [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    if name == 'SWE-Lite':
        prob = str(row.get('problem_statement', '') or '').strip()
        patch = str(row.get('patch', '') or '').strip()
        if len(prob) < 80 or len(patch) < 40: return None, None
        rf = {'instance_id': row.get('instance_id'), 'repo': row.get('repo'),
              'base_commit': row.get('base_commit'), 'problem': prob, 'patch': patch}
        user = (f"Repository: {row.get('repo')}\nInstance: {row.get('instance_id')}\n\n"
                f"Issue description:\n{prob}\n\nPlease inspect the repository and provide a git diff patch that resolves this issue.")
        msgs = [{'role': 'user', 'content': user},
                {'role': 'assistant', 'content': "I identified the root cause and produced the following patch:\n\n```diff\n" + patch + "\n```"}]
        return C.render_nemochonk(tok, msgs), C.sha(json.dumps(rf, sort_keys=True, ensure_ascii=False))
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    t0 = time.time()
    out = C.RES / 'step0_cal159.jsonl'; out.unlink(missing_ok=True)
    C.CAL.mkdir(parents=True, exist_ok=True)
    leak = json.load(open(C.EVAL / 'leak_index159.json'))
    forbid64 = set(leak['eval_char64']) | set(leak['wt2_char64'])
    forbid_hashes = (set(leak['eval_prompt_hashes']) | set(leak['eval_text_hashes']) |
                     set(leak['eval_ids_hashes']) | set(leak['wt2_window_hashes']) |
                     set(leak.get('eval_message_norm_hashes', [])))
    # source row hashes from frozen MIA11 manifest (if any) also excluded
    man = json.load(open(ROOT / 'welq/eval/MANIFEST.json'))
    man_row_hashes = set()
    for src in man.get('sources', {}).values():
        if isinstance(src, dict):
            for rr in src.get('rows', []) or []:
                if isinstance(rr, dict) and rr.get('sha256'):
                    man_row_hashes.add(rr['sha256'])
    tok = C.load_tok(C.SRC_ROOT)
    all_windows = np.zeros((len(C.SOURCES), C.WIN_PER_SOURCE, C.WINDOW_LEN), dtype=np.int32)
    source_stats = {}
    http_status = {}
    # verify pinned endpoints HTTP 200
    for name in C.SOURCES:
        repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/README.md'
        with urllib.request.urlopen(url, timeout=60) as r:
            code = int(getattr(r, 'status', r.getcode()))
            http_status[name] = code
            assert code == 200, (name, code, url)
    print('[cal159] pinned HTTP-200 sources verified', http_status, flush=True)

    for si, name in enumerate(C.SOURCES):
        ts = time.time()
        repo, cfg, split, rev = C.SOURCE_REVISIONS[name]
        ds = iterate_source_rows(name)
        chunks = []
        ndocs = 0; skipped = collections.Counter(); row_hashes = set()
        token_avail = 0
        need_windows = C.WIN_PER_SOURCE
        # gather enough tokens for 28 clean 2048 windows + margin
        target_tokens = need_windows * C.WINDOW_LEN + 4 * C.WINDOW_LEN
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
            # also verify decoded row text itself
            row_hashes.add(hraw)
            chunks.extend(ids)
            ndocs += 1
            token_avail = len(chunks)
            if token_avail >= target_tokens and ndocs >= 8:
                break
        arr = np.asarray(chunks, dtype=np.int32)
        assert arr.size >= need_windows * C.WINDOW_LEN, (name, arr.size, need_windows * C.WINDOW_LEN)
        # slice 2048 windows skipping any leaky window
        selected = []
        off = 0
        while len(selected) < need_windows and off + C.WINDOW_LEN <= arr.size:
            w = arr[off:off + C.WINDOW_LEN].copy(); off += C.WINDOW_LEN
            ids = w.tolist()
            txt = tok.decode(ids, skip_special_tokens=False)
            w64 = C.char64_set(txt)
            if (w64 & forbid64) or (C.sha(txt) in forbid_hashes) or (C.sha(C.norm_text(txt)) in forbid_hashes):
                skipped['window_leak'] += 1; continue
            id_sha = C.sha(json.dumps(ids))
            if id_sha in forbid_hashes or id_sha in {C.sha(json.dumps([int(x) for x in ww])) for ww in selected}:
                skipped['window_dup'] += 1; continue
            selected.append(w)
        assert len(selected) == need_windows, (name, len(selected), need_windows, arr.size)
        all_windows[si] = np.stack(selected, axis=0)
        source_stats[name] = dict(
            dataset_id=repo, config=cfg, split=split, revision=rev, http_status=http_status[name],
            n_docs=ndocs, tokens_scanned=int(arr.size), tokens_selected=int(all_windows[si].size),
            windows=len(selected), skipped=dict(skipped),
            row_hash_count=len(row_hashes),
            tokens_sha256=hashlib.sha256(all_windows[si].tobytes()).hexdigest(),
            window_hashes=[C.sha(tok.decode(all_windows[si, wi].tolist(), skip_special_tokens=False))
                           for wi in range(need_windows)],
            wall_s=round(time.time() - ts, 1))
        print(f'[cal159] {name} docs={ndocs} tokens={all_windows[si].size} skipped={dict(skipped)} wall={time.time()-ts:.1f}s', flush=True)

    # strict zero-leakage audit on final windows
    cal_char64 = set(); cal_text_hashes = set(); cal_ids_hashes = set(); win_hash_set = set()
    for si in range(len(C.SOURCES)):
        for wi in range(C.WIN_PER_SOURCE):
            ids = all_windows[si, wi].tolist()
            txt = tok.decode(ids, skip_special_tokens=False)
            c64 = C.char64_set(txt)
            assert not (c64 & forbid64), (si, wi, '64-char overlap')
            h = C.sha(txt); hn = C.sha(C.norm_text(txt)); hi = C.sha(json.dumps(ids))
            assert h not in forbid_hashes and hn not in forbid_hashes and hi not in forbid_hashes, (si, wi, 'sha overlap')
            assert h not in win_hash_set, (si, wi, 'duplicate window')
            assert hi not in cal_ids_hashes, (si, wi, 'duplicate ids')
            cal_char64 |= c64; cal_text_hashes.add(h); cal_ids_hashes.add(hi); win_hash_set.add(h)
    assert len(win_hash_set) == len(C.SOURCES) * C.WIN_PER_SOURCE
    wp = Path(args.out) if args.out else C.CAL_NPZ
    # store tokens shape [5,28,2048]; also metadata arrays in manifest
    np.savez_compressed(wp, tokens=all_windows)
    tokens_sha = hashlib.sha256(all_windows.tobytes()).hexdigest()
    per_src_sha = [hashlib.sha256(all_windows[i].tobytes()).hexdigest() for i in range(len(C.SOURCES))]
    # Canonical-format coverage audit: the fixed calibration stream must exercise
    # thinking blocks, tool definitions, native calls, arguments, and tool results.
    ctl_names = ('[THINK]', '[/THINK]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]',
                 '[TOOL_CALLS]', '[ARGS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]',
                 '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]')
    token_audit = {}
    for nm in ctl_names:
        tid = int(tok.convert_tokens_to_ids(nm))
        token_audit[nm] = int((all_windows == tid).sum())
    per_source_audit = {}
    for si, srcname in enumerate(C.SOURCES):
        per_source_audit[srcname] = {
            nm: int((all_windows[si] == int(tok.convert_tokens_to_ids(nm))).sum())
            for nm in ('[THINK]', '[/THINK]', '[AVAILABLE_TOOLS]', '[TOOL_CALLS]',
                       '[ARGS]', '[TOOL_RESULTS]')}
    assert token_audit['[THINK]'] > 0 and token_audit['[/THINK]'] == token_audit['[THINK]'], token_audit
    assert token_audit['[MODEL_SETTINGS]'] == token_audit['[/MODEL_SETTINGS]'] > 0, token_audit
    assert token_audit['[AVAILABLE_TOOLS]'] > 0, token_audit
    assert token_audit['[TOOL_CALLS]'] == token_audit['[ARGS]'] > 0, token_audit
    assert token_audit['[TOOL_RESULTS]'] == token_audit['[/TOOL_RESULTS]'] > 0, token_audit
    print('[cal159] control-token coverage', json.dumps(token_audit, sort_keys=True), flush=True)
    ev_man = json.load(open(C.EVAL / 'manifest159.json'))
    wm = json.load(open(C.WT2 / 'manifest159.json'))
    meta = dict(
        kind='cal_clean_nemochonk159', name='cal_clean_nemochonk',
        sources=C.SOURCES, source_revisions=C.SOURCE_REVISIONS,
        windows_per_source=C.WIN_PER_SOURCE, h_windows_per_source=C.H_WIN_PER_SOURCE,
        train_window=C.TRAIN_WIN, val_window=C.VAL_WIN, window_len=C.WINDOW_LEN,
        shape=list(all_windows.shape), total_tokens=int(all_windows.size),
        h_tokens=C.H_TOKENS, train_tokens=len(C.SOURCES) * C.STAGE3_TR_SEG,
        val_tokens=len(C.SOURCES) * C.STAGE3_VA_SEG,
        h_windows=C.H_WIN_PER_SOURCE * len(C.SOURCES),
        train_seg_per_source=C.STAGE3_TR_SEG, val_seg_per_source=C.STAGE3_VA_SEG,
        tokens_sha256=tokens_sha, per_source_sha256=per_src_sha,
        zero_leakage=True, overlap_char64=0, overlap_sha256=0,
        token_audit=token_audit, per_source_token_audit=per_source_audit,
        format_version='nemochonk_mistral_v15_canonical_159',
        leakage_method='normalized 64-char substring sets + raw/normalized/window SHA256 + prompt/text/ids hashes + manifest row hashes vs frozen 42-conv 11-domain eval and WT2 32x2048',
        eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wm['npz_sha256'],
        tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
        cal_char64_windows=len(cal_char64), eval_char64_windows=len(leak['eval_char64']),
        wt2_char64_windows=len(leak['wt2_char64']),
        source_stats=source_stats,
        generation='none (static public-source text, zero model rollouts)',
        version=1)
    C.CAL_MANIFEST.write_text(json.dumps(meta, indent=2, sort_keys=True))
    rec = dict(kind='step0_cal159',
               cal_path=str(wp), manifest_path=str(C.CAL_MANIFEST),
               total_tokens=int(all_windows.size), h_tokens=int(C.H_TOKENS),
               h_windows=int(C.H_WIN_PER_SOURCE * len(C.SOURCES)),
               windows_per_source=C.WIN_PER_SOURCE,
               train_tokens=len(C.SOURCES) * C.STAGE3_TR_SEG,
               val_tokens=len(C.SOURCES) * C.STAGE3_VA_SEG,
               tokens_sha256=tokens_sha, per_source_sha256=per_src_sha,
               cal_npz_sha256=C.sha256_file(wp), cal_manifest_sha256=C.sha256_file(C.CAL_MANIFEST),
               zero_leakage=True, overlap_char64=0, overlap_sha256=0,
               token_audit=token_audit, per_source_token_audit=per_source_audit,
               cal_char64_windows=len(cal_char64),
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wm['npz_sha256'],
               sources=C.SOURCES, http_status=http_status,
               source_stats={k: {kk: vv for kk, vv in v.items() if kk != 'window_hashes'}
                             for k, v in source_stats.items()},
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('CAL_CLEAN159 DONE', json.dumps({k: rec[k] for k in (
        'total_tokens','h_tokens','h_windows','train_tokens','val_tokens','cal_char64_windows',
        'zero_leakage','tokens_sha256','wall_s')}, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
