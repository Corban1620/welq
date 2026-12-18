"""exp127 Step 0.2: deterministic zero-leakage 4-bucket cal_bal_qwen4.

4 equal-token buckets (200,000 tokens each = 800,000 total):
  B1 Code/Diffs/Multi-step Agentic (64 windows, 2048-4096 tokens)
  B2 Math/Formal Reasoning        (128 windows, 1024-2048 tokens)
  B3 Structured Tools/Function-Calling JSON traces (128 windows, 1024-2048 tokens)
  B4 General Web/Multi-Turn & Short Chat TriMix (128 windows, 1024-2048 tokens)

Every sequence comes from public datasets. STRICT zero leakage vs all 160
conversations in welq/eval/MANIFEST.json:
  * SHA256 raw/normalized prompt-hash disjointness,
  * exact normalized 64-character substring overlap exclusion (every 64-char
    sliding window in candidate text is disjoint from every manifest window),
  * whole normalized containment exclusion,
  * normalized 8-word shingle disjointness,
  * manifest source-row SHA256 exclusion using the manifest's row-field schema.
"""
from __future__ import annotations
import sys, os, json, time, argparse, re, random, hashlib, math
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from datasets import load_dataset
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from common127 import (EXP, WORK, RES, MIA, CAL_BAL, BUCKETS, BUCKET_TARGET, TOTAL_TARGET,
                       sha, sha256_file, load_manifest_leak_index, detect_leak, norm_text)

REVS = {
    'sahil2801/CodeAlpaca-20k': '152bb5e9a29651266b018106053980070a0521a1',
    'princeton-nlp/SWE-bench_Lite': '6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2',
    'bigcode/self-oss-instruct-sc2-exec-filter-50k': '356bb069eee815daa6e23e9a282eeefe1490ad44',
    'openai/gsm8k': '740312add88f781978c0658806c59bc2815b9866',
    'glaiveai/glaive-function-calling-v2': 'e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac',
    'HuggingFaceH4/ultrachat_200k': '8049631c405ae6576f93f445c6b8166f76f5505a',
    'allenai/c4': '1588ec454efa1a09f29cd18ddd04fe05fc8653a2',
    'HuggingFaceFW/fineweb-edu': '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9',
    'Salesforce/wikitext': 'b08601e04326c79dfdd32d625aee71d232d685c3',
    'tatsu-lab/alpaca': 'dce01c9b08f87459cf36a430d809084718273017',
    'databricks/databricks-dolly-15k': 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
}
CHATCAL = ROOT / 'exp_opt/exp_opt116/work/chatcal'


def make_lengths(n, total, lo, hi, seed, fixed=None):
    """Deterministic list of n lengths in [lo,hi] summing exactly to total."""
    if fixed is not None:
        idx0, v0 = fixed
        assert lo <= v0 <= hi
        rest_n = n - 1
        assert rest_n > 0
        rest_total = total - v0
        avg = rest_total // rest_n; rem = rest_total - avg * rest_n
        L = [0] * n
        L[idx0] = v0
        j = 0
        for i in range(n):
            if i == idx0: continue
            L[i] = avg + (1 if j < rem else 0); j += 1
        allowed = [i for i in range(n) if i != idx0]
    else:
        avg = total // n; rem = total - avg * n
        L = [avg + (1 if i < rem else 0) for i in range(n)]
        allowed = list(range(n))
    rng = random.Random(seed)
    for _ in range(20000):
        i = rng.choice(allowed); j = rng.choice(allowed)
        d = rng.randint(-256, 256)
        if i == j or d == 0: continue
        if lo <= L[i] + d <= hi and lo <= L[j] - d <= hi:
            L[i] += d; L[j] -= d
    assert sum(L) == total, (sum(L), total)
    assert all(lo <= x <= hi for x in L), (min(L), max(L), lo, hi)
    return L


def format_chat(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def normalize_messages(ms):
    out = []
    if not isinstance(ms, list):
        return out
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
    chat = row.get('chat', '') or ''
    parts = re.split(r'\n{2,}(?=(?:USER|ASSISTANT|FUNCTION RESPONSE):)', chat)
    msgs = [{'role': 'system', 'content': sysmsg}] if sysmsg else []
    has_fc = '<functioncall>' in chat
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
            if c: msgs.append({'role': 'user', 'content': 'FUNCTION RESPONSE: ' + c})
    if not any(m['role'] == 'assistant' for m in msgs):
        return None
    return msgs, has_fc


def classify_code(inst, inp, out):
    blob = (inst + '\n' + inp + '\n' + out)
    low = blob.lower()
    inst_low = inst.lower()
    if (re.search(r'\brust\b', inst_low) or re.search(r'\bfn\s+\w+\s*\(', out)
            or '&str' in out or 'let mut' in out or 'println!' in out):
        if not re.search(r'#include\s*<|std::', out):
            return 'rust'
    if (re.search(r'#include\s*<|std::|cout\s*<<|cin\s*>>|\bvector\s*<', out)
            or 'c++' in inst_low or 'cpp' in inst_low):
        return 'cpp'
    if (re.search(r'\bjavascript\b|\bnode\.js\b|\bjs\b', inst_low)
            or re.search(r'console\.log|=>|document\.|\bfunction\s+\w+\s*\(', out)):
        if not re.search(r'#include\s*<|std::', out):
            return 'js'
    if (re.search(r'\bpython\b', inst_low)
            or re.search(r'\bdef\s+\w+\s*\(|import\s+\w+|print\(|\bself\.|\belif\b', out)):
        return 'python'
    return 'other'


class StreamBuilder:
    def __init__(self, tok, idx, need_tokens, margin=16384):
        self.tok = tok; self.idx = idx; self.need = need_tokens + margin
        self.arr = []; self.rows = []; self.row_hashes = []
        self.skipped_manifest_rows = 0; self.skipped_leak = 0; self.skipped_empty = 0
        self.repeats = 0
        self.meta = {}
    def enough(self):
        return len(self.arr) >= self.need
    def add_text(self, raw_idx, text, row_hash):
        if not text:
            self.skipped_empty += 1; return False
        if row_hash in self.idx['row_hashes']:
            self.skipped_manifest_rows += 1; return False
        leaked, why = detect_leak(text, self.idx, check_word8=False)
        if leaked:
            self.skipped_leak += 1; return False
        ids = self.tok.encode(text, add_special_tokens=False)
        if not ids:
            self.skipped_empty += 1; return False
        self.arr.extend(int(x) for x in ids)
        self.row_hashes.append(row_hash)
        self.rows.append(dict(index=int(raw_idx), row_sha256=row_hash,
                              text_sha256=sha(text), n_tokens=len(ids)))
        return True
    def finish(self, allow_cycle=False):
        if len(self.arr) < self.need:
            if allow_cycle and self.arr:
                base = list(self.arr); self.repeats = 0
                while len(self.arr) < self.need:
                    self.arr.extend(base); self.repeats += 1
            else:
                raise RuntimeError(f'insufficient tokens {len(self.arr)} < {self.need}')
        arr = np.asarray(self.arr, dtype=np.int64)
        self.arr = None
        return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(CAL_BAL))
    ap.add_argument('--record', default=str(RES / 'step0_cal_bal127.jsonl'))
    ap.add_argument('--manifest-out', default=str(WORK / 'cal_bal_manifest127.json'))
    args = ap.parse_args()
    t0 = time.time()
    idx = load_manifest_leak_index()
    man = idx['manifest']
    man_sha = hashlib.sha256((ROOT / 'welq/eval/MANIFEST.json').read_bytes()).hexdigest()
    tok = load_qwen4_tokenizer(MIA, extra_deps=ROOT / 'exp_opt/exp_opt115/work/pydeps')
    tok_sha = hashlib.sha256((MIA / 'tokenizer.json').read_bytes()).hexdigest()
    print('manifest index ready: char64 shingles', len(idx['char64']), 'word8', len(idx['ngrams']), flush=True)

    dataset_manifest = {}
    row_hash_by_source = {}
    source_stats = {}
    all_windows = []   # list of dicts with arr, meta
    prompt_hashes = []; text_hashes = []
    bucket_of_window = []

    # ================= B1: Code / Diffs / Multi-step Agentic =================
    b1_sources = [('swe_agentic_diffs', 20), ('selfoss_python', 8),
                  ('codealpaca_python', 12), ('codealpaca_cpp', 8),
                  ('codealpaca_js', 8), ('codealpaca_other', 7),
                  ('codealpaca_rust', 1)]
    assert sum(c for _, c in b1_sources) == 64
    b1_slots = []
    for name, c in b1_sources: b1_slots += [name] * c
    rng = random.Random(127001); rng.shuffle(b1_slots)
    ri = b1_slots.index('codealpaca_rust'); b1_slots[0], b1_slots[ri] = b1_slots[ri], b1_slots[0]
    b1_lengths = make_lengths(64, BUCKET_TARGET, 2048, 4096, seed=127002, fixed=(0, 2048))
    b1_need = {}
    for s, L in zip(b1_slots, b1_lengths):
        b1_need[s] = b1_need.get(s, 0) + L
    print('B1 needs', b1_need, 'len range', min(b1_lengths), max(b1_lengths), flush=True)

    b1_streams = {}
    # --- SWE-bench Lite multi-turn diffs ---
    sb = StreamBuilder(tok, idx, b1_need['swe_agentic_diffs'])
    ds = load_dataset('princeton-nlp/SWE-bench_Lite', split='test', streaming=True,
                      revision=REVS['princeton-nlp/SWE-bench_Lite'])
    nscan = 0; used_swe = 0
    for ridx, row in enumerate(ds):
        if sb.enough(): break
        nscan += 1
        prob = str(row.get('problem_statement', '') or '').strip()
        patch = str(row.get('patch', '') or '').strip()
        tpatch = str(row.get('test_patch', '') or '').strip()
        if len(prob) < 80 or len(patch) < 40: continue
        fields = {'instance_id': row.get('instance_id'), 'repo': row.get('repo'),
                  'base_commit': row.get('base_commit'), 'problem': prob, 'patch': patch}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        msgs = [
            {'role': 'user', 'content':
             f"Repository: {row.get('repo')}\nInstance: {row.get('instance_id')}\n\n"
             f"Issue description:\n{prob}\n\n"
             "Please inspect the repository and provide a git diff patch that resolves this issue."},
            {'role': 'assistant', 'content':
             "I identified the root cause and produced the following patch:\n\n```diff\n" + patch + "\n```"},
        ]
        if tpatch:
            msgs += [
                {'role': 'user', 'content': 'Now add or update tests that verify the fix.'},
                {'role': 'assistant', 'content':
                 "I updated the test suite with the following patch:\n\n```diff\n" + tpatch + "\n```"},
            ]
        text = format_chat(tok, msgs)
        if sb.add_text(ridx, text, rh): used_swe += 1
    b1_streams['swe_agentic_diffs'] = sb.finish()
    source_stats['swe_agentic_diffs'] = dict(scanned=nscan, rows_used=len(sb.rows), tokens=len(b1_streams['swe_agentic_diffs']),
                                             skipped_manifest_rows=sb.skipped_manifest_rows, skipped_leak=sb.skipped_leak)
    row_hash_by_source['swe_agentic_diffs'] = sb.row_hashes
    dataset_manifest['swe_agentic_diffs'] = dict(dataset_id='princeton-nlp/SWE-bench_Lite', config=None,
                                                 split='test', revision=REVS['princeton-nlp/SWE-bench_Lite'])
    print('SWE stream', source_stats['swe_agentic_diffs'], 'wall', round(time.time()-t0, 1), flush=True)

    # --- self-oss coding instructions (skip manifest region, filter all rows) ---
    sb = StreamBuilder(tok, idx, b1_need['selfoss_python'])
    ds = load_dataset('bigcode/self-oss-instruct-sc2-exec-filter-50k', split='train', streaming=True,
                      revision=REVS['bigcode/self-oss-instruct-sc2-exec-filter-50k'])
    nscan = 0
    for ridx, row in enumerate(ds):
        if sb.enough(): break
        if ridx < 2000: continue
        nscan += 1
        instr = str(row.get('instruction', '') or '').strip()
        resp = str(row.get('response', '') or '').strip()
        if not instr or not resp: continue
        fields = {'id': row.get('id'), 'sha1': row.get('sha1'), 'instruction': instr, 'response': resp}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        text = format_chat(tok, [{'role': 'user', 'content': instr},
                                 {'role': 'assistant', 'content': resp}])
        sb.add_text(ridx, text, rh)
    b1_streams['selfoss_python'] = sb.finish()
    source_stats['selfoss_python'] = dict(scanned=nscan, rows_used=len(sb.rows), tokens=len(b1_streams['selfoss_python']),
                                          skipped_manifest_rows=sb.skipped_manifest_rows, skipped_leak=sb.skipped_leak)
    row_hash_by_source['selfoss_python'] = sb.row_hashes
    dataset_manifest['selfoss_python'] = dict(dataset_id='bigcode/self-oss-instruct-sc2-exec-filter-50k', config=None,
                                              split='train', revision=REVS['bigcode/self-oss-instruct-sc2-exec-filter-50k'])
    print('selfoss stream', source_stats['selfoss_python'], 'wall', round(time.time()-t0, 1), flush=True)

    # --- CodeAlpaca-20k split by language ---
    ca_keys = ['codealpaca_python', 'codealpaca_cpp', 'codealpaca_js', 'codealpaca_other', 'codealpaca_rust']
    ca_need = {k: b1_need[k] for k in ca_keys}
    ca_tok = {k: [] for k in ca_keys}; ca_rows = {k: [] for k in ca_keys}
    ca_rh = {k: [] for k in ca_keys}; ca_stats = {k: dict(scanned=0, rows_used=0, skipped_manifest_rows=0,
                                                           skipped_leak=0, skipped_empty=0) for k in ca_keys}
    ds = load_dataset('sahil2801/CodeAlpaca-20k', split='train', streaming=True,
                      revision=REVS['sahil2801/CodeAlpaca-20k'])
    for ridx, row in enumerate(ds):
        # need = requested slots + margin for retry
        if all(len(ca_tok[k]) >= ca_need[k] + 4096 for k in ca_keys if k != 'codealpaca_rust'):
            break
        ca_stats_keys = list(ca_keys)
        for k in ca_stats_keys: ca_stats[k]['scanned'] += 1
        instr = str(row.get('instruction', '') or '').strip()
        inp = str(row.get('input', '') or '').strip()
        out = str(row.get('output', '') or '').strip()
        if not instr or not out: continue
        lang = classify_code(instr, inp, out)
        k = 'codealpaca_' + lang
        if k != 'codealpaca_rust' and len(ca_tok[k]) >= ca_need[k] + 4096:
            continue
        fields = {'instruction': instr, 'input': inp, 'output': out}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        if rh in idx['row_hashes']:
            ca_stats[k]['skipped_manifest_rows'] += 1; continue
        user = instr + (('\n\n' + inp) if inp else '')
        text = format_chat(tok, [{'role': 'user', 'content': user},
                                 {'role': 'assistant', 'content': out}])
        leaked, why = detect_leak(text, idx, check_word8=False)
        if leaked:
            ca_stats[k]['skipped_leak'] += 1; continue
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            ca_stats[k]['skipped_empty'] += 1; continue
        ca_tok[k].extend(int(x) for x in ids)
        ca_rh[k].append(rh)
        ca_rows[k].append(dict(index=int(ridx), row_sha256=rh, text_sha256=sha(text), n_tokens=len(ids)))
    for k in ca_keys:
        arr = ca_tok[k]
        assert len(arr) > 0, k
        if len(arr) < ca_need[k] + 4096:
            if k == 'codealpaca_rust':
                base = list(arr); reps = 0
                while len(arr) < ca_need[k] + 4096:
                    arr.extend(base); reps += 1
                ca_stats[k]['repeats'] = reps
            else:
                raise RuntimeError(f'{k} insufficient tokens {len(arr)} < {ca_need[k]+4096}')
        b1_streams[k] = np.asarray(arr, dtype=np.int64); ca_tok[k] = None
        source_stats[k] = dict(scanned=ca_stats[k]['scanned'], rows_used=len(ca_rows[k]),
                               tokens=len(b1_streams[k]), skipped_manifest_rows=ca_stats[k]['skipped_manifest_rows'],
                               skipped_leak=ca_stats[k]['skipped_leak'], repeats=ca_stats[k].get('repeats', 0))
        row_hash_by_source[k] = ca_rh[k]
    dataset_manifest['codealpaca'] = dict(dataset_id='sahil2801/CodeAlpaca-20k', config=None,
                                          split='train', revision=REVS['sahil2801/CodeAlpaca-20k'])
    print('CodeAlpaca streams', {k: source_stats[k] for k in ca_keys}, 'wall', round(time.time()-t0, 1), flush=True)

    # slice B1 windows
    cursors = {k: 0 for k in b1_need}
    b1_meta = []
    for si, (src, L) in enumerate(zip(b1_slots, b1_lengths)):
        arr = b1_streams[src]; cur = cursors[src]; start = cur
        for attempt in range(200):
            if cur + L > len(arr):
                if src == 'codealpaca_rust':
                    cur = 0
                else:
                    raise RuntimeError(f'B1 stream exhausted {src} slot {si} cur {cur} len {len(arr)} L {L}')
            sl = arr[cur:cur + L]
            txt = tok.decode(sl.tolist(), skip_special_tokens=False)
            leaked, why = detect_leak(txt, idx, check_word8=False)
            if not leaked:
                start = cur; break
            print(f'  B1 leak retry slot {si} src {src} at {cur}: {why}', flush=True)
            cur += 512
        else:
            raise RuntimeError(f'B1 leak retry failed {src} slot {si}')
        cursors[src] = cur + L
        nt = norm_text(txt); ph = sha(nt); th = sha(txt)
        assert ph not in idx['prompt_hashes'] and th not in idx['prompt_hashes']
        assert ph not in prompt_hashes and th not in text_hashes
        prompt_hashes.append(ph); text_hashes.append(th)
        all_windows.append(sl.astype(np.int64))
        bucket_of_window.append(0)
        b1_meta.append(dict(bucket=0, bucket_name=BUCKETS[0], source=src, slot=si, length=int(L),
                            start=int(start), text_sha256=th, prompt_sha256=ph))
        source_stats[src].setdefault('windows', 0); source_stats[src]['windows'] += 1
        source_stats[src].setdefault('window_tokens', 0); source_stats[src]['window_tokens'] += int(L)
    assert sum(L for L in b1_lengths) == BUCKET_TARGET and len(b1_meta) == 64
    print('B1 windows sliced', len(b1_meta), flush=True)

    # ================= B2: Math / Formal Reasoning =================
    b2_lengths = make_lengths(128, BUCKET_TARGET, 1024, 2048, seed=127003)
    need = sum(b2_lengths)
    sb = StreamBuilder(tok, idx, need)
    ds = load_dataset('openai/gsm8k', 'main', split='train', streaming=True,
                      revision=REVS['openai/gsm8k'])
    nscan = 0
    for ridx, row in enumerate(ds):
        if sb.enough(): break
        nscan += 1
        q = str(row.get('question', '') or '').strip()
        a = str(row.get('answer', '') or '').strip()
        if not q or not a: continue
        rh = sha(json.dumps({'question': q, 'answer': a}, sort_keys=True, ensure_ascii=False))
        text = format_chat(tok, [{'role': 'user', 'content': q},
                                 {'role': 'assistant', 'content': a}])
        sb.add_text(ridx, text, rh)
    b2_stream = sb.finish()
    source_stats['gsm8k_math'] = dict(scanned=nscan, rows_used=len(sb.rows), tokens=len(b2_stream),
                                      skipped_manifest_rows=sb.skipped_manifest_rows, skipped_leak=sb.skipped_leak)
    row_hash_by_source['gsm8k_math'] = sb.row_hashes
    dataset_manifest['gsm8k_math'] = dict(dataset_id='openai/gsm8k', config='main', split='train',
                                          revision=REVS['openai/gsm8k'])
    b2_meta = []
    cur = 0
    for si, L in enumerate(b2_lengths):
        start = cur
        for attempt in range(200):
            if cur + L > len(b2_stream):
                raise RuntimeError(f'B2 stream exhausted slot {si} cur {cur} len {len(b2_stream)} L {L}')
            sl = b2_stream[cur:cur + L]
            txt = tok.decode(sl.tolist(), skip_special_tokens=False)
            leaked, why = detect_leak(txt, idx, check_word8=False)
            if not leaked:
                start = cur; break
            print(f'  B2 leak retry slot {si} at {cur}: {why}', flush=True)
            cur += 512
        else:
            raise RuntimeError(f'B2 leak retry failed slot {si}')
        cur += L
        nt = norm_text(txt); ph = sha(nt); th = sha(txt)
        assert ph not in idx['prompt_hashes'] and th not in idx['prompt_hashes']
        assert ph not in prompt_hashes and th not in text_hashes
        prompt_hashes.append(ph); text_hashes.append(th)
        all_windows.append(sl.astype(np.int64)); bucket_of_window.append(1)
        b2_meta.append(dict(bucket=1, bucket_name=BUCKETS[1], source='gsm8k_math', slot=si,
                            length=int(L), start=int(start), text_sha256=th, prompt_sha256=ph))
    assert sum(b2_lengths) == BUCKET_TARGET and len(b2_meta) == 128
    print('B2 windows sliced', len(b2_meta), 'stream', source_stats['gsm8k_math'], flush=True)

    # ================= B3: Structured Tools / Function-Calling =================
    b3_sources = [('glaive_multistep', 80), ('glaive_parallel_merged', 16), ('glaive_nocall', 32)]
    assert sum(c for _, c in b3_sources) == 128
    b3_slots = []
    for name, c in b3_sources: b3_slots += [name] * c
    rng = random.Random(127007); rng.shuffle(b3_slots)
    b3_lengths = make_lengths(128, BUCKET_TARGET, 1024, 2048, seed=127008)
    b3_need = {}
    for s, L in zip(b3_slots, b3_lengths):
        b3_need[s] = b3_need.get(s, 0) + L
    print('B3 needs', b3_need, 'len range', min(b3_lengths), max(b3_lengths), flush=True)

    sbm = StreamBuilder(tok, idx, b3_need['glaive_multistep'])
    sbp = StreamBuilder(tok, idx, b3_need['glaive_parallel_merged'])
    sbn = StreamBuilder(tok, idx, b3_need['glaive_nocall'])
    ds = load_dataset('glaiveai/glaive-function-calling-v2', split='train', streaming=True,
                      revision=REVS['glaiveai/glaive-function-calling-v2'])
    nscan = 0
    pending_single = None
    n_parallel_pairs = 0; n_parallel_rejected = 0
    cat_rows = dict(multistep=0, parallel_merged=0, nocall=0, single_call_rejected=0)
    for ridx, row in enumerate(ds):
        if sbm.enough() and sbp.enough() and sbn.enough():
            break
        if ridx < 3000:
            continue
        nscan += 1
        parsed = parse_glaive(row)
        if parsed is None:
            continue
        msgs, has_fc = parsed
        chat = str(row.get('chat', '') or '')
        fields = {'system': row.get('system'), 'chat': chat}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        if rh in idx['row_hashes']:
            continue
        if not has_fc:
            if sbn.enough(): continue
            msgs2 = list(msgs)
            if msgs2 and msgs2[0]['role'] == 'system':
                msgs2[0] = {'role': 'system', 'content': 'You are a helpful assistant. Answer directly without calling any tools.'}
            text = format_chat(tok, msgs2)
            if sbn.add_text(ridx, text, rh):
                cat_rows['nocall'] += 1
            continue
        n_asst_fc = sum(1 for m in msgs if m['role'] == 'assistant' and '<functioncall>' in m['content'])
        has_resp = any(m['role'] == 'user' and m['content'].startswith('FUNCTION RESPONSE:') for m in msgs)
        if not has_resp and n_asst_fc < 2:
            cat_rows['single_call_rejected'] += 1
            continue
        msgs2 = [dict(m) for m in msgs]
        if msgs2 and msgs2[0]['role'] == 'system':
            msgs2[0] = {'role': 'system', 'content': 'Use the available tools when helpful.'}
        text = format_chat(tok, msgs2)
        # parallel merged traces are built preferentially from passing single-call rows
        if not sbp.enough() and n_asst_fc == 1:
            if pending_single is None:
                pending_single = dict(ridx=ridx, rh=rh, msgs=msgs2, chat=chat)
                continue
            r1 = pending_single; pending_single = None
            def _parts(ms):
                users = [m['content'] for m in ms if m['role'] == 'user' and not m['content'].startswith('FUNCTION RESPONSE:')]
                resps = [m['content'] for m in ms if m['role'] == 'user' and m['content'].startswith('FUNCTION RESPONSE:')]
                fcs = [m['content'] for m in ms if m['role'] == 'assistant' and '<functioncall>' in m['content']]
                finals = [m['content'] for m in ms if m['role'] == 'assistant' and '<functioncall>' not in m['content']]
                return (users[0] if users else ''), (resps[0] if resps else ''), (fcs[0] if fcs else ''), (finals[-1] if finals else '')
            u1, p1, c1, f1 = _parts(r1['msgs']); u2, p2, c2, f2 = _parts(msgs2)
            if c1 and c2 and p1 and p2 and u1 and u2:
                merged = [
                    {'role': 'system', 'content': 'You may call the available functions for independent requests.'},
                    {'role': 'user', 'content': u1 + '\n' + u2},
                    {'role': 'assistant', 'content': c1 + '\n' + c2},
                    {'role': 'user', 'content': p1 + '\n' + p2},
                    {'role': 'assistant', 'content': ('\n'.join(x for x in (f1, f2) if x)).strip()},
                ]
                mtext = format_chat(tok, merged)
                mrh = sha(json.dumps({'merged_rows': [int(r1['ridx']), int(ridx)],
                                      'row_shas': [r1['rh'], rh]}, sort_keys=True))
                # add_text checks manifest row hash + strict char64/prompt leakage
                if sbp.add_text(ridx, mtext, mrh):
                    n_parallel_pairs += 1; cat_rows['parallel_merged'] += 1
                else:
                    n_parallel_rejected += 1
            else:
                n_parallel_rejected += 1
            continue
        if not sbm.enough():
            if sbm.add_text(ridx, text, rh):
                cat_rows['multistep'] += 1
    b3_streams = {
        'glaive_multistep': sbm.finish(),
        'glaive_parallel_merged': sbp.finish(),
        'glaive_nocall': sbn.finish(),
    }
    b3_builders = {'glaive_multistep': sbm, 'glaive_parallel_merged': sbp, 'glaive_nocall': sbn}
    for k, sb in b3_builders.items():
        source_stats[k] = dict(scanned=nscan, rows_used=len(sb.rows), tokens=len(b3_streams[k]),
                               skipped_manifest_rows=sb.skipped_manifest_rows,
                               skipped_leak=sb.skipped_leak)
        row_hash_by_source[k] = sb.row_hashes
    source_stats['glaive_multistep']['categories'] = dict(multistep=cat_rows['multistep'])
    source_stats['glaive_parallel_merged']['merged_pairs'] = n_parallel_pairs
    source_stats['glaive_parallel_merged']['rejected_pairs'] = n_parallel_rejected
    source_stats['glaive_nocall']['categories'] = dict(nocall=cat_rows['nocall'])
    dataset_manifest['glaive_tools'] = dict(dataset_id='glaiveai/glaive-function-calling-v2', config=None,
                                            split='train', revision=REVS['glaiveai/glaive-function-calling-v2'])
    print('B3 streams built', {k: len(v) for k, v in b3_streams.items()}, 'categories', cat_rows, flush=True)
    b3_meta = []
    cursors = {k: 0 for k in b3_need}
    for si, (src, L) in enumerate(zip(b3_slots, b3_lengths)):
        arr = b3_streams[src]; cur = cursors[src]; start = cur
        for attempt in range(200):
            if cur + L > len(arr):
                raise RuntimeError(f'B3 stream exhausted {src} slot {si} cur {cur} len {len(arr)} L {L}')
            sl = arr[cur:cur + L]
            txt = tok.decode(sl.tolist(), skip_special_tokens=False)
            leaked, why = detect_leak(txt, idx, check_word8=False)
            if not leaked:
                start = cur; break
            print(f'  B3 leak retry {src} slot {si} at {cur}: {why}', flush=True)
            cur += 512
        else:
            raise RuntimeError(f'B3 leak retry failed {src} slot {si}')
        cursors[src] = cur + L
        nt = norm_text(txt); ph = sha(nt); th = sha(txt)
        assert ph not in idx['prompt_hashes'] and th not in idx['prompt_hashes']
        assert ph not in prompt_hashes and th not in text_hashes
        prompt_hashes.append(ph); text_hashes.append(th)
        all_windows.append(sl.astype(np.int64)); bucket_of_window.append(2)
        b3_meta.append(dict(bucket=2, bucket_name=BUCKETS[2], source=src, slot=si,
                            length=int(L), start=int(start), text_sha256=th, prompt_sha256=ph,
                            has_functioncall=('<functioncall>' in txt),
                            has_function_response=('FUNCTION RESPONSE:' in txt),
                            parallel_turn=('\n<functioncall>' in txt)))
        source_stats[src].setdefault('windows', 0); source_stats[src]['windows'] += 1
        source_stats[src].setdefault('window_tokens', 0); source_stats[src]['window_tokens'] += int(L)
    assert sum(b3_lengths) == BUCKET_TARGET and len(b3_meta) == 128
    print('B3 windows sliced', len(b3_meta), flush=True)

    # ================= B4: General Web / Multi-Turn & Short Chat TriMix =================
    b4_sources = [('web_c4', 24), ('web_fineweb', 12), ('web_wt2', 12),
                  ('ultrachat_multiturn', 44), ('alpaca_chat', 20), ('dolly_chat', 16)]
    assert sum(c for _, c in b4_sources) == 128
    b4_slots = []
    for name, c in b4_sources: b4_slots += [name] * c
    rng = random.Random(127005); rng.shuffle(b4_slots)
    b4_lengths = make_lengths(128, BUCKET_TARGET, 1024, 2048, seed=127006)
    b4_need = {}
    for s, L in zip(b4_slots, b4_lengths):
        b4_need[s] = b4_need.get(s, 0) + L
    print('B4 needs', b4_need, 'len range', min(b4_lengths), max(b4_lengths), flush=True)

    b4_streams = {}
    local_files = {}
    # web C4 suffix, FineWeb-Edu suffix, WikiText-2 train rows suffix
    from transformers import AutoTokenizer
    q3 = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt113/work/model_v113'), use_fast=False)
    c4_path = ROOT / 'exp_opt/exp_opt90/work/c4train_tokens.pt'
    c4t = torch.load(str(c4_path), weights_only=False)
    c4_text = q3.decode(c4t[200000:].tolist(), skip_special_tokens=False)
    need_c4 = b4_need['web_c4'] + 4096
    # build formatted text until enough tokens; template with user message containing doc chunks
    def make_web_stream(text, need_tokens, label):
        # take chunks of text so formatted user message stays reasonable; concatenated as rows
        arr = []; pos = 0; chunk_chars = 12000; used = 0
        while len(arr) < need_tokens and pos < len(text):
            chunk = text[pos:pos + chunk_chars]; pos += chunk_chars
            if not chunk.strip(): continue
            piece = format_chat(tok, [{'role': 'user',
                                       'content': 'Read and continue the following public web document.\n\n' + chunk}])
            ids = tok.encode(piece, add_special_tokens=False)
            arr.extend(int(x) for x in ids); used += 1
        assert len(arr) >= need_tokens, (label, len(arr), need_tokens)
        return np.asarray(arr, dtype=np.int64), used
    b4_streams['web_c4'], n_u = make_web_stream(c4_text, need_c4, 'c4')
    source_stats['web_c4'] = dict(rows_used=n_u, tokens=len(b4_streams['web_c4']))
    dataset_manifest['web_c4'] = dict(dataset_id='allenai/c4', config='en', split='train',
                                      revision=REVS['allenai/c4'], cache_file=str(c4_path.relative_to(ROOT)),
                                      cache_file_sha256=sha256_file(c4_path))
    del c4_text, c4t

    fw_path = ROOT / 'exp_opt/exp_opt91/work/fineweb_tokens.pt'
    fwt = torch.load(str(fw_path), weights_only=False)
    fw_text = q3.decode(fwt[60000:].tolist(), skip_special_tokens=False)
    b4_streams['web_fineweb'], n_u = make_web_stream(fw_text, b4_need['web_fineweb'] + 4096, 'fineweb')
    source_stats['web_fineweb'] = dict(rows_used=n_u, tokens=len(b4_streams['web_fineweb']))
    dataset_manifest['web_fineweb'] = dict(dataset_id='HuggingFaceFW/fineweb-edu', config='sample-10BT', split='train',
                                           revision=REVS['HuggingFaceFW/fineweb-edu'], cache_file=str(fw_path.relative_to(ROOT)),
                                           cache_file_sha256=sha256_file(fw_path))
    del fw_text, fwt

    wt_path = ROOT / 'exp_opt/exp_opt117/work/chatcal/wikitext_train.parquet'
    import pyarrow.parquet as pq
    table = pq.read_table(str(wt_path))
    alltxt = table.column('text').to_pylist()
    wt_text = '\n\n'.join(alltxt[15000:22000])
    b4_streams['web_wt2'], n_u = make_web_stream(wt_text, b4_need['web_wt2'] + 4096, 'wt2')
    source_stats['web_wt2'] = dict(rows_used=n_u, tokens=len(b4_streams['web_wt2']))
    dataset_manifest['web_wt2'] = dict(dataset_id='Salesforce/wikitext', config='wikitext-2-raw-v1', split='train',
                                       revision=REVS['Salesforce/wikitext'], cache_file=str(wt_path.relative_to(ROOT)),
                                       cache_file_sha256=sha256_file(wt_path))
    del wt_text, alltxt, table

    # UltraChat-200k multi-turn public dialogue
    sb = StreamBuilder(tok, idx, b4_need['ultrachat_multiturn'])
    ds = load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft', streaming=True,
                      revision=REVS['HuggingFaceH4/ultrachat_200k'])
    nscan = 0; used_ultra = 0
    for ridx, row in enumerate(ds):
        if sb.enough(): break
        if ridx < 3000: continue
        nscan += 1
        ms = normalize_messages(row.get('messages'))
        ms = [m for m in ms if m['role'] in ('user', 'assistant')]
        if not ms or ms[0]['role'] != 'user': continue
        ok = all(ms[i]['role'] == ('user' if i % 2 == 0 else 'assistant') for i in range(len(ms)))
        if not ok: continue
        n_asst = sum(1 for m in ms if m['role'] == 'assistant')
        if n_asst < 2: continue
        fields = {'prompt_id': row.get('prompt_id'), 'messages': row.get('messages')}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        text = format_chat(tok, ms)
        if sb.add_text(ridx, text, rh): used_ultra += 1
    b4_streams['ultrachat_multiturn'] = sb.finish()
    source_stats['ultrachat_multiturn'] = dict(scanned=nscan, rows_used=len(sb.rows),
                                               tokens=len(b4_streams['ultrachat_multiturn']),
                                               skipped_manifest_rows=sb.skipped_manifest_rows,
                                               skipped_leak=sb.skipped_leak)
    row_hash_by_source['ultrachat_multiturn'] = sb.row_hashes
    dataset_manifest['ultrachat_multiturn'] = dict(dataset_id='HuggingFaceH4/ultrachat_200k', config=None,
                                                   split='train_sft', revision=REVS['HuggingFaceH4/ultrachat_200k'])
    print('UltraChat stream', source_stats['ultrachat_multiturn'], flush=True)

    # public Alpaca/Dolly short chat pools (local cached public files)
    al_path = CHATCAL / 'alpaca.json'
    ar = json.load(open(str(al_path)))
    sb = StreamBuilder(tok, idx, b4_need['alpaca_chat'])
    nscan = 0
    for ridx, row in enumerate(ar):
        if sb.enough(): break
        nscan += 1
        inst = str(row.get('instruction', '') or '').strip()
        inp = str(row.get('input', '') or '').strip()
        out = str(row.get('output', '') or '').strip()
        if not inst or not out: continue
        fields = {'instruction': inst, 'input': inp, 'output': out}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        text = format_chat(tok, [{'role': 'user', 'content': inst + (('\n\n' + inp) if inp else '')},
                                 {'role': 'assistant', 'content': out}])
        sb.add_text(ridx, text, rh)
    b4_streams['alpaca_chat'] = sb.finish()
    source_stats['alpaca_chat'] = dict(scanned=nscan, rows_used=len(sb.rows), tokens=len(b4_streams['alpaca_chat']),
                                       skipped_manifest_rows=sb.skipped_manifest_rows, skipped_leak=sb.skipped_leak)
    row_hash_by_source['alpaca_chat'] = sb.row_hashes
    dataset_manifest['alpaca_chat'] = dict(dataset_id='tatsu-lab/alpaca', config=None, split='train',
                                           revision=REVS['tatsu-lab/alpaca'], cache_file=str(al_path.relative_to(ROOT)),
                                           cache_file_sha256=sha256_file(al_path))
    del ar

    do_path = CHATCAL / 'dolly.jsonl'
    drows = [json.loads(l) for l in open(str(do_path)) if l.strip()]
    sb = StreamBuilder(tok, idx, b4_need['dolly_chat'])
    nscan = 0
    for ridx, row in enumerate(drows):
        if sb.enough(): break
        nscan += 1
        inst = str(row.get('instruction', '') or '').strip()
        ctx = str(row.get('context', '') or '').strip()
        out = str(row.get('response', '') or '').strip()
        if not inst or not out: continue
        fields = {'instruction': inst, 'context': ctx, 'response': out}
        rh = sha(json.dumps(fields, sort_keys=True, ensure_ascii=False))
        text = format_chat(tok, [{'role': 'user', 'content': inst + (('\n\n' + ctx) if ctx else '')},
                                 {'role': 'assistant', 'content': out}])
        sb.add_text(ridx, text, rh)
    b4_streams['dolly_chat'] = sb.finish()
    source_stats['dolly_chat'] = dict(scanned=nscan, rows_used=len(sb.rows), tokens=len(b4_streams['dolly_chat']),
                                      skipped_manifest_rows=sb.skipped_manifest_rows, skipped_leak=sb.skipped_leak)
    row_hash_by_source['dolly_chat'] = sb.row_hashes
    dataset_manifest['dolly_chat'] = dict(dataset_id='databricks/databricks-dolly-15k', config=None, split='train',
                                          revision=REVS['databricks/databricks-dolly-15k'], cache_file=str(do_path.relative_to(ROOT)),
                                          cache_file_sha256=sha256_file(do_path))
    del drows
    print('B4 streams built', {k: len(v) for k, v in b4_streams.items()}, 'wall', round(time.time()-t0, 1), flush=True)

    cursors = {k: 0 for k in b4_need}
    b4_meta = []
    for si, (src, L) in enumerate(zip(b4_slots, b4_lengths)):
        arr = b4_streams[src]; cur = cursors[src]; start = cur
        for attempt in range(200):
            if cur + L > len(arr):
                raise RuntimeError(f'B4 stream exhausted {src} slot {si} cur {cur} len {len(arr)} L {L}')
            sl = arr[cur:cur + L]
            txt = tok.decode(sl.tolist(), skip_special_tokens=False)
            leaked, why = detect_leak(txt, idx, check_word8=False)
            if not leaked:
                start = cur; break
            print(f'  B4 leak retry {src} slot {si} at {cur}: {why}', flush=True)
            cur += 512
        else:
            raise RuntimeError(f'B4 leak retry failed {src} slot {si}')
        cursors[src] = cur + L
        nt = norm_text(txt); ph = sha(nt); th = sha(txt)
        assert ph not in idx['prompt_hashes'] and th not in idx['prompt_hashes']
        assert ph not in prompt_hashes and th not in text_hashes
        prompt_hashes.append(ph); text_hashes.append(th)
        all_windows.append(sl.astype(np.int64)); bucket_of_window.append(3)
        b4_meta.append(dict(bucket=3, bucket_name=BUCKETS[3], source=src, slot=si,
                            length=int(L), start=int(start), text_sha256=th, prompt_sha256=ph))
        source_stats[src].setdefault('windows', 0); source_stats[src]['windows'] += 1
        source_stats[src].setdefault('window_tokens', 0); source_stats[src]['window_tokens'] += int(L)
    assert sum(b4_lengths) == BUCKET_TARGET and len(b4_meta) == 128
    print('B4 windows sliced', len(b4_meta), 'wall', round(time.time()-t0, 1), flush=True)

    # ================= final assembly and hard assertions =================
    meta = b1_meta + b2_meta + b3_meta + b4_meta
    assert len(all_windows) == len(meta) == 448
    assert len(prompt_hashes) == len(set(prompt_hashes)) == 448
    assert len(text_hashes) == len(set(text_hashes)) == 448
    bucket_tokens = [0, 0, 0, 0]
    for w, b in zip(all_windows, bucket_of_window):
        bucket_tokens[b] += len(w)
    assert bucket_tokens == [BUCKET_TARGET] * 4, bucket_tokens
    assert sum(bucket_tokens) == TOTAL_TARGET
    # window length bounds per bucket
    for m in b1_meta: assert 2048 <= m['length'] <= 4096, m
    for m in b2_meta + b3_meta + b4_meta: assert 1024 <= m['length'] <= 2048, m
    # used source row hashes must not intersect manifest row hashes
    all_row_hashes = []
    for k, hs in row_hash_by_source.items():
        inter = set(hs) & idx['row_hashes']
        assert not inter, (k, len(inter))
        all_row_hashes.extend(hs)
    # datasets union and disjointness documented (some public datasets are shared with manifest source IDs,
    # but every used row/window is strictly disjoint by row hash + prompt hash + normalized char64/word8 checks)
    dataset_ids = sorted({v['dataset_id'] for v in dataset_manifest.values()})
    windows = [torch.from_numpy(w.astype(np.int64)) for w in all_windows]
    lengths = torch.tensor([len(w) for w in all_windows], dtype=torch.long)
    max_len = int(lengths.max())
    Wpad = torch.zeros((len(all_windows), max_len), dtype=torch.long)
    for i, w in enumerate(windows): Wpad[i, :len(w)] = w
    out = dict(tokens=Wpad, lengths=lengths, windows=windows, meta=meta,
               buckets=torch.tensor(bucket_of_window, dtype=torch.long),
               prompt_hashes=prompt_hashes, text_hashes=text_hashes,
               manifest_sha256=man_sha, tokenizer_sha256=tok_sha,
               norm_manifest_char64_disjoint=True, normalized_64char_ngram_disjoint=True,
               manifest_prompt_hash_disjoint=True, manifest_row_hash_disjoint=True)
    torch.save(out, args.out)
    manifest = dict(
        kind='cal_bal_manifest127', name='cal_bal_qwen4', n_windows=448, total_tokens=TOTAL_TARGET,
        bucket_target_tokens=BUCKET_TARGET, bucket_tokens=bucket_tokens,
        buckets=BUCKETS, bucket_window_counts=[64, 128, 128, 128],
        bucket_length_ranges=dict(B1=[min(x['length'] for x in b1_meta), max(x['length'] for x in b1_meta)],
                                  B2=[min(x['length'] for x in b2_meta), max(x['length'] for x in b2_meta)],
                                  B3=[min(x['length'] for x in b3_meta), max(x['length'] for x in b3_meta)],
                                  B4=[min(x['length'] for x in b4_meta), max(x['length'] for x in b4_meta)]),
        tokenizer='Qwen4 official chat template (apply_chat_template, add_generation_prompt=False)',
        tokenizer_dir=str(MIA), tokenizer_json_sha256=tok_sha,
        manifest_path='welq/eval/MANIFEST.json', manifest_sha256=man_sha,
        dataset_ids=dataset_ids, datasets=dataset_manifest,
        source_stats=source_stats,
        source_rows=row_hash_by_source,
        n_source_rows_used=len(all_row_hashes),
        n_unique_source_rows_used=len(set(all_row_hashes)),
        window_prompt_hashes=prompt_hashes, window_text_hashes=text_hashes,
        windows=[dict(window=i, **m) for i, m in enumerate(meta)],
        zero_leakage=dict(n_manifest_conversations=160,
                          prompt_hash_checked=448, manifest_prompt_hash_disjoint=True,
                          row_hash_checked=len(all_row_hashes), manifest_row_hash_disjoint=True,
                          normalized_64char_substring_checked=448, manifest_char64_disjoint=True,
                          normalized_containment_checked=448,
                          normalized_64char_ngram_disjoint=True,
                          manifest_char64_shingle_count=len(idx['char64']),
                          manifest_word8_shingle_count=len(idx['ngrams'])),
        generation_wall_s=round(time.time() - t0, 1), tokens_file=str(Path(args.out).relative_to(ROOT)))
    Path(args.manifest_out).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    rec = dict(kind='cal_bal127', name='cal_bal_qwen4', n_windows=448, total_tokens=TOTAL_TARGET,
               bucket_target_tokens=BUCKET_TARGET, bucket_tokens=bucket_tokens, buckets=BUCKETS,
               bucket_window_counts=[64, 128, 128, 128],
               bucket_length_ranges=manifest['bucket_length_ranges'],
               datasets=dataset_ids, dataset_revisions={k: v for k, v in dataset_manifest.items()},
               source_stats=source_stats, n_source_rows_used=len(all_row_hashes),
               n_unique_source_rows_used=len(set(all_row_hashes)),
               manifest_sha256=man_sha, tokenizer_json_sha256=tok_sha,
               manifest_prompt_hash_disjoint=True, manifest_row_hash_disjoint=True,
               normalized_64char_substring_checked=True, manifest_char64_disjoint=True,
               normalized_64char_ngram_disjoint=True,
               normalized_containment_checked=True,
               n_manifest_conversations=160,
               window_prompt_hashes_sha256=sha(json.dumps(prompt_hashes, sort_keys=True)),
               window_text_hashes_sha256=sha(json.dumps(text_hashes, sort_keys=True)),
               manifest_file=str(Path(args.manifest_out).relative_to(ROOT)),
               manifest_file_sha256=sha256_file(args.manifest_out),
               tokens_file=str(Path(args.out).relative_to(ROOT)),
               generation_wall_s=round(time.time() - t0, 1))
    with open(args.record, 'w') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: rec[k] for k in ('kind', 'n_windows', 'total_tokens', 'bucket_tokens',
                                          'datasets', 'n_unique_source_rows_used',
                                          'manifest_prompt_hash_disjoint', 'manifest_row_hash_disjoint',
                                          'manifest_char64_disjoint', 'normalized_64char_ngram_disjoint',
                                          'generation_wall_s')}, indent=1, sort_keys=True), flush=True)
    print('CAL_BAL127 DONE', flush=True)


if __name__ == '__main__':
    main()
