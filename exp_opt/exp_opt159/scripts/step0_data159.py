"""exp159 Step 0 data: re-encode the 42-conv 11-domain suite with the canonical
NemoChonk Mistral-v15 loader ([MODEL_SETTINGS] + explicit [THINK][/THINK],
[AVAILABLE_TOOLS], [TOOL_CALLS]/[ARGS], [TOOL_RESULTS]), copy WT2, and build
the strict zero-leakage index used by the fresh public-source calibration."""
from __future__ import annotations
import os, sys, json, time, hashlib, collections, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt159/scripts')]
import numpy as np
import common159 as C
from welq.eval.nemochonk_chat import FORMAT_VERSION, encode_nemochonk_conversation

PREV_EVAL = ROOT / 'exp_opt/exp_opt158/work/eval_suite'
PREV_WT2 = ROOT / 'exp_opt/exp_opt158/work/wt2'
SRC_FILES = ('chat_template.jinja', 'config.json', 'configuration_nemochonk.py',
             'generation_config.json', 'modeling_nemochonk.py', 'tekken.json',
             'tokenizer.json', 'tokenizer_config.json')


def prepare_src_root():
    C.SRC_ROOT.mkdir(parents=True, exist_ok=True)
    for fn in SRC_FILES:
        src = ROOT / 'exp_opt/exp_opt158/work/src_root' / fn
        dst = C.SRC_ROOT / fn
        if src.exists() and (not dst.exists() or dst.stat().st_size != src.stat().st_size):
            shutil.copy2(src, dst)
        assert dst.exists(), dst


def copy_wt2():
    C.WT2.mkdir(parents=True, exist_ok=True)
    old_man = json.load(open(PREV_WT2 / 'manifest158.json'))
    for fn in ('wt2_slice.npz', 'wikitext-2-raw-v1_test.parquet'):
        src = PREV_WT2 / fn
        if src.exists() and (not (C.WT2 / fn).exists()
                             or (C.WT2 / fn).stat().st_size != src.stat().st_size):
            shutil.copy2(src, C.WT2 / fn)
    z = np.load(C.WT2 / 'wt2_slice.npz')
    tokens = z['tokens'].astype(np.int32)
    assert tokens.shape == (32, 2048)
    man = dict(old_man)
    man['kind'] = 'wt2_slice159'
    man['npz_sha256'] = C.sha256_file(C.WT2 / 'wt2_slice.npz')
    man['parquet_sha256'] = C.sha256_file(C.WT2 / 'wikitext-2-raw-v1_test.parquet')
    (C.WT2 / 'manifest159.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    return man, tokens


def main():
    t0 = time.time()
    out = C.RES / 'step0_data159.jsonl'; out.unlink(missing_ok=True)
    prepare_src_root()
    tok = C.load_tok(C.SRC_ROOT)
    raw_path = PREV_EVAL / 'eval_nemochonk_11domain.jsonl'
    raw = [json.loads(l) for l in open(raw_path) if l.strip()]
    assert len(raw) == 42
    rows = []
    doms = collections.defaultdict(lambda: dict(conversations=0, assistant_tokens=0,
                                                total_tokens=0, tool_calls=0,
                                                tool_results=0, tools=0))
    eval_char64 = set(); total_a = total_t = 0
    fmt_totals = collections.Counter()
    for r in raw:
        e = encode_nemochonk_conversation(tok, r['messages'])
        a = e['format_audit']
        # Strict loader invariants.
        assert a['legacy_functioncall_in_text'] is False, r['id']
        assert a['has_model_settings'] is True, r['id']
        tc = a['token_counts']
        assert tc['[THINK]'] == a['n_assistant_turns'] == tc['[/THINK]'], (r['id'], tc, a)
        assert tc['[TOOL_CALLS]'] == a['n_tool_calls'] == tc['[ARGS]'], (r['id'], tc, a)
        assert tc['[TOOL_RESULTS]'] == a['n_tool_results'] == tc['[/TOOL_RESULTS]'], (r['id'], tc, a)
        assert (tc['[AVAILABLE_TOOLS]'] == 1 and tc['[/AVAILABLE_TOOLS]'] == 1) == (a['n_tools'] > 0)
        # Exclude thinking tags, tool-result spans, settings/tool headers and eos from targets.
        forbidden_ids = {int(tok.convert_tokens_to_ids(s)) for s in (
            '[THINK]', '[/THINK]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]',
            '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]')}
        eos_id = int(getattr(tok, 'eos_token_id', 2))
        forbidden_ids.add(eos_id)
        assert not (set(e['ids'][p] for p in e['tpos']) & forbidden_ids), r['id']
        # For pure tool calls, native call tokens must be inside the target mask.
        if a['n_tool_calls']:
            call_id = int(tok.convert_tokens_to_ids('[TOOL_CALLS]'))
            assert sum(1 for p in e['tpos'] if e['ids'][p] == call_id) == a['n_tool_calls'], r['id']
        row = dict(id=r['id'], domain=r['domain'], subdomain=r.get('subdomain', r['domain']),
                   bucket=r.get('bucket'), source=r.get('source'),
                   messages=r['messages'], tools=e['tools'],
                   ids=e['ids'], mask=e['mask'], tpos=e['tpos'],
                   assistant_tokens=e['assistant_tokens'], n_tokens=e['n_tokens'],
                   prompt_sha256=e['prompt_sha256'], text_sha256=e['text_sha256'],
                   ids_sha256=e['ids_sha256'], format_audit=a)
        rows.append(row)
        d = doms[r['domain']]
        d['conversations'] += 1; d['assistant_tokens'] += e['assistant_tokens']
        d['total_tokens'] += e['n_tokens']; d['tool_calls'] += a['n_tool_calls']
        d['tool_results'] += a['n_tool_results']; d['tools'] += a['n_tools']
        total_a += e['assistant_tokens']; total_t += e['n_tokens']
        for k, v in tc.items():
            fmt_totals[k] += int(v)
        fmt_totals['assistant_turns'] += int(a['n_assistant_turns'])
        fmt_totals['tool_calls'] += int(a['n_tool_calls'])
        fmt_totals['tool_results'] += int(a['n_tool_results'])
        fmt_totals['tools'] += int(a['n_tools'])
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    assert len(doms) == 11, len(doms)
    assert fmt_totals['assistant_turns'] == 283, fmt_totals
    assert fmt_totals['[THINK]'] == fmt_totals['[/THINK]'] == 283, fmt_totals
    assert fmt_totals['[TOOL_CALLS]'] == fmt_totals['[ARGS]'] == fmt_totals['tool_calls'] > 0
    assert fmt_totals['tool_results'] > 0 and fmt_totals['tools'] > 0
    suite_path = C.EVAL / 'eval_nemochonk_11domain.jsonl'
    with open(suite_path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    wt2_man, wt2_tokens = copy_wt2()
    wt2_text = tok.decode(wt2_tokens.reshape(-1).tolist(), skip_special_tokens=False)
    wt2_char64 = C.char64_set(wt2_text)
    wt2_win_hashes = [C.sha(tok.decode(wt2_tokens[i].tolist(), skip_special_tokens=False)) for i in range(32)]
    tok_sha = C.sha256_file(C.SRC_ROOT / 'tokenizer.json')
    man = dict(kind='eval_suite159', name='eval_nemochonk_11domain_exp159_canonical_v15',
               source=('exp158 frozen raw 42-conv 11-domain suite re-encoded with canonical '
                       'Mistral-v15 NemoChonk loader: explicit [THINK][/THINK], native tools'),
               source_file=str(raw_path), source_sha256=C.sha256_file(raw_path),
               suite_file=suite_path.name, suite_sha256=C.sha256_file(suite_path),
               format_version=FORMAT_VERSION,
               n_conversations=len(rows), n_domains=len(doms),
               assistant_tokens=total_a, total_tokens=total_t,
               per_domain={k: dict(v) for k, v in doms.items()},
               format_audit_totals=dict(fmt_totals),
               tokenizer_files_sha256={fn: C.sha256_file(C.SRC_ROOT / fn) for fn in (
                   'tokenizer.json', 'tekken.json', 'chat_template.jinja', 'tokenizer_config.json')},
               eval_char64_windows=len(eval_char64),
               conversations=[dict(id=r['id'], domain=r['domain'], bucket=r.get('bucket'),
                                   assistant_tokens=r['assistant_tokens'], n_tokens=r['n_tokens'],
                                   n_tools=r['format_audit']['n_tools'],
                                   n_tool_calls=r['format_audit']['n_tool_calls'],
                                   prompt_sha256=r['prompt_sha256'],
                                   ids_sha256=r['ids_sha256'], text_sha256=r['text_sha256'])
                              for r in rows])
    (C.EVAL / 'manifest159.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    leak = dict(kind='leak_index159',
                eval_char64=sorted(eval_char64), wt2_char64=sorted(wt2_char64),
                eval_prompt_hashes=sorted({r['prompt_sha256'] for r in rows}),
                eval_text_hashes=sorted({r['text_sha256'] for r in rows}),
                eval_ids_hashes=sorted({r['ids_sha256'] for r in rows}),
                eval_content_hashes=sorted({C.sha(m['content']) for r in rows for m in r['messages']}),
                eval_message_norm_hashes=sorted({C.sha(C.norm_text(m['content']))
                                                  for r in rows for m in r['messages']}),
                wt2_window_hashes=sorted(set(wt2_win_hashes)),
                wt2_tokens_sha256=wt2_man['tokens_sha256'],
                eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64))
    leak_path = C.EVAL / 'leak_index159.json'
    leak_path.write_text(json.dumps(leak))
    rec = dict(kind='step0_data159',
               eval_conversations=len(rows), eval_domains=len(doms),
               eval_assistant_tokens=int(total_a), eval_total_tokens=int(total_t),
               eval_domains_counts={k: dict(v) for k, v in doms.items()},
               format_audit_totals=dict(fmt_totals),
               eval_suite_sha256=man['suite_sha256'],
               eval_manifest_sha256=C.sha256_file(C.EVAL / 'manifest159.json'),
               source_suite_sha256=man['source_sha256'],
               wt2_windows=32, wt2_window_len=2048, wt2_tokens=int(wt2_tokens.size),
               wt2_scored_tokens=65504, wt2_tokens_sha256=wt2_man['tokens_sha256'],
               wt2_sha256=wt2_man['npz_sha256'],
               tokenizer_sha256=tok_sha,
               eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64),
               leak_index_sha256=C.sha256_file(leak_path),
               disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 2))
    C.append(out, rec)
    print('STEP0_DATA159 DONE', json.dumps({k: rec[k] for k in (
        'eval_conversations','eval_domains','eval_assistant_tokens','eval_total_tokens',
        'format_audit_totals','wt2_tokens','wt2_scored_tokens','eval_char64_windows',
        'wt2_char64_windows','eval_suite_sha256')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
