"""exp139 Step 0: build cal_bal_nemotron (4 buckets x 48 windows x 2048 = 393,216 tokens), zero-leakage.

Reuses the exp127 public-source zero-leakage balanced windows (cal_bal_qwen4.pt), decodes
each window to ChatML messages with the Qwen4 tokenizer, re-renders with the official
Nemotron Cascade 3 tokenizer + ChatML template, and asserts strict disjointness (SHA256
prompt/text hashes + normalized 64-char substring sets) against the frozen 11-domain eval.
"""
from __future__ import annotations
import os, sys, json, time, re, hashlib, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import numpy as np, torch
import common139 as C

CAL_QWEN = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt127_work/cal_bal_qwen4.pt')
Q4_MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
BUCKET_NAMES = ['B1_code_diffs_agentic', 'B2_math_formal', 'B3_tools_json', 'B4_web_multiturn_chat']
WIN = 2048
NWIN = 48
BUCKET_TOKENS = WIN * NWIN
TOTAL = 4 * BUCKET_TOKENS


def parse_qwen4_window(qtok, ids):
    s = qtok.decode([int(x) for x in ids], skip_special_tokens=False)
    parts = re.split(r'<\|im_start\|>', s)
    msgs = []
    for p in parts:
        if not p.strip():
            continue
        role, sep, content = p.partition('\n')
        if not sep or role not in ('system', 'user', 'assistant'):
            continue
        content = content.split('<|im_end|>')[0]
        content = content.replace(' thinking</think>', '').replace(' thinking', '').replace('</think>', '')
        if content.strip():
            msgs.append({'role': role, 'content': content})
    if not msgs:
        raw = s.replace('<|im_end|>', '').replace('<|im_start|>', '')
        msgs = [{'role': 'user', 'content': raw.strip()}]
    return msgs, s


def main():
    t0 = time.time()
    out_res = C.RES / 'step0_cal139.jsonl'
    if out_res.exists():
        out_res.unlink()
    C.CAL.mkdir(parents=True, exist_ok=True)
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    qtok = load_qwen4_tokenizer(Q4_MIA)
    ntok = C.load_tok()
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    ev_rows = [json.loads(l) for l in open(ev_path) if l.strip()]
    eval_char64 = set()
    eval_prompts = set(); eval_texts = set()
    for r in ev_rows:
        eval_prompts.add(r['prompt_sha256'])
        eval_texts.add(r['ids_sha256'])
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    assert len(eval_char64) > 1000, len(eval_char64)
    d = torch.load(str(CAL_QWEN), map_location='cpu', weights_only=False)
    assert d['norm_manifest_char64_disjoint'] and d['normalized_64char_ngram_disjoint'] and d['manifest_sha256']
    wins = d['windows']; metas = d['meta']
    streams = {b: [] for b in range(4)}
    used_meta = {b: [] for b in range(4)}
    skipped_leak = 0
    skipped_render = 0
    for wi, (w_t, meta) in enumerate(zip(wins, metas)):
        b = int(meta['bucket'])
        if sum(len(x) for x in streams[b]) >= BUCKET_TOKENS:
            continue
        ids_q = [int(x) for x in w_t[:int(meta['length'])].tolist()]
        msgs, raw = parse_qwen4_window(qtok, ids_q)
        joined = '\n'.join(m['content'] for m in msgs)
        c64 = C.char64_set(joined)
        if c64 & eval_char64:
            skipped_leak += 1
            continue
        ph = C.sha(json.dumps(msgs, sort_keys=True, ensure_ascii=False))
        if ph in eval_prompts:
            skipped_leak += 1
            continue
        try:
            txt = C.render_nemotron(ntok, msgs, add_generation_prompt=False)
        except Exception:
            skipped_render += 1
            continue
        ids = [int(x) for x in ntok(txt, add_special_tokens=False)['input_ids']]
        if not ids:
            continue
        streams[b].append(ids)
        used_meta[b].append(dict(window=wi, source=meta.get('source'), text_sha256=meta.get('text_sha256'),
                                 nemotron_tokens=len(ids)))
    buckets = np.zeros((4, NWIN, WIN), dtype=np.int32)
    bucket_hashes = []
    for b in range(4):
        arr = [x for s in streams[b] for x in s]
        assert len(arr) >= BUCKET_TOKENS, (b, len(arr), BUCKET_TOKENS)
        arr = arr[:BUCKET_TOKENS]
        buckets[b] = np.asarray(arr, dtype=np.int32).reshape(NWIN, WIN)
        bucket_hashes.append(hashlib.sha256(buckets[b].tobytes()).hexdigest())
        print('bucket', b, BUCKET_NAMES[b], 'windows parsed', len(streams[b]), 'tokens used', len(arr), flush=True)
    # leakage re-check on decoded calibration token stream vs eval message windows
    all_ids = buckets.reshape(-1).tolist()
    cal_char64 = set()
    for a in range(0, len(all_ids), 4096):
        txt = ntok.decode(all_ids[a:a + 4096], skip_special_tokens=False)
        cal_char64 |= C.char64_set(txt)
    overlap = cal_char64 & eval_char64
    assert not overlap, f'leakage overlap {len(overlap)}'
    bpath = C.CAL / 'cal_bal_nemotron.npz'
    np.savez_compressed(bpath, tokens=buckets)
    man = dict(
        kind='cal_bal_nemotron139', name='cal_bal_nemotron',
        buckets=BUCKET_NAMES, n_buckets=4, windows_per_bucket=NWIN,
        window_len=WIN, tokens_per_bucket=BUCKET_TOKENS, total_tokens=TOTAL,
        tokens_sha256=hashlib.sha256(buckets.tobytes()).hexdigest(),
        per_bucket_sha256=bucket_hashes,
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
        source_qwen_cal_sha256=C.sha256_file(CAL_QWEN),
        eval_suite_sha256=ev_man['suite_sha256'],
        zero_leakage=True,
        leakage_method='normalized 64-char substring sets disjoint (decoded cal vs eval messages) + prompt SHA256 disjoint',
        eval_char64_windows=len(eval_char64), cal_char64_windows=len(cal_char64),
        skipped_leakage_windows=skipped_leak, skipped_render=skipped_render,
        bucket_source_meta={str(b): used_meta[b][:6] for b in range(4)},
    )
    (C.CAL / 'manifest139.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    C.append(out_res, dict(**{k: v for k, v in man.items() if k != 'bucket_source_meta'},
                           wall_s=round(time.time() - t0, 2)))
    print('CAL139 DONE tokens', TOTAL, 'leak disjoint', len(cal_char64), len(eval_char64), 'skipped', skipped_leak, flush=True)


if __name__ == '__main__':
    main()
