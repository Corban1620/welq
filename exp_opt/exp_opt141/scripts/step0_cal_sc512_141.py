"""exp141 Step 0b: cal_sc512_nemotron — >=85% self-sampled trace (~512k tokens, zero leakage).

Reuses exp140's 24 on-policy windows/bucket (161,341 generated response tokens) and generates
31 additional on-policy windows/bucket (253,952 stream tokens) with the fast exp140 engine,
plus 8 balanced cal_bal_nemotron diversity anchors/bucket: 63 windows/bucket x 4 buckets x 2048
= 516,096 tokens (87.3% on-policy, 12.7% anchors), strict 64-char/SHA256 zero leakage vs eval.
"""
from __future__ import annotations
import os, sys, json, time, re, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT / 'exp_opt/exp_opt115/work/pydeps'), str(ROOT),
                str(ROOT / 'exp_opt/exp_opt141/scripts')]
import numpy as np, torch
import common141 as C
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_forward

CAL_QWEN = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt127_work/cal_bal_qwen4.pt')
Q4_MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
BUCKET_NAMES = ['B1_code_diffs_agentic', 'B2_math_formal', 'B3_tools_json', 'B4_web_multiturn_chat']
WIN = 2048; NWIN_BUCKET = 63; NWIN_ONPOL = 55; NWIN_STATIC = 8
NEW_ONPOL = 31; ONPOL_EXIST = 24
STATIC_IDX = [0, 6, 12, 18, 24, 30, 36, 42]


def parse_qwen4_window(qtok, ids):
    s = qtok.decode([int(x) for x in ids], skip_special_tokens=False)
    parts = re.split(r'<\|im_start\|>', s)
    msgs = []
    for p in parts:
        if not p.strip(): continue
        role, sep, content = p.partition('\n')
        if not sep or role not in ('system', 'user', 'assistant'): continue
        content = content.split('<|im_end|>')[0]
        content = content.replace(' thinking</think>', '').replace(' thinking', '').replace('</think>', '')
        if content.strip(): msgs.append({'role': role, 'content': content})
    return msgs


def sample_logits(logits, temperature=0.8, top_p=0.95):
    x = logits.float() / float(temperature)
    v, idx = torch.sort(x, descending=True)
    p = torch.softmax(v, -1); c = torch.cumsum(p, -1)
    mask = c > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
    probs = torch.zeros_like(p); probs[keep] = p[keep]; probs = probs / probs.sum()
    j = int(torch.multinomial(probs, 1).item())
    return int(idx[j].item())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-new', type=int, default=640)
    ap.add_argument('--max-prompt', type=int, default=256)
    ap.add_argument('--temp', type=float, default=0.8)
    ap.add_argument('--top-p', type=float, default=0.95)
    args = ap.parse_args()
    out_path = C.RES / 'step0_cal_sc512_141.jsonl'
    if out_path.exists(): out_path.unlink()
    t_all = time.time(); torch.manual_seed(141)
    tok = C.load_tok()
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    qtok = load_qwen4_tokenizer(Q4_MIA)
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    ev_rows = [json.loads(l) for l in open(ev_path) if l.strip()]
    eval_char64 = set(); eval_prompts = set(); eval_texts = set()
    for r in ev_rows:
        eval_prompts.add(r['prompt_sha256']); eval_texts.add(r['ids_sha256'])
        for m in r['messages']: eval_char64 |= C.char64_set(m['content'])
    assert len(eval_char64) > 1000
    # existing exp140 trace
    prev = np.load(C.CAL140 / 'cal_sc_nemotron.npz')['tokens']
    assert prev.shape == (4, 48, WIN)
    prev_man = json.load(open(C.CAL140 / 'manifest140.json'))
    prev_onpol = prev[:, 0::2, :]  # 24 on-policy windows per bucket
    prev_consumed = {int(s['bucket']): int(s['prompts_used']) + int(s['skipped_leak']) + int(s['skipped_len'])
                     for s in prev_man['bucket_stats']}
    # candidates
    d = torch.load(str(CAL_QWEN), map_location='cpu', weights_only=False)
    assert d['normalized_64char_ngram_disjoint'] and d['manifest_prompt_hash_disjoint']
    cand = {b: [] for b in range(4)}; seen = set()
    for wi, (w_t, meta) in enumerate(zip(d['windows'], d['meta'])):
        b = int(meta['bucket']); ids = [int(x) for x in w_t[:int(meta['length'])].tolist()]
        msgs = parse_qwen4_window(qtok, ids)
        for i, m in enumerate(msgs):
            if m['role'] != 'user': continue
            sys_msgs = [m for m in msgs[:i] if m['role'] == 'system']
            ctx = sys_msgs[:1] + [m]
            h = C.sha(json.dumps(ctx, sort_keys=True, ensure_ascii=False))
            if h in seen: continue
            seen.add(h); cand[b].append((wi, i, ctx, meta.get('source')))
    print('[cal_sc512_141] candidates', {b: len(cand[b]) for b in range(4)}, 'prev_consumed', prev_consumed, flush=True)
    eng = NemotronEngine(str(C.OLD140), max_ctx=2048, verbose=False)
    eng.capture_graph(); eng.reset_state()
    eos = int(getattr(tok, 'eos_token_id', 11) or 11)
    new_onpol = {}; stats = []; total_gen_new = 0
    for b in range(4):
        t_b = time.time(); stream = []; gen_tokens = 0; prompts_used = 0; skipped_leak = 0; skipped_len = 0
        seen_resp = set()
        # consume the same prefix exp140 used, then generate new windows
        for idx, (wi, i, ctx, source) in enumerate(cand[b]):
            if idx < prev_consumed[b]:
                continue
            if len(stream) >= NEW_ONPOL * WIN:
                break
            try:
                txt = C.render_nemotron(tok, ctx, add_generation_prompt=True, enable_thinking=False)
            except Exception:
                continue
            ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
            if len(ids) < 8 or len(ids) > args.max_prompt:
                skipped_len += 1; continue
            ph = C.sha(json.dumps(ctx, sort_keys=True, ensure_ascii=False))
            if ph in eval_prompts or (C.char64_set(txt) & eval_char64):
                skipped_leak += 1; continue
            remaining = NEW_ONPOL * WIN - len(stream)
            nmax = min(args.max_new, max(1, remaining))
            eng.reset_state()
            if len(ids) <= 48:
                for tid in ids: eng.step(int(tid), use_graph=True)
                logits = eng.logits
            else:
                logits, _h, _pf = prefill_forward(eng, ids, write_state=True, return_logits=True)
            gen = []; cur_logits = logits
            for step_i in range(nmax):
                nxt = sample_logits(cur_logits, args.temp, args.top_p)
                if nxt == eos: break
                gen.append(nxt)
                if step_i + 1 >= nmax: break
                eng.step(nxt, use_graph=True); cur_logits = eng.logits
            if not gen: continue
            gtxt = tok.decode(gen, skip_special_tokens=False)
            if (C.char64_set(txt + gtxt) & eval_char64) or (C.char64_set(gtxt) & eval_char64):
                skipped_leak += 1; continue
            gh = C.sha(gtxt)
            if gh in seen_resp: continue
            seen_resp.add(gh)
            pair = ids + gen + [eos]
            stream.extend(pair); gen_tokens += len(gen); prompts_used += 1
            if prompts_used % 5 == 0:
                print(f'[cal_sc512_141] bucket {b} prompts {prompts_used} stream {len(stream)} gen {gen_tokens} wall {time.time()-t_b:.1f}s', flush=True)
        if len(stream) < NEW_ONPOL * WIN:
            raise RuntimeError(f'bucket {b} new stream {len(stream)} < {NEW_ONPOL * WIN}')
        stream = stream[:NEW_ONPOL * WIN]
        new_onpol[b] = np.asarray(stream, dtype=np.int32).reshape(NEW_ONPOL, WIN)
        total_gen_new += gen_tokens
        stats.append(dict(bucket=b, name=BUCKET_NAMES[b], prompts_used=prompts_used,
                          generated_tokens=gen_tokens, stream_tokens=len(stream),
                          skipped_leak=skipped_leak, skipped_len=skipped_len,
                          wall_s=round(time.time() - t_b, 1)))
        print(f'[cal_sc512_141] bucket {b} DONE prompts {prompts_used} gen {gen_tokens} wall {time.time()-t_b:.1f}s', flush=True)
    del eng; torch.cuda.empty_cache()
    # assemble 55 on-policy + 8 static per bucket
    bal = np.load(C.CAL139 / 'cal_bal_nemotron.npz')['tokens']
    assert bal.shape == (4, 48, WIN)
    out_tokens = np.zeros((4, NWIN_BUCKET, WIN), dtype=np.int32)
    for b in range(4):
        out_tokens[b, :ONPOL_EXIST] = prev_onpol[b]
        out_tokens[b, ONPOL_EXIST:NWIN_ONPOL] = new_onpol[b]
        for j, si in enumerate(STATIC_IDX):
            out_tokens[b, NWIN_ONPOL + j] = bal[b, si]
    # zero leakage full check
    onpol_ids = out_tokens[:, :NWIN_ONPOL, :].reshape(-1).tolist()
    cal_char64 = set()
    for a in range(0, len(onpol_ids), 4096):
        cal_char64 |= C.char64_set(tok.decode(onpol_ids[a:a+4096], skip_special_tokens=False))
    assert not (cal_char64 & eval_char64), f'onpolicy leakage {len(cal_char64 & eval_char64)}'
    all_ids = out_tokens.reshape(-1).tolist()
    blend_char64 = set()
    for a in range(0, len(all_ids), 4096):
        blend_char64 |= C.char64_set(tok.decode(all_ids[a:a+4096], skip_special_tokens=False))
    assert not (blend_char64 & eval_char64), f'blend leakage {len(blend_char64 & eval_char64)}'
    C.CAL.mkdir(parents=True, exist_ok=True)
    npz = C.CAL / 'cal_sc512_nemotron.npz'
    np.savez_compressed(npz, tokens=out_tokens)
    bucket_hashes = [hashlib.sha256(out_tokens[b].tobytes()).hexdigest() for b in range(4)]
    onpolicy_tokens = NWIN_ONPOL * WIN * 4
    static_tokens = NWIN_STATIC * WIN * 4
    man = dict(kind='cal_sc512_nemotron141', name='cal_sc512_nemotron', buckets=BUCKET_NAMES, n_buckets=4,
               windows_per_bucket=NWIN_BUCKET, window_len=WIN, total_tokens=int(out_tokens.size),
               onpolicy_windows_per_bucket=NWIN_ONPOL, static_windows_per_bucket=NWIN_STATIC,
               onpolicy_tokens=onpolicy_tokens, static_tokens=static_tokens,
               onpolicy_fraction=round(onpolicy_tokens / out_tokens.size, 4),
               new_onpolicy_tokens=NEW_ONPOL * WIN * 4,
               prev_generated_response_tokens=int(prev_man['generated_response_tokens']),
               new_generated_response_tokens=int(total_gen_new),
               generated_response_tokens=int(prev_man['generated_response_tokens']) + int(total_gen_new),
               tokens_sha256=hashlib.sha256(out_tokens.tobytes()).hexdigest(),
               per_bucket_sha256=bucket_hashes,
               tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
               template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
               eval_suite_sha256=ev_man['suite_sha256'],
               cal_bal_nemotron_sha256=C.sha256_file(C.CAL139 / 'cal_bal_nemotron.npz'),
               source_qwen_cal_sha256=C.sha256_file(CAL_QWEN),
               zero_leakage=True,
               leakage_method='normalized 64-char substring sets disjoint (on-policy + blended decoded streams vs eval messages) + prompt SHA256 disjoint',
               eval_char64_windows=len(eval_char64), cal_char64_windows=len(cal_char64),
               blend_char64_windows=len(blend_char64),
               sampling=dict(temperature=args.temp, top_p=args.top_p, max_new=args.max_new,
                             max_prompt_tokens=args.max_prompt),
               bucket_stats=stats)
    (C.CAL / 'manifest141.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    rec = {k: v for k, v in man.items() if k != 'bucket_stats'}
    rec['wall_s'] = round(time.time() - t_all, 1); rec['bucket_stats'] = stats
    C.append(out_path, rec)
    print('CAL_SC512_141 DONE', json.dumps({k: rec[k] for k in ('total_tokens','onpolicy_tokens','static_tokens','onpolicy_fraction','new_onpolicy_tokens','generated_response_tokens','zero_leakage','wall_s')}), flush=True)

if __name__ == '__main__':
    main()
