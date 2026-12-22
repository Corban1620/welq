"""exp144 Step 0: cal_sc 4 buckets x 24 windows x 2048 = 196,608 tokens.

>=85% on-policy (84/96 windows = 87.5%) self-sampled from BF16 Qwen3-4B using prompts
derived from non-eval/non-tail public conversations; <=15% diversity anchors drawn from
the frozen off-policy balanced calibration. Strict zero leakage vs eval + tail subset
(64-char normalized substring sets + prompt/text SHA256).
"""
from __future__ import annotations
import os, sys, json, time, math, hashlib, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import common144 as C

WIN = 2048
NWIN_B = 24
NWIN_ONPOL = 21
NWIN_ANCHOR = 3
TARGET_STREAM = NWIN_ONPOL * WIN


@torch.no_grad()
def gen_batch(model, tok, prompt_ids_list, max_new, seed, device='cuda:0'):
    eos = int(tok.eos_token_id)
    pad = eos
    maxlen = max(len(x) for x in prompt_ids_list)
    inp = torch.full((len(prompt_ids_list), maxlen), pad, dtype=torch.long, device=device)
    att = torch.zeros_like(inp)
    for i, ids in enumerate(prompt_ids_list):
        inp[i, maxlen - len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)
        att[i, maxlen - len(ids):] = 1
    torch.manual_seed(seed)
    out = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new,
                         do_sample=True, temperature=0.8, top_p=0.95, top_k=50,
                         eos_token_id=eos, pad_token_id=pad, use_cache=True,
                         min_new_tokens=16)
    new = out[:, maxlen:].cpu().tolist()
    res = []
    for row in new:
        seq = []
        for t in row:
            seq.append(int(t))
            if int(t) == eos:
                break
        res.append(seq)
    del inp, att, out
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-new', type=int, default=768)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=144)
    args = ap.parse_args()
    t0 = time.time(); out = C.RES / 'step0_cal_sc144.jsonl'
    if out.exists(): out.unlink()
    C.CAL.mkdir(parents=True, exist_ok=True)
    snap = C.find_snap(); tok = C.load_tok(snap)
    ev_man = json.load(open(C.EVAL / 'manifest144.json'))
    epath = C.EVAL / ev_man['suite_file']
    assert C.sha256_file(epath) == ev_man['suite_sha256']
    ev_rows = [json.loads(l) for l in open(epath) if l.strip()]
    eval_char64 = set(); eval_prompts = set(); eval_texts = set()
    for r in ev_rows:
        eval_prompts.add(r['prompt_sha256'])
        eval_texts.add(r['ids_sha256'])
        for m in r['messages']:
            eval_char64 |= C.char64_set(m['content'])
    tail_man = json.load(open(C.TAIL / 'manifest144.json'))
    tail_tok = np.load(C.TAIL / 'tail_qwen3.npz')['tokens']
    tail_text = tok.decode(tail_tok.reshape(-1).tolist(), skip_special_tokens=False)
    tail_char64 = C.char64_set(tail_text)
    assert not (tail_char64 & eval_char64)
    pman = json.load(open(C.CAL / 'prompts144.json'))
    prompts = {int(b): pman['prompts_by_bucket'][str(b)] for b in range(4)}
    off = np.load(C.CAL_OFF / 'cal_bal_qwen3.npz')['tokens']
    model = C.load_model(snap)
    model.eval()
    eos = int(tok.eos_token_id)
    all_tokens = np.zeros((4, NWIN_B, WIN), dtype=np.int32)
    bucket_stats = []; total_gen = 0
    for b in range(4):
        tb = time.time(); stream = []; gen_tokens = 0; responses = 0
        skipped_leak = 0; skipped_empty = 0; seen_resp = set()
        plist = prompts[b]
        assert plist, b
        cursor = 0; batch_i = 0
        while len(stream) < TARGET_STREAM:
            # build batch cycling prompts deterministically with varying seeds
            batch_p = []
            for j in range(args.batch):
                p = plist[cursor % len(plist)]
                cursor += 1
                batch_p.append(p)
            ids_batch = [p['prompt_ids'] for p in batch_p]
            seed_b = args.seed + b * 10000 + batch_i
            gens = gen_batch(model, tok, ids_batch, args.max_new, seed_b)
            batch_i += 1
            for p, gen in zip(batch_p, gens):
                if not gen:
                    skipped_empty += 1; continue
                gtxt = tok.decode(gen, skip_special_tokens=False)
                g64 = C.char64_set(gtxt)
                if (g64 & eval_char64) or (g64 & tail_char64):
                    skipped_leak += 1; continue
                gh = C.sha(gtxt)
                if gh in seen_resp:
                    skipped_empty += 1; continue
                seen_resp.add(gh)
                seq = list(p['prompt_ids']) + list(gen)
                if seq[-1] != eos:
                    seq.append(eos)
                stream.extend(seq)
                gen_tokens += len(gen); responses += 1
            print(f'[cal_sc144] b{b} stream {len(stream)}/{TARGET_STREAM} resp {responses} gen {gen_tokens} '
                  f'batch {batch_i} wall {time.time()-tb:.1f}s', flush=True)
        arr = np.asarray(stream[:TARGET_STREAM], dtype=np.int32).reshape(NWIN_ONPOL, WIN)
        all_tokens[b, :NWIN_ONPOL] = arr
        # diversity anchors from frozen off-policy balanced calibration (3 windows/bucket)
        anchor_idx = [0, 5, 10]
        all_tokens[b, NWIN_ONPOL:] = off[b, anchor_idx].astype(np.int32)
        total_gen += gen_tokens
        st = dict(bucket=b, name=C.BUCKET_NAMES[b], responses=responses,
                  generated_tokens=gen_tokens, stream_tokens=len(stream),
                  skipped_leak=skipped_leak, skipped_empty=skipped_empty,
                  anchor_offpolicy_indices=anchor_idx, wall_s=round(time.time() - tb, 1))
        bucket_stats.append(st)
        print('[cal_sc144] BUCKET DONE', json.dumps(st), flush=True)
        del model
        torch.cuda.empty_cache()
        model = C.load_model(snap); model.eval()
    del model; torch.cuda.empty_cache()
    all_ids = all_tokens.reshape(-1).tolist()
    cal_char64 = set()
    for a in range(0, len(all_ids), 4096):
        cal_char64 |= C.char64_set(tok.decode(all_ids[a:a + 4096], skip_special_tokens=False))
    ov_e = cal_char64 & eval_char64; ov_t = cal_char64 & tail_char64
    assert not ov_e, f'eval leakage {len(ov_e)}'
    assert not ov_t, f'tail leakage {len(ov_t)}'
    # prompt hash disjointness
    for b in range(4):
        for p in prompts[b]:
            assert p['prompt_sha256'] not in eval_prompts
    path = C.CAL / 'cal_sc_qwen3.npz'
    np.savez_compressed(path, tokens=all_tokens)
    per_sha = [hashlib.sha256(all_tokens[b].tobytes()).hexdigest() for b in range(4)]
    onpol_tokens = NWIN_ONPOL * WIN * 4; anchor_tokens = NWIN_ANCHOR * WIN * 4
    man = dict(kind='cal_sc_qwen3_144', name='cal_sc_qwen3', buckets=C.BUCKET_NAMES, n_buckets=4,
               windows_per_bucket=NWIN_B, window_len=WIN, total_tokens=int(all_tokens.size),
               onpolicy_windows_per_bucket=NWIN_ONPOL, anchor_windows_per_bucket=NWIN_ANCHOR,
               onpolicy_tokens=onpol_tokens, anchor_tokens=anchor_tokens,
               onpolicy_fraction=round(onpol_tokens / all_tokens.size, 4),
               generated_response_tokens=int(total_gen), responses=int(sum(x['responses'] for x in bucket_stats)),
               tokens_sha256=hashlib.sha256(all_tokens.tobytes()).hexdigest(),
               per_bucket_sha256=per_sha,
               tokenizer_sha256=ev_man['tokenizer_sha256'], eval_suite_sha256=ev_man['suite_sha256'],
               tail_raw_ids_sha256=tail_man['raw_ids_sha256'],
               zero_leakage=True,
               leakage_method='normalized 64-char substring sets disjoint (decoded cal vs eval messages and tail text) + prompt SHA256 disjoint',
               eval_char64_windows=len(eval_char64), tail_char64_windows=len(tail_char64),
               cal_char64_windows=len(cal_char64),
               sampling=dict(temperature=0.8, top_p=0.95, top_k=50, max_new=args.max_new, batch=args.batch),
               bucket_stats=bucket_stats)
    (C.CAL / 'manifest144.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    rec = {k: v for k, v in man.items() if k != 'bucket_stats'}
    rec['wall_s'] = round(time.time() - t0, 1); rec['bucket_stats'] = bucket_stats
    C.append(out, rec)
    print('CAL_SC144 DONE', json.dumps({k: rec[k] for k in ('total_tokens','onpolicy_tokens','anchor_tokens','onpolicy_fraction','generated_response_tokens','zero_leakage','wall_s')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
