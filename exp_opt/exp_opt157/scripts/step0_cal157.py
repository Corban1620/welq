"""exp157 Step 1: zero-leakage on-policy cal_sc_nemochonk (5 buckets x 40 x 2048 = 409,600 tokens).

35 on-policy windows/bucket (358,400 tokens, 87.5%) self-sampled from frozen exp146
WELQ NemoChonk 2.18bpw engine (T=0.8, top_p=0.95, top_k=50, EOS suppressed) conditioned
on held-out Mia-11 prompt prefixes; 5 diversity anchor windows/bucket (51,200, 12.5%)
from held-out Mia-11/cal146 off-policy streams. Strict 64-char + SHA256 zero overlap
with frozen 11-domain eval and WT2 32x2048 slice.
"""
from __future__ import annotations
import os, sys, json, time, re, hashlib, argparse, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import torch
import common157 as C

EOS = 2
GEN_DIR = C.CAL / 'gen'
DOMAIN_BUCKET = {
    'Code Generation': 0, 'Code Editing': 0, 'Agentic Coding': 0,
    'Tools (Parallel)': 1, 'Tools (Single)': 1, 'Tools (Multi-Step)': 1, 'Tools (No-Call)': 1,
    'General Chat': 4, 'Multi-Turn Chat': 4, 'Short Chat': 4,
}


@torch.no_grad()
def sample_logits(logits, gen, temperature=0.8, top_p=0.95, top_k=50):
    # Few GPU ops + tiny 50-row D2H copy; numpy top_p sampling avoids per-token GPU sync storm.
    x = logits.detach()
    if x.ndim == 2:
        x = x[0]
    x = x / float(temperature)
    x[EOS] = float('-inf')
    k = int(min(top_k, x.numel()))
    vv, ii = torch.topk(x, k)
    vals = vv.cpu().numpy().astype(np.float64)
    idx = ii.cpu().numpy()
    vals = vals - vals.max()
    p = np.exp(vals); p /= p.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(-p)
        sp = p[order]; cum = np.cumsum(sp)
        keep = np.ones_like(cum, dtype=bool)
        keep[1:] = cum[:-1] < float(top_p)
        sp = sp[keep]; sp = sp / sp.sum(); si = idx[order][keep]
    else:
        si = idx; sp = p
    # use torch generator for deterministic shared RNG across GPU/CPU sampling
    u = float(torch.rand(1, generator=gen, device=gen.device).item())
    c = 0.0; choice = len(si) - 1
    for j, pj in enumerate(sp.tolist()):
        c += pj
        if u <= c:
            choice = j; break
    return int(si[choice])


def bucket_prompt_bank(tok, rows, forbid64, forbid_hashes):
    banks = {b: [] for b in range(5)}
    math_idx = 0
    for r in rows:
        dom = r['domain']
        if dom == 'Mathematics':
            b = 2 if (math_idx % 2 == 0) else 3
            math_idx += 1
        else:
            b = DOMAIN_BUCKET.get(dom)
        if b is None:
            continue
        msgs_all = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        # every user/tool boundary before an assistant message becomes a prompt
        for ai, m in enumerate(msgs_all):
            if m['role'] != 'assistant':
                continue
            pref = msgs_all[:ai]
            if not pref or pref[-1]['role'] not in ('user', 'tool'):
                continue
            if pref[-1]['role'] == 'user' and not str(pref[-1].get('content', '')).strip():
                continue
            # require at least one user message
            if not any(x['role'] == 'user' for x in pref):
                continue
            try:
                txt = C.render_nemochonk(tok, pref, add_generation_prompt=True)
                ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
            except Exception:
                continue
            if not ids:
                continue
            # prompt prefixes come only from held-out Mia-11 rows; final cal windows
            # (generated tokens only) are strictly checked against eval/WT2 below.
            ptext = '\n'.join(str(x.get('content', '')) for x in pref)
            ph = C.sha(json.dumps(pref, sort_keys=True, ensure_ascii=False))
            if ph in forbid_hashes:
                continue
            if len(ids) > 256:
                ids = ids[-256:]
            # dedup by prompt ids hash
            key = hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()
            if any(x['key'] == key for x in banks[b]):
                continue
            banks[b].append(dict(id=r['id'], src_domain=dom, prefix_msgs=ai, prompt_ids=ids,
                                 prompt_sha256=ph, key=key, prompt_len=len(ids),
                                 text=ptext))
    for b in range(5):
        assert len(banks[b]) >= 2, (b, len(banks[b]))
    return banks


def build_anchors(tok, rows, forbid64, forbid_hashes, leak):
    """Off-policy diversity anchors from public cal_bal_muse windows (re-tokenized NemoChonk),
    strictly re-filtered for 0 overlap vs frozen eval 11-domain content and WT2 32x2048."""
    from transformers import AutoTokenizer
    mtok = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'))
    z = np.load(str(ROOT / 'exp_opt/exp_opt138/work/cal_bal_muse/cal_bal_muse.npz'))['tokens']  # [4,32,2048]
    muse_to_bucket = {0: 0, 1: 2, 2: 1, 3: 4}  # code, math, tools, chat
    per_b = {b: [] for b in range(5)}
    for mb in range(4):
        b0 = muse_to_bucket[mb]
        for wi in range(z.shape[1]):
            txt = mtok.decode(z[mb, wi].tolist(), skip_special_tokens=False)
            if C.char64_set(txt) & forbid64:
                continue
            ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
            if len(ids) < C.WINDOW_LEN:
                continue
            arr = np.asarray(ids[:C.WINDOW_LEN], dtype=np.int32)
            t2 = tok.decode(arr.tolist(), skip_special_tokens=False)
            if C.char64_set(t2) & forbid64:
                continue
            if C.sha(t2) in forbid_hashes:
                continue
            if mb == 1:
                # disjoint split of public math windows: even -> Math, odd -> Reasoning
                target = 2 if (wi % 2 == 0) else 3
                if len(per_b[target]) < 12 and not any(np.array_equal(arr, x) for x in per_b[target]):
                    per_b[target].append(arr)
            else:
                if any(np.array_equal(arr, x) for x in per_b[b0]):
                    continue
                per_b[b0].append(arr)
    anchors = np.zeros((len(C.BUCKETS), C.ANCHOR_PER_BUCKET, C.WINDOW_LEN), dtype=np.int32)
    meta = {}
    for b in range(5):
        assert len(per_b[b]) >= C.ANCHOR_PER_BUCKET, (b, len(per_b[b]))
        for i in range(C.ANCHOR_PER_BUCKET):
            anchors[b, i] = per_b[b][i]
        meta[str(b)] = [hashlib.sha256(anchors[b, i].tobytes()).hexdigest()[:16] for i in range(C.ANCHOR_PER_BUCKET)]
    return anchors, meta


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=157)
    ap.add_argument('--max-gen-windows', type=int, default=0)
    ap.add_argument('--greedy', action='store_true', help='greedy on-policy self-generation (faster, no topk sampling)')
    ap.add_argument('--assemble-only', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    out = C.RES / 'step0_cal157.jsonl'
    if out.exists(): out.unlink()
    C.CAL.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    leak = json.load(open(C.EVAL / 'leak_index157.json'))
    forbid64 = set(leak['eval_char64']) | set(leak['wt2_char64'])
    forbid_hashes = (set(leak['eval_prompt_hashes']) | set(leak['eval_text_hashes']) |
                     set(leak['eval_ids_hashes']) | set(leak['wt2_window_hashes']))
    tok = C.load_tok(C.SRC_ROOT)
    eval_ids = {json.loads(l)['id'] for l in open(C.EVAL / 'eval_nemochonk_11domain.jsonl') if l.strip()}
    src_rows = [json.loads(l) for l in open(C.MIA11) if l.strip()]
    held = [r for r in src_rows if r['id'] not in eval_ids]
    banks = bucket_prompt_bank(tok, held, forbid64, forbid_hashes)
    anchors, anchor_meta = build_anchors(tok, held, forbid64, forbid_hashes, leak)
    print('[cal157] prompt banks ' + ' '.join(f'b{b}:{len(banks[b])}' for b in range(5)), flush=True)
    # on-policy generation with frozen v146 engine
    eng = None
    if not args.assemble_only:
        from welq.engine.nemochonk_engine import NemoChonkEngine
        eng = NemoChonkEngine(C.FROZEN146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                              offload='hybrid', vram_budget_gb=14.0)
        eng.capture_graph(); eng.reset_state()
        print(f'[cal157] engine loaded/captured wall {time.time()-t0:.1f}s', flush=True)
    all_windows = np.zeros((len(C.BUCKETS), C.WIN_PER_BUCKET, C.WINDOW_LEN), dtype=np.int32)
    total_gen = 0; total_resp = 0; skipped_leak = 0; bucket_stats = []
    for b in range(5):
        tb = time.time()
        bank = banks[b]
        for w in range(C.ONPOL_PER_BUCKET):
            cache_f = GEN_DIR / f'b{b}_w{w:02d}.npy'
            if cache_f.exists():
                arr = np.load(str(cache_f))
                if arr.shape != (C.WINDOW_LEN,):
                    raise RuntimeError(f'bad cache {cache_f} {arr.shape}')
                all_windows[b, w] = arr
                total_gen += C.WINDOW_LEN; total_resp += 1
                continue
            if args.max_gen_windows and total_resp >= args.max_gen_windows:
                break
            if eng is None:
                raise RuntimeError(f'missing cache {cache_f} in assemble-only')
            attempts = 0
            while True:
                p = bank[(w + attempts * 5) % len(bank)]
                seed = int(args.seed + b * 100000 + w * 7919 + attempts * 104729)
                gen = torch.Generator(device=eng.dev).manual_seed(seed)
                prompt_ids = list(p['prompt_ids'])
                eng.reset_state()
                logits, _ = eng.prefill_layer_major(prompt_ids)
                toks = []
                if args.greedy:
                    cur = int(logits.argmax().item())
                    for i in range(C.WINDOW_LEN):
                        toks.append(cur)
                        if i + 1 < C.WINDOW_LEN:
                            eng.step(cur, use_graph=eng.captured)
                            cur = eng.get_argmax()
                else:
                    for i in range(C.WINDOW_LEN):
                        cur = sample_logits(logits, gen)
                        toks.append(cur)
                        if i + 1 < C.WINDOW_LEN:
                            eng.step(cur, use_graph=eng.captured)
                            logits = eng.logits
                torch.cuda.synchronize()
                arr = np.asarray(toks, dtype=np.int32)
                txt = tok.decode(toks, skip_special_tokens=False)
                c64 = C.char64_set(txt); h = C.sha(txt)
                if (c64 & forbid64) or (h in forbid_hashes):
                    skipped_leak += 1; attempts += 1
                    print(f'[cal157] b{b} w{w} leak -> resample attempt {attempts}', flush=True)
                    if attempts > 8: raise RuntimeError('too many leak resamples')
                    continue
                np.save(str(cache_f), arr)
                cache_f.with_suffix('.json').write_text(json.dumps(dict(
                    bucket=b, window=w, prompt_id=p['id'], prompt_sha256=p['prompt_sha256'],
                    prompt_len=len(prompt_ids), seed=seed, attempts=attempts,
                    text_sha256=h, arr_sha256=hashlib.sha256(arr.tobytes()).hexdigest()),
                    sort_keys=True))
                all_windows[b, w] = arr
                total_gen += C.WINDOW_LEN; total_resp += 1
                break
            if w % 5 == 4 or w == C.ONPOL_PER_BUCKET - 1:
                print(f'[cal157] b{b} onpolicy {w+1}/{C.ONPOL_PER_BUCKET} total_gen {total_gen} '
                      f'wall {time.time()-tb:.1f}s', flush=True)
        all_windows[b, C.ONPOL_PER_BUCKET:] = anchors[b]
        st = dict(bucket=b, name=C.BUCKETS[b], responses=C.ONPOL_PER_BUCKET,
                  generated_tokens=(C.ONPOL_PER_BUCKET - (sum(1 for w in range(C.ONPOL_PER_BUCKET) if not (GEN_DIR / f'b{b}_w{w:02d}.npy').exists()))) * C.WINDOW_LEN,
                  anchor_windows=C.ANCHOR_PER_BUCKET, prompt_bank=len(bank),
                  skipped_leakage=skipped_leak, wall_s=round(time.time() - tb, 1))
        bucket_stats.append(st)
        print('[cal157] BUCKET DONE', json.dumps(st, sort_keys=True), flush=True)
        np.save(str(C.CAL / f'bucket_{b}.npy'), all_windows[b])
        torch.cuda.empty_cache()
    if args.max_gen_windows:
        print('[cal157] partial run done total_resp', total_resp, flush=True)
        if eng is not None: eng.close()
        return
    # strict zero-leakage audit on every final window
    cal_char64 = set(); win_hashes = []; prompt_hashes = []
    cal_ids_hashes = set(); cal_text_hashes = set()
    for b in range(5):
        for w in range(C.WIN_PER_BUCKET):
            ids = all_windows[b, w].tolist()
            txt = tok.decode(ids, skip_special_tokens=False)
            c64 = C.char64_set(txt)
            assert not (c64 & forbid64), (b, w, '64char overlap')
            h = C.sha(txt)
            assert h not in forbid_hashes, (b, w, 'hash overlap')
            arr_sha = hashlib.sha256(all_windows[b, w].tobytes()).hexdigest()
            assert arr_sha not in forbid_hashes
            cal_char64 |= c64; win_hashes.append(h); cal_ids_hashes.add(arr_sha)
            cal_text_hashes.add(h)
            prompt_hashes.append(C.sha(C.norm_text(txt)))
    assert len(set(win_hashes)) == C.CAL_TOKENS // C.WINDOW_LEN, 'duplicate cal windows'
    np.savez_compressed(C.CAL_NPZ, tokens=all_windows)
    per_sha = [hashlib.sha256(all_windows[b].tobytes()).hexdigest() for b in range(5)]
    tokens_sha = hashlib.sha256(all_windows.tobytes()).hexdigest()
    ev_man = json.load(open(C.EVAL / 'manifest157.json'))
    wm = json.load(open(C.WT2 / 'manifest157.json'))
    meta = dict(
        kind='cal_sc_nemochonk157', name='cal_sc_nemochonk',
        model='frozen exp_opt146 WELQ NemoChonk-Nano-95B 2.18bpw',
        engine=('NemoChonkEngine K=0 bf16 KV heated full graph; greedy on-policy T=0; EOS suppressed'
                if args.greedy else 'NemoChonkEngine K=0 bf16 KV heated full graph; T=0.8 top_p=0.95 top_k=50; EOS suppressed'),
        buckets=C.BUCKETS, n_buckets=5, windows_per_bucket=C.WIN_PER_BUCKET,
        window_len=C.WINDOW_LEN, total_tokens=int(all_windows.size),
        bucket_tokens=[C.WIN_PER_BUCKET * C.WINDOW_LEN] * 5,
        onpolicy_windows_per_bucket=C.ONPOL_PER_BUCKET,
        anchor_windows_per_bucket=C.ANCHOR_PER_BUCKET,
        onpolicy_tokens=C.ONPOL_TOKENS, anchor_tokens=C.ANCHOR_TOKENS,
        onpolicy_fraction=round(C.ONPOL_TOKENS / C.CAL_TOKENS, 4),
        generated_response_tokens=int(total_gen), responses=int(total_resp),
        skipped_leakage=int(skipped_leak), zero_leakage=True,
        leakage_method='0 overlap of normalized 64-char substring sets and SHA256 hashes vs frozen eval messages and WT2 32x2048 slice',
        eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wm['npz_sha256'],
        tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
        tokens_sha256=tokens_sha, per_bucket_sha256=per_sha,
        bucket_stats=bucket_stats, anchor_meta=anchor_meta,
        prompt_bank_counts={str(b): len(banks[b]) for b in range(5)},
        eval_char64_windows=len(set(leak['eval_char64'])),
        wt2_char64_windows=len(set(leak['wt2_char64'])),
        cal_char64_windows=len(cal_char64), version=1)
    C.CAL_MANIFEST.write_text(json.dumps(meta, indent=2, sort_keys=True))
    rec = dict(kind='step0_cal157', cal_path=str(C.CAL_NPZ), manifest_path=str(C.CAL_MANIFEST),
               total_tokens=C.CAL_TOKENS, onpolicy_tokens=C.ONPOL_TOKENS,
               anchor_tokens=C.ANCHOR_TOKENS,
               onpolicy_fraction=round(C.ONPOL_TOKENS / C.CAL_TOKENS, 4),
               generated_response_tokens=int(total_gen), responses=int(total_resp),
               skipped_leakage=int(skipped_leak), zero_leakage=True, overlap=0,
               cal_char64_windows=len(cal_char64), tokens_sha256=tokens_sha,
               per_bucket_sha256=per_sha, cal_npz_sha256=C.sha256_file(C.CAL_NPZ),
               cal_manifest_sha256=C.sha256_file(C.CAL_MANIFEST),
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wm['npz_sha256'],
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('CAL_SC157 DONE', json.dumps(rec, sort_keys=True), flush=True)
    if eng is not None: eng.close()


if __name__ == '__main__':
    main()
