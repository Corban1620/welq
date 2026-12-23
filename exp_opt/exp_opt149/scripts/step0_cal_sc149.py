"""exp149 Step 0.1: on-policy zero-leakage cal_sc_qwen4.

4 buckets x 48 windows x 2048 = 393,216 tokens.
  * 42 on-policy windows/bucket (344,064 tokens, 87.5%) self-sampled from frozen
    v127 2.5bpw engine with T=0.8, top_p=0.95, top_k=50 on public non-leaking
    prompt prefixes drawn from cal_bal_qwen4 windows.
  * 6 diversity anchor windows/bucket (49,152 tokens, 12.5%) from disjoint
    cal_bal_qwen4 windows of the same bucket.
Strict zero leakage verified against all 160 frozen Mia-11 conversations:
SHA256 normalized prompt hashes, every normalized 64-char sliding window, and
whole normalized containment; resamples any response colliding with the manifest.
"""
from __future__ import annotations
import os, sys, json, time, math, hashlib, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts')]
import numpy as np
import torch
import common149 as C
from welq.engine.qwen4_engine import Qwen4Engine

EOS = 248044


def sample_np(logits_gpu, rng, temperature=0.8, top_p=0.95, top_k=50):
    """Fast exact-numpy top-k/top-p sampler on a 1 MB logits row (masks EOS)."""
    z = logits_gpu.detach().float().cpu().numpy().astype(np.float64, copy=True)
    for _e in C.EOS_MASK:
        z[int(_e)] = -np.inf
    k = int(top_k or 0)
    if 0 < k < z.size:
        idx = np.argpartition(z, -k)[-k:]
    else:
        idx = np.arange(z.size)
    vals = z[idx] / float(temperature)
    vals = vals - vals.max()
    p = np.exp(vals); p = p / p.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(p)[::-1]
        ps = p[order]
        cum = np.cumsum(ps)
        keep = (cum - ps) < top_p
        if not keep.any(): keep[0] = True
        ps = ps[keep]; ps = ps / ps.sum()
        idx = idx[order[keep]]; p = ps
    j = int(rng.choice(len(idx), p=p))
    return int(idx[j])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-new', type=int, default=C.WINDOW_LEN)
    ap.add_argument('--prompt-tokens', type=int, default=256)
    ap.add_argument('--max-ctx', type=int, default=2560)
    ap.add_argument('--seed', type=int, default=149)
    args = ap.parse_args()
    out_jsonl = C.RES / 'step0_cal_sc149.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    t0 = time.time()
    idx = C.load_manifest_leak_index()
    man_sha = hashlib.sha256((ROOT / 'welq/eval/MANIFEST.json').read_bytes()).hexdigest()
    tok = C.load_qwen4_tok()
    tok_sha = C.sha256_file(C.TOKDIR / 'tokenizer.json')

    cal_bal = torch.load(str(C.CAL_BAL), map_location='cpu', weights_only=False)
    wins = cal_bal['windows']; bks = cal_bal['buckets'].tolist()
    assert len(wins) == 448 and len(bks) == 448
    by_b = {b: [i for i, x in enumerate(bks) if int(x) == b] for b in range(4)}
    # prompt windows = first 42 per bucket; anchors = last 6 per bucket (disjoint)
    prompt_idx = {b: by_b[b][:C.ONPOL_PER_BUCKET] for b in range(4)}
    anchor_idx = {}; anchor_src = {}
    for b in range(4):
        rem = [i for i in by_b[b] if i not in set(prompt_idx[b])]
        toks = []; used = []
        for i in rem:
            used.append(i); toks.extend(int(x) for x in wins[i].tolist())
            if len(toks) >= C.ANCHOR_PER_BUCKET * C.WINDOW_LEN:
                break
        assert len(toks) >= C.ANCHOR_PER_BUCKET * C.WINDOW_LEN, (b, len(toks))
        anchor_src[b] = np.asarray(toks[:C.ANCHOR_PER_BUCKET * C.WINDOW_LEN], dtype=np.int32).reshape(C.ANCHOR_PER_BUCKET, C.WINDOW_LEN)
        anchor_idx[b] = used
    assert all(len(prompt_idx[b]) == C.ONPOL_PER_BUCKET for b in range(4))
    assert all(len(anchor_idx[b]) >= 1 for b in range(4))
    assert not (set(sum(prompt_idx.values(), [])) & set(sum(anchor_idx.values(), [])))

    cache_dir = C.WORK / 'cal' / 'buckets'
    cache_dir.mkdir(parents=True, exist_ok=True)
    engine = None
    def get_engine():
        nonlocal engine
        if engine is None:
            engine = Qwen4Engine(str(C.V127), device=C.DEV, max_ctx=args.max_ctx,
                                 kv_dtype='bf16', verbose=False, model_dir=str(C.BASE))
            engine.capture_graph(); engine.reset_state()
        return engine
    all_windows = np.zeros((4, C.WIN_PER_BUCKET, C.WINDOW_LEN), dtype=np.int32)
    bucket_stats = []
    total_gen = 0; total_responses = 0; skipped_leak = 0
    sampling = dict(temperature=0.8, top_p=0.95, top_k=50, max_new=int(args.max_new),
                    suppress_eos=True, engine='v127', kv_dtype='bf16', prompt_tokens=int(args.prompt_tokens))
    for b in range(4):
        tb = time.time()
        cache_file = cache_dir / f'b{b}_onpolicy.npy'
        got = 0; attempts = 0; gen_tokens = 0; responses = 0; skip_b = 0
        stream_windows = []
        if cache_file.exists():
            arr_cached = np.load(str(cache_file))
            if arr_cached.shape == (C.ONPOL_PER_BUCKET, C.WINDOW_LEN):
                stream_windows = [arr_cached[i] for i in range(arr_cached.shape[0])]
                got = arr_cached.shape[0]; attempts = got; responses = got; gen_tokens = got * C.WINDOW_LEN
                print(f'[cal_sc149] b{b} loaded cached onpolicy {got}/{C.ONPOL_PER_BUCKET}', flush=True)
        p_order = list(prompt_idx[b])
        eng = get_engine() if got < C.ONPOL_PER_BUCKET else None
        # cycle prompts deterministically if a response leaks; new seed each attempt
        while got < C.ONPOL_PER_BUCKET:
            pi = p_order[got % len(p_order)] if attempts < len(p_order) else p_order[(attempts - len(p_order)) % len(p_order)]
            # each attempt uses a distinct prompt/seed; prefer unused prompt first
            if attempts < len(p_order):
                pi = p_order[attempts]
            else:
                pi = p_order[(attempts + b * 7) % len(p_order)]
            prompt = wins[pi][:args.prompt_tokens].tolist()
            assert len(prompt) >= 32
            seed = int(args.seed + b * 100000 + attempts * 7919)
            rng = np.random.default_rng(seed)
            eng.reset_state()
            eng.prefill_chunked(prompt, chunk_size=256)
            toks = []
            for t in range(args.max_new):
                nt = sample_np(eng.logits, rng, 0.8, 0.95, 50)
                toks.append(int(nt))
                if t + 1 < args.max_new:
                    eng.run_token(int(nt), use_graph=True, sync=True)
            txt = tok.decode(toks, skip_special_tokens=False)
            ctx_txt = tok.decode(prompt, skip_special_tokens=False) + txt
            leaked, why = C.detect_leak(ctx_txt, idx)
            attempts += 1
            if leaked:
                skip_b += 1; skipped_leak += 1
                print(f'[cal_sc149] b{b} attempt {attempts} prompt {pi} leak {why} (skip)', flush=True)
                if attempts > len(p_order) * 6:
                    raise RuntimeError(f'bucket {b}: too many leak resamples')
                continue
            stream_windows.append(np.asarray(toks, dtype=np.int32))
            got += 1; responses += 1; gen_tokens += len(toks)
            if got % 6 == 0 or got == C.ONPOL_PER_BUCKET:
                print(f'[cal_sc149] b{b} onpolicy {got}/{C.ONPOL_PER_BUCKET} attempts {attempts} '
                      f'gen {gen_tokens} wall {time.time()-tb:.1f}s', flush=True)
        arr_on = np.stack(stream_windows, 0)
        assert arr_on.shape == (C.ONPOL_PER_BUCKET, C.WINDOW_LEN)
        np.save(str(cache_file), arr_on)
        all_windows[b, :C.ONPOL_PER_BUCKET] = arr_on
        # anchors: deterministic 2048-token stream from disjoint cal_bal windows
        anc = anchor_src[b].copy()
        assert anc.shape == (C.ANCHOR_PER_BUCKET, C.WINDOW_LEN)
        all_windows[b, C.ONPOL_PER_BUCKET:] = anc
        # verify anchor windows are non-leaking (cal_bal windows verified; recheck concatenated stream)
        for i in range(C.ANCHOR_PER_BUCKET):
            txt = tok.decode(anc[i].tolist(), skip_special_tokens=False)
            leaked, why = C.detect_leak(txt, idx)
            assert not leaked, (b, i, why)
        total_gen += gen_tokens; total_responses += responses
        st = dict(bucket=b, name=C.BUCKETS[b], responses=responses, generated_tokens=gen_tokens,
                  attempts=attempts, skipped_leak=skip_b,
                  onpolicy_windows=int(C.ONPOL_PER_BUCKET),
                  anchor_windows=int(C.ANCHOR_PER_BUCKET),
                  prompt_window_indices=[int(x) for x in prompt_idx[b]],
                  anchor_window_indices=[int(x) for x in anchor_idx[b]],
                  wall_s=round(time.time() - tb, 1))
        bucket_stats.append(st)
        print('[cal_sc149] BUCKET DONE', json.dumps(st), flush=True)
        torch.cuda.empty_cache()
    del engine; gc.collect(); torch.cuda.empty_cache()

    # full zero-leakage audit of every window + raw token hashes
    cal_char64 = set(); window_hashes = []; prompt_hashes = []
    for b in range(4):
        for w in range(C.WIN_PER_BUCKET):
            ids = all_windows[b, w].tolist()
            txt = tok.decode(ids, skip_special_tokens=False)
            leaked, why = C.detect_leak(txt, idx)
            assert not leaked, (b, w, why)
            window_hashes.append(C.sha(txt))
            prompt_hashes.append(C.sha(C.norm_text(txt)))
            cal_char64 |= C.char64_set(txt)
    assert len(set(window_hashes)) == 192, 'duplicate calibration windows'
    assert len(set(prompt_hashes)) == 192
    np.savez_compressed(C.CAL_SC_NPZ, tokens=all_windows)
    per_sha = [hashlib.sha256(all_windows[b].tobytes()).hexdigest() for b in range(4)]
    tokens_sha = hashlib.sha256(all_windows.tobytes()).hexdigest()
    meta = dict(name='cal_sc_qwen4_exp149', model='v127', onpolicy_engine='welq v127 2.5bpw',
                buckets=C.BUCKETS, n_buckets=4,
                windows_per_bucket=C.WIN_PER_BUCKET, window_len=C.WINDOW_LEN,
                total_tokens=int(all_windows.size), bucket_tokens=[C.BUCKET_TARGET] * 4,
                onpolicy_windows_per_bucket=C.ONPOL_PER_BUCKET,
                anchor_windows_per_bucket=C.ANCHOR_PER_BUCKET,
                onpolicy_tokens=C.ONPOL_TOKENS, anchor_tokens=C.ANCHOR_TOKENS,
                onpolicy_fraction=round(C.ONPOL_TOKENS / C.TOTAL_TARGET, 4),
                generated_response_tokens=int(total_gen), responses=int(total_responses),
                skipped_leakage=int(skipped_leak), zero_leakage=True,
                leakage_method='strict per-window and full-stream normalized SHA256 prompt hash, '
                               '64-char sliding-window disjointness and normalized containment vs all 160 Mia-11 convs',
                manifest_sha256=man_sha, eval_suite_sha256=man_sha,
                tokenizer_sha256=tok_sha, source='cal_bal_qwen4 window prefixes (zero-leak verified)',
                prompt_tokens=int(args.prompt_tokens), sampling=sampling,
                tokens_sha256=tokens_sha, per_bucket_sha256=per_sha,
                bucket_stats=bucket_stats, manifest_size=len(idx['manifest'].get('prompt_hashes', {})),
                eval_char64_windows=len(idx['char64']), cal_char64_windows=len(cal_char64),
                version=1)
    C.CAL_SC_MANIFEST.write_text(json.dumps(meta, indent=2, sort_keys=True))
    # compatible .pt container for exp127-style loaders
    pt_obj = dict(tokens=torch.from_numpy(all_windows.reshape(-1).astype(np.int64)),
                  lengths=torch.full((C.WIN_PER_BUCKET * 4,), C.WINDOW_LEN, dtype=torch.int64),
                  windows=[torch.from_numpy(all_windows[b, w].astype(np.int64))
                           for b in range(4) for w in range(C.WIN_PER_BUCKET)],
                  meta=[dict(bucket=b, window=w) for b in range(4) for w in range(C.WIN_PER_BUCKET)],
                  buckets=torch.tensor([b for b in range(4) for _ in range(C.WIN_PER_BUCKET)], dtype=torch.int64),
                  prompt_hashes=prompt_hashes, text_hashes=window_hashes,
                  manifest_sha256=man_sha, tokenizer_sha256=tok_sha,
                  norm_manifest_char64_disjoint=True, normalized_64char_ngram_disjoint=True,
                  manifest_prompt_hash_disjoint=True, manifest_row_hash_disjoint=True,
                  cal_sc=True, onpolicy_windows_per_bucket=C.ONPOL_PER_BUCKET)
    torch.save(pt_obj, str(C.CAL_SC))
    rec = dict(kind='cal_sc149', cal_path=str(C.CAL_SC), manifest_path=str(C.CAL_SC_MANIFEST),
               total_tokens=C.TOTAL_TARGET, bucket_tokens=[C.BUCKET_TARGET] * 4,
               onpolicy_tokens=C.ONPOL_TOKENS, anchor_tokens=C.ANCHOR_TOKENS,
               onpolicy_fraction=round(C.ONPOL_TOKENS / C.TOTAL_TARGET, 4),
               generated_response_tokens=int(total_gen), responses=int(total_responses),
               skipped_leakage=int(skipped_leak), zero_leakage=True,
               leakage_overlap=0, cal_char64_windows=len(cal_char64),
               tokens_sha256=tokens_sha, per_bucket_sha256=per_sha,
               manifest_sha256=man_sha, tokenizer_sha256=tok_sha,
               cal_pt_sha256=C.sha256_file(C.CAL_SC),
               cal_manifest_sha256=C.sha256_file(C.CAL_SC_MANIFEST),
               sampling=sampling, wall_s=round(time.time() - t0, 1))
    C.append(out_jsonl, rec)
    print('CAL_SC149 DONE', json.dumps({k: rec[k] for k in ('total_tokens', 'onpolicy_fraction',
          'generated_response_tokens', 'zero_leakage', 'wall_s')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
