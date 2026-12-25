"""exp150 Step 1: zero-leakage on-policy cal_sc_muse (4x48x2048 = 393,216 tokens).

  * 42 on-policy windows/bucket (344,064 tokens, 87.5%) self-sampled from frozen
    exp_opt138 WELQ Muse-Glimmer 1.5-30B 2.5bpw engine (T=0.8, top_p=0.95, top_k=50,
    EOS suppressed as exp149) conditioned on public cal_bal_muse prompt prefixes.
  * 6 diversity anchor windows/bucket (49,152 tokens, 12.5%) drawn from disjoint
    tail windows of the same source banks.
Strict zero leakage vs frozen eval suite and WikiText-2 32x2048 slice via normalized
64-char substring sets and SHA256 prompt/text hashes.
"""
from __future__ import annotations
import os, sys, json, time, math, hashlib, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts'),
                str(ROOT / 'exp_opt/exp_opt138/work/pydeps')]
import numpy as np
import torch
import common150 as C
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession

EOS = (200001, 200008)
GEN_DIR = C.WORK / 'cal' / 'gen'


def extract_prompt(tok, ids):
    a = [int(x) for x in ids]
    # first assistant message content start (<|start|> assistant ... <|message|>)
    try:
        ia = a.index(140680)
        if ia > 0 and a[ia - 1] == 200022:
            j = a.index(200023, ia) + 1
            if 32 <= j <= 512:
                return a[:j]
    except ValueError:
        pass
    return None


def sample_gpu(logits, gen, temperature=0.8, top_p=0.95, top_k=50):
    x = logits.detach().float() / float(temperature)
    for e in EOS:
        if e < x.numel():
            x[e] = float('-inf')
    k = int(min(top_k, x.numel()))
    vv, ii = torch.topk(x, k)
    p = torch.softmax(vv, -1)
    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(p, descending=True)
        cum = torch.cumsum(sp, -1)
        keep = torch.ones_like(cum, dtype=torch.bool)
        keep[1:] = cum[:-1] < float(top_p)
        sp = sp[keep]; sp = sp / sp.sum()
        si = si[keep]
        choice = torch.multinomial(sp, 1, generator=gen)
        pos = int(si[choice].item())
        return int(ii[pos].item())
    choice = torch.multinomial(p, 1, generator=gen)
    return int(ii[choice].item())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-new', type=int, default=C.WINDOW_LEN)
    ap.add_argument('--seed', type=int, default=150)
    args = ap.parse_args()
    t0 = time.time()
    out_jsonl = C.RES / 'step0_cal_sc150.jsonl'
    if out_jsonl.exists():
        out_jsonl.unlink()
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    leak = json.load(open(C.EVAL / 'leak_index150.json'))
    forbid64 = set(leak['eval_char64']) | set(leak['wt2_char64'])
    forbid_hashes = set(leak['eval_prompt_hashes']) | set(leak['eval_text_hashes']) | set(leak['wt2_window_hashes'])
    ev_man = json.load(open(C.EVAL / 'manifest150.json'))
    tok = C.load_tok()
    tok_sha = C.sha256_file(C.TOKDIR / 'tokenizer.json')
    cal_src = np.load(C.CAL138)['tokens']  # [4,32,2048] public zero-leak bank
    # prompt bank: eligible non-leaking prompt prefixes <=512 tokens
    prompt_bank = {b: [] for b in range(4)}
    for b in range(4):
        for w in range(32):
            txt = tok.decode(cal_src[b, w].tolist(), skip_special_tokens=False)
            c64 = C.char64_set(txt)
            if c64 & forbid64:
                continue
            p = extract_prompt(tok, cal_src[b, w])
            if p is not None:
                prompt_bank[b].append(dict(src_w=w, ids=p, sha256=C.sha(txt)))
        assert len(prompt_bank[b]) >= 6, (b, len(prompt_bank[b]))
    # diversity anchors from last 6 non-leaking source windows per bucket
    anchors = np.zeros((4, C.ANCHOR_PER_BUCKET, C.WINDOW_LEN), dtype=np.int32)
    anchor_meta = {}
    for b in range(4):
        got = []
        for w in range(31, -1, -1):
            txt = tok.decode(cal_src[b, w].tolist(), skip_special_tokens=False)
            c64 = C.char64_set(txt)
            h = C.sha(txt)
            if (c64 & forbid64) or (h in forbid_hashes):
                continue
            got.append((w, cal_src[b, w].astype(np.int32)))
            if len(got) >= C.ANCHOR_PER_BUCKET:
                break
        assert len(got) == C.ANCHOR_PER_BUCKET, (b, len(got))
        for i, (w, arr) in enumerate(got):
            anchors[b, i] = arr
        anchor_meta[b] = [int(x[0]) for x in got]
        print(f'[cal150] bucket {b} prompt_bank {len(prompt_bank[b])} prompts '
              f'{sorted(set(len(x["ids"]) for x in prompt_bank[b]))[:8]} anchors {anchor_meta[b]}', flush=True)
    # load frozen 2.5 engine once
    eng = MuseEngine(str(C.FROZEN138), max_ctx=2560, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD), wmma_build_dir=str(C.WH))
    eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=7)
    _orig_sample_rows = sess._sample_rows
    def _sample_no_eos(logits_rows, temperature, top_p, top_k, generator):
        lr = logits_rows.clone()
        lr[:, 200001] = float('-inf')
        lr[:, 200008] = float('-inf')
        return _orig_sample_rows(lr, temperature, top_p, top_k, generator)
    sess._sample_rows = _sample_no_eos
    all_windows = np.zeros((4, C.WIN_PER_BUCKET, C.WINDOW_LEN), dtype=np.int32)
    total_gen = 0; total_resp = 0; skipped_leak = 0; bucket_stats = []
    for b in range(4):
        tb = time.time()
        bank = prompt_bank[b]
        for w in range(C.ONPOL_PER_BUCKET):
            cache_f = GEN_DIR / f'b{b}_w{w:02d}.npy'
            if cache_f.exists():
                arr = np.load(str(cache_f))
                if arr.shape != (C.WINDOW_LEN,):
                    raise RuntimeError(f'bad cache shape {cache_f} {arr.shape}')
                all_windows[b, w] = arr
                total_gen += C.WINDOW_LEN; total_resp += 1
                continue
            attempts = 0
            while True:
                p = bank[(w + attempts * 7) % len(bank)]
                seed = int(args.seed + b * 100000 + w * 7919 + attempts * 104729)
                toks = []
                sub_attempt = 0
                while len(toks) < C.WINDOW_LEN:
                    pp = bank[(w + sub_attempt * 7) % len(bank)]
                    gen = torch.Generator(device=eng.dev).manual_seed(int(seed + sub_attempt * 104729))
                    sess.prefill_cached(pp['ids'], sync=True, sample=True, temperature=0.8,
                                        top_p=0.95, top_k=50, generator=gen)
                    hit_eos = False; steps = 0
                    while len(toks) < C.WINDOW_LEN and not hit_eos:
                        em, _rec = sess.step(temperature=0.8, top_p=0.95, top_k=50, generator=gen)
                        for tv in em:
                            tv = int(tv)
                            toks.append(tv)
                            if len(toks) >= C.WINDOW_LEN:
                                break
                            if tv in EOS:
                                hit_eos = True
                                break
                        steps += 1
                        if steps > 8192:
                            raise RuntimeError(f'b{b} w{w} exceeded step guard')
                    sub_attempt += 1
                    if sub_attempt > 64:
                        raise RuntimeError(f'b{b} w{w} too many EOS restarts')
                toks = toks[:C.WINDOW_LEN]
                torch.cuda.synchronize()
                arr = np.asarray(toks, dtype=np.int32)
                txt = tok.decode(arr.tolist(), skip_special_tokens=False)
                c64 = C.char64_set(txt)
                h = C.sha(txt)
                if (c64 & forbid64) or (h in forbid_hashes):
                    skipped_leak += 1; attempts += 1
                    print(f'[cal150] b{b} w{w} leak attempt {attempts} -> resample', flush=True)
                    if attempts > 12:
                        raise RuntimeError(f'b{b} w{w} repeated leakage')
                    continue
                np.save(str(cache_f), arr)
                meta_f = cache_f.with_suffix('.json')
                meta_f.write_text(json.dumps(dict(bucket=b, window=w, prompt_src=p['src_w'],
                    prompt_len=len(p['ids']), seed=seed, attempts=attempts, text_sha256=h,
                    arr_sha256=hashlib.sha256(arr.tobytes()).hexdigest()), sort_keys=True))
                all_windows[b, w] = arr
                total_gen += C.WINDOW_LEN; total_resp += 1
                break
            if w % 4 == 3 or w == C.ONPOL_PER_BUCKET - 1:
                print(f'[cal150] b{b} onpolicy {w+1}/{C.ONPOL_PER_BUCKET} wall {time.time()-tb:.1f}s '
                      f'total_gen {total_gen}', flush=True)
        all_windows[b, C.ONPOL_PER_BUCKET:] = anchors[b]
        st = dict(bucket=b, name=C.BUCKETS[b], responses=C.ONPOL_PER_BUCKET,
                  generated_tokens=C.ONPOL_TOKENS // 4, anchor_windows=anchor_meta[b],
                  skipped_leakage=skipped_leak, wall_s=round(time.time() - tb, 1),
                  prompt_bank=len(bank))
        bucket_stats.append(st)
        print('[cal150] BUCKET DONE', json.dumps(st, sort_keys=True), flush=True)
        np.save(str(C.CAL / f'bucket_{b}.npy'), all_windows[b])
        torch.cuda.empty_cache()
    # strict full zero-leakage audit of every saved window + anchors
    cal_char64 = set(); win_hashes = []; prompt_hashes = []
    for b in range(4):
        for w in range(C.WIN_PER_BUCKET):
            ids = all_windows[b, w].tolist()
            txt = tok.decode(ids, skip_special_tokens=False)
            c64 = C.char64_set(txt)
            assert not (c64 & forbid64), (b, w, 'forbidden 64char overlap')
            h = C.sha(txt)
            assert h not in forbid_hashes, (b, w, 'forbidden hash overlap')
            assert hashlib.sha256(all_windows[b, w].tobytes()).hexdigest() not in set(leak['wt2_window_hashes'])
            win_hashes.append(h); prompt_hashes.append(C.sha(C.norm_text(txt)))
            cal_char64 |= c64
    assert len(set(win_hashes)) == C.WIN_PER_BUCKET * 4, 'duplicate cal windows'
    assert len(set(prompt_hashes)) == C.WIN_PER_BUCKET * 4
    np.savez_compressed(C.CAL_NPZ, tokens=all_windows)
    per_sha = [hashlib.sha256(all_windows[b].tobytes()).hexdigest() for b in range(4)]
    tokens_sha = hashlib.sha256(all_windows.tobytes()).hexdigest()
    meta = dict(kind='cal_sc_muse150', name='cal_sc_muse', model='frozen exp_opt138 WELQ Muse-Glimmer 1.5-30B 2.5bpw',
                engine='MuseEngine K=0 bf16 KV heated graph; T=0.8 top_p=0.95 top_k=50; EOS suppressed',
                buckets=C.BUCKETS, n_buckets=4, windows_per_bucket=C.WIN_PER_BUCKET,
                window_len=C.WINDOW_LEN, total_tokens=int(all_windows.size),
                bucket_tokens=[C.BUCKET_TARGET] * 4,
                onpolicy_windows_per_bucket=C.ONPOL_PER_BUCKET,
                anchor_windows_per_bucket=C.ANCHOR_PER_BUCKET,
                onpolicy_tokens=C.ONPOL_TOKENS, anchor_tokens=C.ANCHOR_TOKENS,
                onpolicy_fraction=round(C.ONPOL_TOKENS / C.TOTAL_TARGET, 4),
                generated_response_tokens=int(total_gen), responses=int(total_resp),
                skipped_leakage=int(skipped_leak), zero_leakage=True,
                leakage_method='0 overlap of normalized 64-char substring sets and SHA256 prompt/decoded-text hashes '
                               'vs eval_muse_11domain messages and WikiText-2 32x2048 slice windows',
                eval_suite_sha256=ev_man['eval_sha256'], wt2_sha256=ev_man['wt2_sha256'],
                tokenizer_sha256=tok_sha, tokens_sha256=tokens_sha,
                per_bucket_sha256=per_sha, bucket_stats=bucket_stats,
                anchor_source_windows={str(k): v for k, v in anchor_meta.items()},
                prompt_source='cal_bal_muse public windows rendered with official Muse tokenizer (zero-leak filtered)',
                eval_char64_windows=len(set(leak['eval_char64'])),
                wt2_char64_windows=len(set(leak['wt2_char64'])),
                cal_char64_windows=len(cal_char64), version=1)
    C.CAL_MANIFEST.write_text(json.dumps(meta, indent=2, sort_keys=True))
    rec = dict(kind='cal_sc150', cal_path=str(C.CAL_NPZ), manifest_path=str(C.CAL_MANIFEST),
               total_tokens=C.TOTAL_TARGET, onpolicy_tokens=C.ONPOL_TOKENS,
               anchor_tokens=C.ANCHOR_TOKENS,
               onpolicy_fraction=round(C.ONPOL_TOKENS / C.TOTAL_TARGET, 4),
               generated_response_tokens=int(total_gen), responses=int(total_resp),
               skipped_leakage=int(skipped_leak), zero_leakage=True, overlap=0,
               cal_char64_windows=len(cal_char64), tokens_sha256=tokens_sha,
               per_bucket_sha256=per_sha, cal_npz_sha256=C.sha256_file(C.CAL_NPZ),
               cal_manifest_sha256=C.sha256_file(C.CAL_MANIFEST),
               eval_suite_sha256=ev_man['eval_sha256'], wt2_sha256=ev_man['wt2_sha256'],
               tokenizer_sha256=tok_sha, wall_s=round(time.time() - t0, 1))
    C.append(out_jsonl, rec)
    print('CAL_SC150 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
