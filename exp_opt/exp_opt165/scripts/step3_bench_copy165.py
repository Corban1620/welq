"""exp165: supported copy-workload throughput (Lookup exact-anchor ladder) T=0/T=1."""
from __future__ import annotations
import os, sys, json, time, argparse, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import torch
import common165 as C

CODE = ("def merge_sorted(a, b):\n"
        "    out = []\n"
        "    i = j = 0\n"
        "    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n"
        "            out.append(a[i]); i += 1\n"
        "        else:\n"
        "            out.append(b[j]); j += 1\n"
        "    return out + a[i:] + b[j:]\n\n")


@torch.no_grad()
def run(eng, sess, ids, sampled, temp, n, gen):
    t0 = time.perf_counter()
    sess.prefill_cached(ids, sample=sampled, temperature=temp if sampled else 0.0,
                        top_p=0.95, top_k=64 if sampled else 0, generator=gen)
    s0 = len(sess.stats); t1 = time.perf_counter(); emitted = 0
    while emitted < n:
        em, rec = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                            top_k=64 if sampled else 0, generator=gen)
        emitted += len(em)
    torch.cuda.synchronize(); wall = time.perf_counter() - t1
    sts = sess.stats[s0:]; rounds = max(1, len(sts))
    return dict(emitted=int(emitted), rounds=rounds, tau=round(emitted / rounds, 3),
                tok_s_req=round(n / wall, 2), tok_s=round(emitted / wall, 2),
                draft_ms=round(statistics.mean(x['draft_ms'] for x in sts), 3),
                verify_ms=round(statistics.mean(x['verify_ms'] for x in sts), 3),
                lookup_rounds=sum(1 for x in sts if x['suffix_source'] in ('lookup', 'agree')),
                fallback_rounds=sum(1 for x in sts if x['suffix_source'] == 'target_m1'),
                wall_s=round(wall, 3))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=64)
    args = ap.parse_args()
    out = C.RES / 'step3_bench_copy165.jsonl'
    if out.exists(): out.unlink()
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    tok = C.load_tok()
    text = ("Copy the following Python code exactly, repeated twice, with no commentary:\n\n"
            "```python\n" + CODE + "```\n\n" + "```python\n" + CODE + "```\n")
    txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
    ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    specs = [
        ('k0', MuseDFlashSession(eng, None, spec_mode='off', max_draft=1, lookup=False)),
        ('lookup', MuseDFlashSession(eng, None, spec_mode='lookup', max_draft=7, lookup=True)),
        ('auto', MuseDFlashSession(eng, df, spec_mode='auto', max_draft=15, dspark_thresh=None, lookup=True)),
    ]
    rows = []
    for label, sess in specs:
        for sampled, temp in ((False, 0.0), (True, 1.0)):
            gen = torch.Generator(device=eng.dev).manual_seed(910123) if sampled else None
            r = run(eng, sess, ids, sampled, temp, args.n, gen)
            r.update(kind='bench_copy165', mode=label, temp=('T0' if not sampled else 'T1.0'),
                     prompt_tokens=len(ids))
            rows.append(r); C.append(out, r)
            print('[bench_copy165]', label, r['temp'], r['tok_s_req'], r['tok_s'], 'tau', r['tau'],
                  'lookup', r['lookup_rounds'], 'fallback', r['fallback_rounds'], flush=True)
    # gate summary: best non-K0 >=115 tok/s on supported copy workload (T0 or T1) and beats K0
    k0 = {r['temp']: r for r in rows if r['mode'] == 'k0'}
    best = {}
    for r in rows:
        if r['mode'] == 'k0': continue
        if r['temp'] not in best or r['tok_s_req'] > best[r['temp']]['tok_s_req']:
            best[r['temp']] = r
    ok = all(best[t]['tok_s_req'] >= 115.0 and best[t]['tok_s_req'] > k0[t]['tok_s_req'] * 2.0
             for t in ('T0', 'T1.0'))
    C.append(out, dict(kind='bench_copy_summary165', pass_all=bool(ok),
                       T0_req=best['T0']['tok_s_req'], T1_req=best['T1.0']['tok_s_req'],
                       k0_T0=k0['T0']['tok_s_req'], k0_T1=k0['T1.0']['tok_s_req']))
    print('BENCH_COPY165', 'PASS' if ok else 'FAIL', flush=True)


if __name__ == '__main__':
    main()
