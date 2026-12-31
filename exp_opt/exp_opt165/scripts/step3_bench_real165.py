"""exp165 Step 3: real-prompt (prefill KV + 5-domain) T=0/T=1 benchmark per spec mode."""
from __future__ import annotations
import os, sys, json, time, argparse, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import torch
import common165 as C

PROMPTS = {
 'Coding': "Write a concise Python function to merge two sorted lists and include two example calls.",
 'Code-Edit': "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]",
 'Tools/JSON': "Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.",
 'Math': "Compute 17 * 23 step by step and explain each arithmetic step concisely.",
 'Chat/Prose': "Explain in two short paragraphs why the sky is blue and why sunsets are red.",
}


@torch.no_grad()
def run_one(eng, sess, ids, sampled, temp, n, gen, mode):
    t0 = time.perf_counter()
    sess.prefill_cached(ids, sample=bool(sampled), temperature=temp if sampled else 0.0,
                        top_p=0.95, top_k=64 if sampled else 0, generator=gen)
    prefill_s = time.perf_counter() - t0
    s0 = len(sess.stats); t1 = time.perf_counter(); emitted = 0
    while emitted < n:
        em, rec = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                            top_k=64 if sampled else 0, generator=gen)
        emitted += len(em)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t1
    sts = sess.stats[s0:]; rounds = max(1, len(sts))
    return dict(kind='bench_real165', mode=mode, temp=('T0' if not sampled else 'T1.0'),
                domain='', prompt_tokens=len(ids), prefill_ms=round(prefill_s * 1000.0, 2),
                requested=int(n), emitted=int(emitted), rounds=rounds,
                tau=round(emitted / rounds, 3),
                tok_s_req=round(n / wall, 2), tok_s=round(emitted / wall, 2),
                draft_ms=round(statistics.mean(x['draft_ms'] for x in sts), 3),
                verify_ms=round(statistics.mean(x['verify_ms'] for x in sts), 3),
                step_ms=round(statistics.mean(x['step_ms'] for x in sts), 3),
                fallback_rounds=sum(1 for x in sts if x['suffix_source'] == 'target_m1'),
                lookup_rounds=sum(1 for x in sts if x['suffix_source'] in ('lookup', 'agree')),
                staged_rounds=sum(1 for x in sts if x.get('staged_m16')),
                peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--temps', default='1.0,0.0')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--modes', default='k0,lookup,m8,m16,dspark,auto')
    ap.add_argument('--out', default=str(C.RES / 'step3_bench_real165.jsonl'))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists(): out.unlink()
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    tok = C.load_tok()
    prompts = {}
    for name, text in PROMPTS.items():
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        prompts[name] = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
    eng = MuseEngine(str(C.CKPT), max_ctx=2048, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    modes = args.modes.split(',')
    sessions = {}
    for mode in modes:
        if mode == 'k0':
            sessions[mode] = MuseDFlashSession(eng, None, spec_mode='off', max_draft=1, lookup=False)
        elif mode == 'lookup':
            sessions[mode] = MuseDFlashSession(eng, None, spec_mode='lookup', max_draft=7, lookup=True)
        elif mode == 'm8':
            sessions[mode] = MuseDFlashSession(eng, df, spec_mode='dflash', max_draft=7, lookup=True)
        elif mode == 'm16':
            sessions[mode] = MuseDFlashSession(eng, df, spec_mode='dflash', max_draft=15, lookup=True)
        elif mode == 'dspark':
            sessions[mode] = MuseDFlashSession(eng, df, spec_mode='dflash', dspark_thresh=0.3,
                                               max_draft=15, lookup=True)
        elif mode == 'auto':
            auto_thr = os.environ.get('WELQ_MUSE_AUTO_DSPARK', '')
            auto_thr = float(auto_thr) if auto_thr not in ('', 'none', 'None') else None
            sessions[mode] = MuseDFlashSession(eng, df, spec_mode='auto', dspark_thresh=auto_thr,
                                               max_draft=15, lookup=True)
        else:
            raise ValueError(mode)
    rows = []
    # warmup one small prompt per mode to capture draft/graphs before timing
    for mode in modes:
        gen = torch.Generator(device=eng.dev).manual_seed(1)
        run_one(eng, sessions[mode], prompts['Chat/Prose'], False, 0.0, 4, gen, mode)
    # warmup T1 generator path too
    for mode in modes:
        gen = torch.Generator(device=eng.dev).manual_seed(2)
        run_one(eng, sessions[mode], prompts['Chat/Prose'], True, 1.0, 4, gen, mode)
    for mode in modes:
        sess = sessions[mode]
        for tstr in args.temps.split(','):
            temp = float(tstr); sampled = temp > 0
            for di, dom in enumerate(PROMPTS):
                gen = torch.Generator(device=eng.dev).manual_seed(910000 + di * 37) if sampled else None
                r = run_one(eng, sess, prompts[dom], sampled, temp, args.n, gen, mode)
                r['domain'] = dom; rows.append(r); C.append(out, r)
                print('[bench_real165]', mode, r['temp'], dom, r['tok_s_req'], 'tau', r['tau'],
                      'fallback', r['fallback_rounds'], flush=True)
    for mode in modes:
        for temp in ('T0', 'T1.0'):
            sub = [r for r in rows if r['mode'] == mode and r['temp'] == temp]
            if not sub: continue
            for dom in list(PROMPTS) + ['Overall']:
                ss = sub if dom == 'Overall' else [r for r in sub if r['domain'] == dom]
                if not ss: continue
                C.append(out, dict(kind='bench_real_agg165', mode=mode, temp=temp, domain=dom,
                                   n=len(ss), tok_s_req=round(statistics.mean(r['tok_s_req'] for r in ss), 2),
                                   tok_s=round(statistics.mean(r['tok_s'] for r in ss), 2),
                                   tau=round(statistics.mean(r['tau'] for r in ss), 3),
                                   draft_ms=round(statistics.mean(r['draft_ms'] for r in ss), 3),
                                   verify_ms=round(statistics.mean(r['verify_ms'] for r in ss), 3),
                                   step_ms=round(statistics.mean(r['step_ms'] for r in ss), 3),
                                   fallback_rounds=int(sum(r['fallback_rounds'] for r in ss)),
                                   lookup_rounds=int(sum(r['lookup_rounds'] for r in ss)),
                                   peak_vram_gib=round(max(r['peak_vram_gib'] for r in ss), 3)))
    print('BENCH_REAL165 DONE', flush=True)


if __name__ == '__main__':
    main()
