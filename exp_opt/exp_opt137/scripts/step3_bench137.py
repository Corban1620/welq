"""exp137 Step 3: heated 24-prompt Mia-11 + 4 code-edit/diff benchmark (128 tok/prompt).

Compares exp135 Hybrid MTP vs DFlash-2 fixed M=8 vs DFlash-2+DSpark truncation vs DMTP
for T=0.0 greedy and T=0.6 top_p=0.95 on both v127 and v128. Writes per-prompt rows and
summary rows to results/step3_bench137.jsonl.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt137/scripts')]
import torch
from common137 import (RES, V127, V128, MTP, DF_DIR, append, load_24_prompts,
                       CODE_EDIT_PROMPTS)
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_dflash2 import Qwen4DFlash2
from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step3_bench137.jsonl'
CKPTS = {'v127': V127, 'v128': V128}
TEMP = 0.6; TOP_P = 0.95; TOP_K = 0; NTARGET = 128; WARM = 16
DSPARK_THRESH = 0.3
MODES = ('exp135_hybrid_mtp', 'dflash2_fixed_m8', 'dflash2_dspark', 'dmtp_fixed_m8')


@torch.no_grad()
def bench_prompt(sess, prompt, sampled, seed, n=NTARGET, warm=WARM):
    gen = None
    if sampled:
        if getattr(sess, 'sampler', None) is not None:
            sess.sampler._ctr = 0
        gen = torch.Generator(device=sess.eng.device).manual_seed(int(seed))
        sess.prefill_cached(prompt, chunk_size=256, cache=None, sync=True,
                            sample=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                            generator=gen)
    else:
        sess.prefill_cached(prompt, chunk_size=256, cache=None, sync=True, sample=False)
    def one():
        if sampled:
            em, _ = sess.step_sampled(temperature=TEMP, top_p=TOP_P, top_k=TOP_K, generator=gen)
        else:
            em, _ = sess.step()
        return em
    got = 0
    while got < warm:
        got += len(one())
    s0 = len(sess.stats); emitted = 0; out = []
    t0 = time.perf_counter()
    while emitted < n:
        em = one(); out.extend(em); emitted += len(em)
    wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    rounds = len(sts)
    if not sts:
        return None
    def avg(k):
        return sum(float(s.get(k, 0.0)) for s in sts) / rounds
    return dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4), target_tokens=n,
                emitted=emitted, rounds=rounds,
                tau=round(emitted / max(1, rounds), 4),
                mean_k_drafted=round(avg('K_drafted') if 'K_drafted' in sts[0] else
                                     avg('K_drafted'), 3),
                draft_ms=round(avg('draft_ms') if 'draft_ms' in sts[0] else
                               (avg('df_draft_ms') + avg('mtp_draft_ms') + avg('mtp_update_ms')), 4),
                verify_ms=round(avg('verify_ms'), 4),
                context_ms=round(avg('context_ms'), 4),
                step_ms=round(wall / max(1, rounds) * 1000.0, 4),
                accepted_drafts=sum(int(s.get('accepted_drafts', 0)) for s in sts))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--modes', default=','.join(MODES))
    ap.add_argument('--temperatures', default='T0,T0.6')
    ap.add_argument('--n', type=int, default=NTARGET)
    ap.add_argument('--reset', action='store_true')
    args = ap.parse_args()
    if args.reset and OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    p24 = load_24_prompts()
    code_prompts = []
    for name, text in CODE_EDIT_PROMPTS:
        ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
        code_prompts.append(dict(name=name, prompt=ids, prompt_tokens=len(ids)))
    for cname in args.ckpts.split(','):
        eng = Qwen4Engine(str(CKPTS[cname]), max_ctx=8192, kv_dtype='bf16', verbose=False,
                          model_dir=str(md), engram_offload='ram')
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        mtp = None; df = None
        for mode in args.modes.split(','):
            want_mtp = mode in ('exp135_hybrid_mtp', 'dmtp_fixed_m8')
            want_df = mode in ('dflash2_fixed_m8', 'dflash2_dspark', 'dmtp_fixed_m8')
            if not want_mtp and mtp is not None:
                del mtp; mtp = None; gc.collect(); torch.cuda.empty_cache()
            if not want_df and df is not None:
                del df; df = None; gc.collect(); torch.cuda.empty_cache()
            if mode == 'exp135_hybrid_mtp':
                if mtp is None:
                    mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
                sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False, conf_thresh=0.94,
                                        suffix_draft=True, kmax=5)
                sess.eng.capture_h_stack = True
                sess.prewarm()
            else:
                if df is None:
                    df = Qwen4DFlash2(eng, model_dir=DF_DIR, quant='bf16')
                if mode == 'dflash2_fixed_m8':
                    smode = 'dflash2'; thr = None
                elif mode == 'dflash2_dspark':
                    smode = 'dflash2'; thr = DSPARK_THRESH
                else:
                    smode = 'dmtp'; thr = None
                if smode == 'dmtp' and mtp is None:
                    mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
                sess = Qwen4DFlashSession(eng, df, mtp=(mtp if smode == 'dmtp' else None),
                                          spec_mode=smode, dspark_thresh=thr, verbose=False)
                sess.prewarm(all_m=(thr is not None))
            for tag in args.temperatures.split(','):
                sampled = (tag == 'T0.6')
                for pset, plist in (('mia11', p24), ('code_edit', code_prompts)):
                    for pi, p in enumerate(plist):
                        seed = (700000 if pset == 'mia11' else 800000) + pi * 31 + \
                               (100 if sampled else 0) + (0 if pset == 'mia11' else 7)
                        r = bench_prompt(sess, p['prompt'], sampled, seed, n=args.n)
                        if r is None:
                            continue
                        append(OUT, dict(kind='bench137', ckpt=cname, temp=tag, mode=mode,
                                         prompt_set=pset, idx=pi,
                                         domain=(p.get('domain') if pset == 'mia11' else p['name']),
                                         category=(p.get('category') if pset == 'mia11' else 'Code-Edit/Diff'),
                                         prompt_tokens=p['prompt_tokens'],
                                         dspark_thresh=(DSPARK_THRESH if mode == 'dflash2_dspark' else None),
                                         **r))
                print('[bench137]', cname, tag, mode, 'done', flush=True)
            del sess; gc.collect(); torch.cuda.empty_cache()
        del mtp, df, eng; gc.collect(); torch.cuda.empty_cache()
    # summaries from per-prompt rows (idempotent rewrite of summary kinds for this ckpt set)
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    bench = [r for r in rows if r.get('kind') == 'bench137']
    if args.reset:
        rows = [r for r in rows if r.get('kind') != 'summary137']
        with open(OUT, 'w') as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + '\n')
    def mean(rs, k): return sum(float(r[k]) for r in rs) / max(1, len(rs))
    for cname in args.ckpts.split(','):
        for tag in args.temperatures.split(','):
            for mode in args.modes.split(','):
                rs = [r for r in bench if r['ckpt'] == cname and r['temp'] == tag and r['mode'] == mode]
                if not rs:
                    continue
                for pset, cats in (('mia11', ['Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat', 'Overall']),
                                   ('code_edit', ['Code-Edit/Diff'])):
                    sub_all = [r for r in rs if r['prompt_set'] == pset]
                    for cat in cats:
                        q = sub_all if cat in ('Overall', 'Code-Edit/Diff') else [r for r in sub_all if r['category'] == cat]
                        if not q:
                            continue
                        append(OUT, dict(kind='summary137', ckpt=cname, temp=tag, mode=mode,
                                         prompt_set=pset, category=cat, n_prompts=len(q),
                                         tok_s=round(mean(q, 'tok_s'), 3),
                                         tau=round(mean(q, 'tau'), 4),
                                         draft_ms=round(mean(q, 'draft_ms'), 4),
                                         verify_ms=round(mean(q, 'verify_ms'), 4),
                                         context_ms=round(mean(q, 'context_ms'), 4),
                                         mean_k_drafted=round(mean(q, 'mean_k_drafted'), 3)))
    print('STEP3 BENCH137 DONE', flush=True)


if __name__ == '__main__':
    main()
