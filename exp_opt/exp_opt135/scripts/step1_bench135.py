"""exp135 Step 1: 24-prompt Mia-11 + 4 code-edit/diff benchmark comparing fixed K=2,
confidence-gated K=1..5, and hybrid suffix+confidence-gated K=1..5 for T=0 and T=0.6."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt135/scripts')]
import torch
from common135 import (RES, V127, V128, MTP, SMOKE, append, load_24_prompts, CODE_EDIT_PROMPTS)
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_bench135.jsonl'
TEMP = 0.6; TOP_P = 0.95; TOP_K = 0; NTARGET = 64; WARM = 16
CKPTS = {'v127': V127, 'v128': V128}


@torch.no_grad()
def bench_prompt(sess, prompt, sampled, seed, n=NTARGET, warm=WARM):
    gen = None
    if sampled:
        # Paired reproducible RNG stream per prompt/mode: the native sampler derives
        # per-call seeds from (generator.initial_seed(), ctr), so reset ctr at prompt start.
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
    s0 = len(sess.stats)
    emitted = 0; out = []
    t0 = time.perf_counter()
    while emitted < n:
        em = one(); out.extend(em); emitted += len(em)
    wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    rounds = len(sts)
    acc = sum(int(s['accepted_drafts']) for s in sts)
    kd = sum(int(s.get('K_drafted', sess.K)) for s in sts)
    suf = sum(1 for s in sts if s.get('suffix_used', False))
    return dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4),
                target_tokens=n, emitted=emitted, rounds=rounds,
                accepted_drafts=acc, drafted_total=kd,
                acceptance_pct=round(100.0 * acc / max(1, kd), 2),
                tau=round(emitted / max(1, rounds), 4),
                mean_k_drafted=round(kd / max(1, rounds), 3),
                suffix_hits=suf, suffix_hit_pct=round(100.0 * suf / max(1, rounds), 2),
                mean_suffix_tokens=round(kd / max(1, rounds), 3) if suf else 0.0,
                step_ms=round(wall / max(1, rounds) * 1000.0, 4))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--conf-thresh', type=float, default=0.94)
    ap.add_argument('--n', type=int, default=NTARGET)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    p24 = load_24_prompts()
    code_prompts = []
    for name, text in CODE_EDIT_PROMPTS:
        ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
        code_prompts.append(dict(name=name, prompt=ids, prompt_tokens=len(ids)))
    modes = [('fixed_k2', None, False), ('conf_k1_5', args.conf_thresh, False),
             ('hybrid_suffix_conf', args.conf_thresh, True)]
    for cname in args.ckpts.split(','):
        eng = Qwen4Engine(str(CKPTS[cname]), max_ctx=8192, kv_dtype='bf16', verbose=False,
                          model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print('[bench135] loaded', cname, flush=True)
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        sess.prewarm()
        from welq.engine.suffix_draft import SuffixDrafter
        for sampled in (False, True):
            tag = 'T0.6' if sampled else 'T0'
            for mode, cth, suf in modes:
                sess.conf_thresh = cth; sess.suffix_draft = bool(suf); sess.kmax = 5
                sess._fixed = (cth is None and not suf)
                if sess._fixed:
                    sess.K = 2; sess.M = 3; sess.ver = sess._get_ver(3)
                else:
                    sess.K = 2; sess.M = 3; sess.ver = sess._get_ver(3)
                sess.suffix = SuffixDrafter(max_k=5) if suf else None
                sess.stats = []
                for pi, p in enumerate(p24):
                    seed = 700000 + pi * 31 + (100 if sampled else 0)
                    r = bench_prompt(sess, p['prompt'], sampled, seed, n=args.n)
                    append(OUT, dict(kind='bench135', ckpt=cname, temp=tag, mode=mode,
                                     prompt_set='mia11', idx=pi, domain=p['domain'],
                                     category=p['category'], prompt_tokens=p['prompt_tokens'],
                                     conf_thresh=(cth if cth is not None else None), **r))
                for ci, cp in enumerate(code_prompts):
                    seed = 800000 + ci * 41 + (100 if sampled else 0)
                    r = bench_prompt(sess, cp['prompt'], sampled, seed, n=args.n)
                    append(OUT, dict(kind='bench135', ckpt=cname, temp=tag, mode=mode,
                                     prompt_set='code_edit', idx=ci, domain=cp['name'],
                                     category='Code-Edit/Diff', prompt_tokens=cp['prompt_tokens'],
                                     conf_thresh=(cth if cth is not None else None), **r))
                print('[bench135]', cname, tag, mode, 'done', flush=True)
        del sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()

    # summaries + gates
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    rows = [r for r in rows if r.get('kind') == 'bench135']
    def mean(rs, k):
        return sum(float(r[k]) for r in rs) / max(1, len(rs))
    gates = []
    for cname in args.ckpts.split(','):
        for temp in ('T0', 'T0.6'):
            fixed = [r for r in rows if r['ckpt'] == cname and r['temp'] == temp and r['mode'] == 'fixed_k2' and r['prompt_set'] == 'mia11']
            conf = [r for r in rows if r['ckpt'] == cname and r['temp'] == temp and r['mode'] == 'conf_k1_5' and r['prompt_set'] == 'mia11']
            hyb = [r for r in rows if r['ckpt'] == cname and r['temp'] == temp and r['mode'] == 'hybrid_suffix_conf' and r['prompt_set'] == 'mia11']
            for cat in ('Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat', 'Overall'):
                def pick(rs):
                    return rs if cat == 'Overall' else [r for r in rs if r['category'] == cat]
                for mode, rs in (('fixed_k2', fixed), ('conf_k1_5', conf), ('hybrid_suffix_conf', hyb)):
                    q = pick(rs)
                    append(OUT, dict(kind='summary135', ckpt=cname, temp=temp, mode=mode,
                                     category=cat, n_prompts=len(q),
                                     tok_s=round(mean(q, 'tok_s'), 3),
                                     tau=round(mean(q, 'tau'), 4),
                                     acceptance_pct=round(mean(q, 'acceptance_pct'), 2),
                                     mean_k_drafted=round(mean(q, 'mean_k_drafted'), 3),
                                     suffix_hit_pct=round(mean(q, 'suffix_hit_pct'), 2)))
            hyb_c = [r for r in rows if r['ckpt'] == cname and r['temp'] == temp and r['mode'] == 'hybrid_suffix_conf' and r['prompt_set'] == 'code_edit']
            fixed_v = mean(fixed, 'tok_s'); hyb_v = mean(hyb, 'tok_s'); code_v = mean(hyb_c, 'tok_s')
            target = {('v127', 'T0'): 168.0, ('v127', 'T0.6'): 164.0,
                      ('v128', 'T0'): 176.0, ('v128', 'T0.6'): 172.0}[(cname, temp)]
            ok = bool(hyb_v > fixed_v and hyb_v >= target and code_v >= 210.0)
            gates.append(dict(kind='gate135_decode', ckpt=cname, temp=temp,
                              fixed_tok_s=round(fixed_v, 3), hybrid_tok_s=round(hyb_v, 3),
                              target_tok_s=target, code_edit_tok_s=round(code_v, 3),
                              beats_fixed=bool(hyb_v > fixed_v),
                              pass_all=ok))
    for g in gates:
        append(OUT, g)
    print('STEP1 BENCH DONE', gates, flush=True)


if __name__ == '__main__':
    main()
