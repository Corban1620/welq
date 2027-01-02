"""exp167 Part A/B before-vs-after benchmark runner (same rows/settings as Step 0)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import save_file, load_file

OUT_A = ROOT / 'exp_opt/exp_opt167/results/partA_prefill167.jsonl'
OUT_B = ROOT / 'exp_opt/exp_opt167/results/partB_sampled167.jsonl'
WORK = ROOT / 'exp_opt/exp_opt167/work/step0'
WORK.mkdir(parents=True, exist_ok=True)
CKPT = {
    '2.50': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
    '2.80': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
    '3.00': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
}
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'

CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')
PROMPTS = [
    ('Coding', 'Write a concise Python function to merge two sorted lists and include two example calls.'),
    ('Code-Edit', CODE_EDIT_REPEAT),
    ('Tools/JSON', 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.'),
    ('Math', 'Compute 17 * 23 step by step and explain each arithmetic step concisely.'),
    ('Chat/Prose', 'Explain in two short paragraphs why the sky is blue and why sunsets are red.'),
]


def append(path, rec):
    with open(path, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def make_ids(tok, n):
    base = tok('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
               'records every token latency across the long formatted prompt stream. ',
               add_special_tokens=False)['input_ids']
    base = [int(x) for x in base]
    while len(base) < n:
        base = base + base
    return base[:n]


@torch.no_grad()
def run_prefill(tier, ctx, reserve):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    os.environ.pop('WELQ_TIER1_GIB', None)
    os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = str(reserve)
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=16384, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0,
                          prefill_chunk_size=2048)
    ids = make_ids(tok, 16384)[:ctx]
    ok_times = []
    ooms = 0
    logits = None
    for r in range(4):
        eng.reset_state(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        except Exception as e:
            ooms += 1
            print(f'[after prefill {tier} ctx={ctx}] fast OOM r={r}', flush=True)
            eng.reset_state(); gc.collect(); torch.cuda.empty_cache()
            continue
        vr = eng.vram_gib(); st = eng.offload_stats()
        if r >= 1:
            ok_times.append(dt)
            append(OUT_A, dict(kind='partA_prefill167', tier=tier, ctx=ctx, reserve=reserve,
                               run=r - 1, path='fast', prefill_s=round(dt, 4),
                               tok_s=round(ctx / dt, 2), peak_alloc_gib=vr['peak_alloc'],
                               peak_reserved_gib=vr['peak_reserved'],
                               rss_gib=st.get('rss_gib'), h2d_gib=round(eng._pf_stats['h2d_bytes'] / 2**30, 3),
                               t3_zero=not bool(getattr(eng, '_tier_has_t3', False))))
        print(f'[after prefill {tier} ctx={ctx}] r={r} {dt:.4f}s {ctx/dt:.1f} tok/s peakR {vr["peak_reserved"]}', flush=True)
    if ok_times:
        eng.reset_state()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        toks = []
        cur = int(logits.argmax().item())
        for _ in range(16 if ctx + 16 <= eng.max_ctx else 0):
            toks.append(cur)
            eng.step(cur, use_graph=False); cur = eng.get_argmax()
        save_file({'logits': logits.detach().cpu().contiguous(),
                   'greedy': torch.tensor(toks, dtype=torch.int64)},
                  str(WORK / f'after_prefill_nemo_{tier}_{ctx}.safetensors'))
        append(OUT_A, dict(kind='partA_prefill_summary167', tier=tier, ctx=ctx, reserve=reserve,
                           mean_s=round(statistics.mean(ok_times), 4),
                           mean_tok_s=round(ctx / statistics.mean(ok_times), 2),
                           n_ok=len(ok_times), n_oom=ooms,
                           max_peak_reserved_gib=max(0, torch.cuda.max_memory_reserved() / 2**30)))


@torch.no_grad()
def run_sampled(tier):
    os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession, _filtered_probs_row
    from welq.spec.sampling import sample_logits_token
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()

    def k0_run(dom, text, seed):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        eng.reset_state()
        torch.cuda.reset_peak_memory_stats()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        p = _filtered_probs_row(logits.detach(), 1.0, 1.0, 0, 0.005)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
        for _ in range(4):
            eng.step(cur, use_graph=True)
            p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize(); t0 = time.perf_counter()
        tsample = 0.0; tstep = 0.0
        for _ in range(128):
            t_a = time.perf_counter()
            eng.step(cur, use_graph=True)
            tstep += time.perf_counter() - t_a
            t_b = time.perf_counter()
            p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
            tsample += time.perf_counter() - t_b
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        vr = eng.vram_gib()
        rec = dict(kind='partB_sampled167', tier=tier, spec_mode='k0', domain=dom,
                   seed=int(seed), tok_s=round(128.0 / wall, 3), wall_s=round(wall, 4),
                   ms_step_avg=round(tstep / 128 * 1000, 4), ms_sample_avg=round(tsample / 128 * 1000, 4),
                   peak_reserved_gib=vr['peak_reserved'],
                   rss_gib=eng.offload_stats().get('rss_gib'),
                   t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
        append(OUT_B, rec)
        return rec

    for di, (dom, text) in enumerate(PROMPTS):
        for seed in (42, 43):
            r = k0_run(dom, text, seed)
        print(f'[after sampled {tier}] k0 {dom} {r["tok_s"]}', flush=True)

    def spec_run(sess, label, dom, text, seed):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        sess.reset_state()
        torch.cuda.reset_peak_memory_stats()
        sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            min_p=0.005, generator=gen)
        for _ in range(4):
            sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=gen)
        rb_ms = [0.0]; fin_ms = [0.0]; ver_cpu_ms = [0.0]
        orig_rb = eng.rollback_verify
        orig_fin = sess._finish_round
        orig_ver = eng.verify_tokens
        def rb_w(*a, **kw):
            t = time.perf_counter(); r = orig_rb(*a, **kw)
            rb_ms[0] += (time.perf_counter() - t) * 1000.0; return r
        def fin_w(*a, **kw):
            t = time.perf_counter(); r = orig_fin(*a, **kw)
            fin_ms[0] += (time.perf_counter() - t) * 1000.0; return r
        def ver_w(*a, **kw):
            t = time.perf_counter(); r = orig_ver(*a, **kw)
            ver_cpu_ms[0] += (time.perf_counter() - t) * 1000.0; return r
        eng.rollback_verify = rb_w; sess._finish_round = fin_w; eng.verify_tokens = ver_w
        s0 = len(sess.stats); t0 = time.perf_counter()
        emitted = 0
        while emitted < 128:
            em, rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                        min_p=0.005, generator=gen, max_new=128 - emitted)
            emitted += len(em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        eng.rollback_verify = orig_rb; sess._finish_round = orig_fin; eng.verify_tokens = orig_ver
        sts = sess.stats[s0:]
        nr = max(1, len(sts))
        mean = lambda k: round(sum(float(r.get(k, 0.0)) for r in sts) / nr, 4)
        mh = {}
        for r in sts:
            kk = str(r.get('M')); mh[kk] = mh.get(kk, 0) + 1
        vr = eng.vram_gib()
        rec = dict(kind='partB_sampled167', tier=tier, spec_mode=label,
                   resolved_mode=getattr(sess, 'spec_mode', label), domain=dom, seed=int(seed),
                   tok_s=round(128.0 / wall, 3), wall_s=round(wall, 4), rounds=nr,
                   mean_emitted_per_round=round(emitted / nr, 4),
                   draft_ms_avg=mean('draft_ms'), verify_ms_avg=mean('verify_ms'),
                   sample_ms_avg=mean('sample_ms'), step_ms_avg=mean('step_ms'),
                   verify_cpu_submit_ms_avg=round(ver_cpu_ms[0] / nr, 4),
                   rollback_ms_avg=round(rb_ms[0] / nr, 4), finish_ms_avg=round(fin_ms[0] / nr, 4),
                   M_hist=mh, peak_reserved_gib=vr['peak_reserved'],
                   rss_gib=eng.offload_stats().get('rss_gib'),
                   t3_zero=not bool(getattr(eng, '_tier_has_t3', False)),
                   dflash_loaded=bool(getattr(sess, 'dflash', None) is not None))
        append(OUT_B, rec)
        return rec

    auto_sess = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False),
        spec_mode='auto')
    for di, (dom, text) in enumerate(PROMPTS):
        for seed in (42, 43):
            r = spec_run(auto_sess, 'auto', dom, text, seed)
        print(f'[after sampled {tier}] auto {dom} {r["tok_s"]}', flush=True)
    lk_sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False, spec_mode='lookup')
    for di, (dom, text) in enumerate(PROMPTS[:3]):
        r = spec_run(lk_sess, 'lookup', dom, text, 42)
    del lk_sess
    df_sess = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False),
        spec_mode='dflash')
    for di, (dom, text) in enumerate(PROMPTS):
        for seed in (42, 43):
            r = spec_run(df_sess, 'dflash', dom, text, seed)
        print(f'[after sampled {tier}] dflash {dom} {r["tok_s"]}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['prefill', 'sampled'], required=True)
    ap.add_argument('--tier', required=True)
    ap.add_argument('--ctx', type=int, default=16384)
    ap.add_argument('--reserve', default='7.70')
    a = ap.parse_args()
    if a.mode == 'prefill':
        run_prefill(a.tier, a.ctx, a.reserve)
    else:
        run_sampled(a.tier)


if __name__ == '__main__':
    main()
