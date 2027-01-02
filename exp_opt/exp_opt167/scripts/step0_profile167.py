"""exp167 Step 0 clean v1.0.0 baseline profiler (run BEFORE production edits)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ.setdefault('WELQ_DFLASH_RESERVE', '0')
os.environ.setdefault('WELQ_PF_RECENCY_MAX', '0')
os.environ.setdefault('WELQ_DYN_T1_BUDGET_GIB', '14.80')
if os.environ.get('STEP0_MODE') == 'prefill':
    os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '8.30')
os.environ.setdefault('WELQ_VERIFY_MS', '2,4,8')
os.environ.setdefault('WELQ_DFLASH_BASE_DRAFT', '1')
os.environ.setdefault('WELQ_DFLASH_NSTRONG_MIN', '3')
os.environ.setdefault('WELQ_DFLASH_ADAPT', '0')
os.environ.setdefault('WELQ_DFLASH_LAZY', '1')
os.environ.setdefault('WELQ_DFLASH_PROBATION', '4')
os.environ.setdefault('WELQ_DFLASH_LAZY_SHORT', '64')
os.environ.setdefault('WELQ_DFLASH_FUZZY', '1')

import sys, json, time, argparse, statistics, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import save_file

OUT = ROOT / 'exp_opt/exp_opt167/results/step0_profile167.jsonl'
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


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def make_ids(tok, n):
    base = tok('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
               'records every token latency across the long formatted prompt stream. ',
               add_special_tokens=False)['input_ids']
    base = [int(x) for x in base]
    while len(base) < n:
        base = base + base
    return base[:n]


class StageEvents:
    def __init__(self):
        self.pairs = {}
        self.totals_bytes = 0

    def wrap(self, obj, name, key, stream=None, flag=None, flag_state=None):
        orig = getattr(obj, name)
        pairs = self.pairs.setdefault(key, [])
        holder = self

        def wrapped(*a, **kw):
            if flag is not None and flag_state is not None:
                flag_state[flag] = flag_state.get(flag, 0) + 1
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            st = stream() if callable(stream) else stream
            s.record(st)
            try:
                return orig(*a, **kw)
            finally:
                e.record(st)
                pairs.append((s, e))
        setattr(obj, name, wrapped)
        return orig

    def sum_ms(self, key):
        out = 0.0
        for s, e in self.pairs.get(key, []):
            out += s.elapsed_time(e)
        return out


@torch.no_grad()
def run_prefill(tier):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    os.environ['WELQ_TIER1_GIB'] = '7.15'
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=16384, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    base_ids = make_ids(tok, 16384)
    t1g = round(float(eng._tier_placement['bytes_t1']) / 2**30, 4)
    print(f'[step0 prefill {tier}] T1={t1g} loaded vram={eng.vram_gib()}', flush=True)
    ok_times_by_ctx = {}
    for ctx in (2048, 16384):
        ids = base_ids[:ctx]
        ok_times = []; oom_n = 0; last_logits = None
        for r in range(3):
            eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            try:
                lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                last_logits = lg
            except Exception as e:
                oom_n += 1; last_logits = None
                append(dict(kind='step0_prefill_error167', model='nemochonk', tier=tier, ctx=ctx, run=r,
                            error=type(e).__name__, msg=str(e)[:180]))
                eng.reset_state(); gc.collect(); torch.cuda.empty_cache()
                print(f'[step0 fast {tier} ctx={ctx}] r={r} OOM', flush=True)
                continue
            vr = eng.vram_gib()
            print(f'[step0 fast {tier} ctx={ctx}] r={r} {dt:.4f}s {ctx/dt:.1f} tok/s peakR={vr["peak_reserved"]}', flush=True)
            if r >= 1:
                ok_times.append(dt)
                append(dict(kind='step0_prefill167', model='nemochonk', tier=tier, ctx=ctx, run=r - 1,
                            path='fast', prefill_s=round(dt, 4), tok_s=round(ctx / dt, 2),
                            peak_alloc_gib=vr['peak_alloc'], peak_reserved_gib=vr['peak_reserved'],
                            t3_zero=not bool(getattr(eng, '_tier_has_t3', False)), t1_gib=t1g))
        ok_times_by_ctx[ctx] = ok_times
        append(dict(kind='step0_prefill_summary167', model='nemochonk', tier=tier, ctx=ctx, path='fast',
                    n_ok=len(ok_times), n_err=oom_n,
                    mean_s=round(statistics.mean(ok_times), 4) if ok_times else None,
                    mean_tok_s=round(ctx / statistics.mean(ok_times), 2) if ok_times else None))
        if ctx == 16384:
            # working chunked legacy baseline
            leg_times = []; leg_logits = None
            for r in range(3):
                eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize(); t0 = time.perf_counter()
                lg, _ = eng.prefill_layer_major_legacy(ids, capture_taps=False)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                leg_logits = lg
                vr = eng.vram_gib()
                if r >= 1:
                    leg_times.append(dt)
                    append(dict(kind='step0_prefill167', model='nemochonk', tier=tier, ctx=ctx, run=r - 1,
                                path='legacy', prefill_s=round(dt, 4), tok_s=round(ctx / dt, 2),
                                peak_alloc_gib=vr['peak_alloc'], peak_reserved_gib=vr['peak_reserved']))
            append(dict(kind='step0_prefill_summary167', model='nemochonk', tier=tier, ctx=ctx, path='legacy',
                        n_ok=len(leg_times), n_err=0,
                        mean_s=round(statistics.mean(leg_times), 4),
                        mean_tok_s=round(ctx / statistics.mean(leg_times), 2)))
            print(f'[step0 legacy {tier}] 16K mean {statistics.mean(leg_times):.3f}s', flush=True)
            # save reference logits from legacy (or fast if fast succeeded — prefer legacy ref)
            if leg_logits is not None:
                save_file({'logits': leg_logits.detach().cpu().contiguous()},
                          str(WORK / f'prefill_ref_nemo_{tier}.safetensors'))

    # Stage breakdown for 2K (fast path) and 16K (working path: fast if ok else legacy)
    for ctx, use_legacy in ((2048, False), (16384, not ok_times_by_ctx[16384])):
        ids = base_ids[:ctx]
        eng.reset_state(); torch.cuda.empty_cache()
        se = StageEvents()
        orig_lin = eng._pf_linear
        state = {'moe': 0, 'gdp': 0, 'sparse': 0}
        def lin_wrap(lay, rel, x, xrot=None, _o=orig_lin):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            try: return _o(lay, rel, x, xrot=xrot)
            finally:
                e.record(); se.pairs.setdefault('linear_all', []).append((s, e))
                for k in ('moe', 'gdp', 'sparse'):
                    if state[k] > 0: se.pairs.setdefault(f'linear_{k}', []).append((s, e))
        eng._pf_linear = lin_wrap
        for mname, tag in (('_pf_moe', 'moe'), ('_pf_gdp_mixer', 'gdp'), ('_pf_sparse_mixer', 'sparse')):
            orig = getattr(eng, mname)
            def mk(_o=orig, _tag=tag, _name=mname):
                def w(*a, **kw):
                    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                    state[_tag] += 1; s.record()
                    try: return _o(*a, **kw)
                    finally:
                        e.record(); state[_tag] -= 1; se.pairs.setdefault(_name, []).append((s, e))
                return w
            setattr(eng, mname, mk())
        orig_cold = eng._pf_launch_cold_copy
        cs = eng.offload.copy_stream
        def cold_wrap(*a, _o=orig_cold, **kw):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(cs)
            try: return _o(*a, **kw)
            finally:
                e.record(cs); se.pairs.setdefault('h2d_copy_stream', []).append((s, e))
        eng._pf_launch_cold_copy = cold_wrap
        ext = eng.ext
        for mname, tag in (('prefill_dsa_topk', 'dsa_topk_kernel'),
                           ('prefill_dsa_attn_bf16', 'dsa_attn_kernel'),
                           ('prefill_gdp_scan_fast', 'gdp_scan_kernel')):
            orig = getattr(ext, mname)
            def mk2(_o=orig, _tag=tag):
                def w(*a, **kw):
                    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
                    try: return _o(*a, **kw)
                    finally:
                        e.record(); se.pairs.setdefault(_tag, []).append((s, e))
                return w
            setattr(ext, mname, mk2())
        leg_state = {'moe': 0}
        orig_llin = eng._linear
        def leg_lin(lay, rel, x, _o=orig_llin):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
            try: return _o(lay, rel, x)
            finally:
                e.record(); se.pairs.setdefault('leg_linear_ms', []).append((s, e))
                if leg_state['moe'] > 0: se.pairs.setdefault('leg_linear_moe_ms', []).append((s, e))
        eng._linear = leg_lin
        orig_lmo = eng._moe_prefill
        def leg_moe(*a, **kw):
            leg_state['moe'] += 1
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
            try: return orig_lmo(*a, **kw)
            finally:
                e.record(); leg_state['moe'] -= 1; se.pairs.setdefault('leg_moe_ms', []).append((s, e))
        eng._moe_prefill = leg_moe
        for tname, tag in (('matmul', 'attn_matmul_ms'), ('einsum', 'attn_einsum_ms'), ('topk', 'topk_all_ms')):
            orig_t = getattr(torch, tname)
            def mk_t(_o=orig_t, _tag=tag):
                def w(*a, **kw):
                    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
                    try: return _o(*a, **kw)
                    finally:
                        e.record(); se.pairs.setdefault(_tag, []).append((s, e))
                        if _tag == 'topk_all_ms' and leg_state['moe'] > 0: se.pairs.setdefault('topk_in_moe_ms', []).append((s, e))
                return w
            setattr(torch, tname, mk_t())
        orig_ex = getattr(ext, 'gdp_scan')
        def ex_gdp(*a, **kw):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
            try: return orig_ex(*a, **kw)
            finally:
                e.record(); se.pairs.setdefault('ext_gdp_scan_ms', []).append((s, e))
        setattr(ext, 'gdp_scan', ex_gdp)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        path = 'legacy' if use_legacy else 'fast'
        if use_legacy:
            eng.prefill_layer_major_legacy(ids, capture_taps=False)
        else:
            eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        m = {
            'wall_s_ms': round(wall * 1000, 3),
            'linear_all_ms': round(se.sum_ms('linear_all'), 3),
            'leg_dense_ms': round(se.sum_ms('leg_linear_ms'), 3),
            'moe_total_ms': round(se.sum_ms('_pf_moe'), 3),
            'moe_expert_gemm_and_other_ms': round(se.sum_ms('_pf_moe') - se.sum_ms('linear_moe'), 3),
            'leg_moe_ms': round(se.sum_ms('leg_moe_ms'), 3),
            'leg_moe_linear_ms': round(se.sum_ms('leg_linear_moe_ms'), 3),
            'gdp_total_ms': round(se.sum_ms('_pf_gdp_mixer'), 3),
            'gdp_scan_kernel_ms': round(se.sum_ms('gdp_scan_kernel'), 3),
            'ext_gdp_scan_ms': round(se.sum_ms('ext_gdp_scan_ms'), 3),
            'sparse_total_ms': round(se.sum_ms('_pf_sparse_mixer'), 3),
            'dsa_topk_kernel_ms': round(se.sum_ms('dsa_topk_kernel'), 3),
            'dsa_attn_kernel_ms': round(se.sum_ms('dsa_attn_kernel'), 3),
            'attn_matmul_ms': round(se.sum_ms('attn_matmul_ms'), 3),
            'attn_einsum_ms': round(se.sum_ms('attn_einsum_ms'), 3),
            'topk_non_moe_ms': round(se.sum_ms('topk_all_ms') - se.sum_ms('topk_in_moe_ms'), 3),
            'h2d_copy_stream_ms': round(se.sum_ms('h2d_copy_stream'), 3),
        }
        append(dict(kind='step0_prefill_stages167', model='nemochonk', tier=tier, ctx=ctx, path=path, stages=m))
        print(f'[step0 stages {tier}] ctx={ctx} {path} {json.dumps(m)}', flush=True)


@torch.no_grad()
def run_sampled(tier):
    os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession, _filtered_probs_row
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
        rec = dict(kind='step0_sampled167', tier=tier, spec_mode='k0', domain=dom,
                   seed=int(seed), tok_s=round(128.0 / wall, 3), wall_s=round(wall, 4),
                   ms_step_avg=round(tstep / 128 * 1000, 4), ms_sample_avg=round(tsample / 128 * 1000, 4),
                   peak_reserved_gib=vr['peak_reserved'],
                   rss_gib=eng.offload_stats().get('rss_gib'),
                   t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
        append(rec)
        return rec

    for di, (dom, text) in enumerate(PROMPTS):
        for seed in (42, 43):
            r = k0_run(dom, text, seed)
        print(f'[step0 sampled {tier}] k0 {dom} {r["tok_s"]}', flush=True)

    # Profiler snapshot of one K0 window for .item()/sync/copy/kernel breakdown
    ids = [int(x) for x in tok(PROMPTS[0][1], add_special_tokens=False)['input_ids']]
    gen = torch.Generator(device=eng.dev).manual_seed(42)
    eng.reset_state(); logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
    p = _filtered_probs_row(logits.detach(), 1.0, 1.0, 0, 0.005)
    cur = int(torch.multinomial(p, 1, generator=gen).item())
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(24):
            eng.step(cur, use_graph=True)
            p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize()
    evs = prof.key_averages()
    items = {e.key: round(e.self_cpu_time_total / 1000.0, 3) for e in evs
             if any(s in e.key for s in ('item', '_local_scalar_dense', 'synchronize', 'topk', 'sort', 'multinomial', 'Memcpy', 'copy_'))}
    append(dict(kind='step0_sampled_profiler167', tier=tier, mode='k0', steps=24,
                cpu_ms_self=items, note='self cpu ms over 24 sampled steps'))
    del prof

    def spec_run(sess, label, dom, text, seed):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        sess.reset_state()
        torch.cuda.reset_peak_memory_stats()
        sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            min_p=0.005, generator=gen)
        for _ in range(4):
            sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=gen)
        # wrap rollback and finish timing on session for breakdown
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
        rec = dict(kind='step0_sampled167', tier=tier, spec_mode=label,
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
        append(rec)
        return rec

    auto_sess = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False),
        spec_mode='auto')
    for di, (dom, text) in enumerate(PROMPTS):
        for seed in (42, 43):
            r = spec_run(auto_sess, 'auto', dom, text, seed)
        print(f'[step0 sampled {tier}] auto {dom} {r["tok_s"]} resolved={r["resolved_mode"]}', flush=True)
    # explicit lookup session too
    lk_sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False, spec_mode='lookup')
    for di, (dom, text) in enumerate(PROMPTS[:3]):
        r = spec_run(lk_sess, 'lookup', dom, text, 42)
    del lk_sess
    # dflash explicit session (loads neural drafter)
    df_sess = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False),
        spec_mode='dflash')
    for di, (dom, text) in enumerate(PROMPTS):
        for seed in (42, 43):
            r = spec_run(df_sess, 'dflash', dom, text, seed)
        print(f'[step0 sampled {tier}] dflash {dom} {r["tok_s"]} resolved={r["resolved_mode"]}', flush=True)
    # profiler snapshot of sampled spec window (lookahead via existing session)
    sess = df_sess
    ids = [int(x) for x in tok(PROMPTS[0][1], add_special_tokens=False)['input_ids']]
    gen = torch.Generator(device=eng.dev).manual_seed(42)
    sess.reset_state()
    sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=gen)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        ntok = 0
        while ntok < 32:
            em, _ = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005,
                                      generator=gen)
            ntok += len(em)
    evs = prof.key_averages()
    items = {e.key: dict(cpu_ms=round(e.self_cpu_time_total / 1000.0, 3), count=e.count)
             for e in evs if any(s in e.key for s in ('item', '_local_scalar_dense', 'synchronize', 'topk', 'sort', 'multinomial', 'Memcpy'))}
    append(dict(kind='step0_sampled_profiler167', tier=tier, mode='dflash', steps_emitted=ntok,
                cpu_ops=items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['prefill', 'sampled'], required=True)
    ap.add_argument('--tier', required=True, choices=['2.50', '2.80', '3.00'])
    ap.add_argument('--ctx', type=int, default=16384)
    a = ap.parse_args()
    print(f'start {a.mode} {a.tier}', flush=True)
    if a.mode == 'prefill':
        run_prefill(a.tier)
    else:
        run_sampled(a.tier)
    print(f'done {a.mode} {a.tier}', flush=True)


if __name__ == '__main__':
    main()
