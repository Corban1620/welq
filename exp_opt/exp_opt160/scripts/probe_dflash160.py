"""exp160 Step 1: read-only DFlash telemetry probe (no engine/checkpoint edits).

Runs the canonical exp159 live DFlash suite (6 prompts) on 2.50/2.80/3.00 across
T=0.0 greedy and T=1.0 min_p=0.005 seeds 42/43/44 (+ canonical per-prompt seed).
Logs per-tier/seed/prompt timing, tau, M distribution, lookup burst outcomes,
probation/dynamic-T1 lifecycle, T1 hit rate, T2 bytes/step, per-M timings, and
2.50 Code-Edit output prefix.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ.setdefault('WELQ_DFLASH_RESERVE', '0')
os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
os.environ.setdefault('WELQ_PF_RECENCY_MAX', '0')
os.environ.setdefault('WELQ_DYN_T1_BUDGET_GIB', '14.80')
os.environ.setdefault('WELQ_VERIFY_MS', '2,4,8')
os.environ.setdefault('WELQ_DFLASH_BASE_DRAFT', '1')
os.environ.setdefault('WELQ_DFLASH_NSTRONG_MIN', '3')
os.environ.setdefault('WELQ_DFLASH_ADAPT', '0')
os.environ.setdefault('WELQ_DFLASH_LAZY', '1')
os.environ.setdefault('WELQ_DFLASH_PROBATION', '4')
os.environ.setdefault('WELQ_DFLASH_LAZY_SHORT', '64')
os.environ.setdefault('WELQ_DFLASH_FUZZY', '1')
os.environ.setdefault('WELQ_VER_TIER_STATS', '1')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt160/scripts')]
import numpy as np
import torch
import common160 as C

CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')
REFACTOR_PROMPT = "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]"
PROMPTS_ORDER = [
    ('Coding', 'Write a concise Python function to merge two sorted lists and include two example calls.'),
    ('Code-Edit', CODE_EDIT_REPEAT),
    ('Tools/JSON', 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.'),
    ('Math', 'Compute 17 * 23 step by step and explain each arithmetic step concisely.'),
    ('Chat/Prose', 'Explain in two short paragraphs why the sky is blue and why sunsets are red.'),
    ('Code-Refactor', REFACTOR_PROMPT),
]
PROMPT_DI = {name: i for i, (name, _) in enumerate(PROMPTS_ORDER)}


def mean(xs):
    return float(sum(xs) / len(xs)) if xs else None


def summarize_stats(sts, tier, domain, seed_label, seed, temperature, requested, emitted, wall, tok, eng,
                    k0_refs, output_text, extra):
    # M distribution over timed round records (including M=0 pending final round separately)
    m_counts = {}
    for r in sts:
        k = str(int(r.get('M', 0)))
        m_counts[k] = m_counts.get(k, 0) + 1
    timed = [r for r in sts if int(r.get('M', 0)) > 0]

    def _tau_mean(rows):
        return round(mean([float(r.get('tau', r.get('emitted', 0))) for r in rows]), 4) if rows else None

    m2_dflash = [r for r in timed if int(r.get('M', 0)) == 2 and r.get('suffix_source') == 'dflash2']
    m2_all = [r for r in timed if int(r.get('M', 0)) == 2]
    lookup_rounds = [r for r in timed if r.get('suffix_source') in ('lookup', 'agree')]
    m4_lookup = [r for r in timed if int(r.get('M', 0)) == 4 and r.get('suffix_source') in ('lookup', 'agree')]
    m8_lookup = [r for r in timed if int(r.get('M', 0)) == 8 and r.get('suffix_source') in ('lookup', 'agree')]
    bursts = [r for r in timed if int(r.get('M', 0)) in (4, 8) and r.get('suffix_source') in ('lookup', 'agree')]
    zero_acc = [r for r in bursts if int(r.get('accepted_drafts', 0)) <= 1]
    no_acc = [r for r in bursts if int(r.get('accepted_drafts', 0)) == 0]
    # Per-M timing breakdown (M=1,2,4,8)
    by_m = {}
    for m in (1, 2, 4, 8):
        rr = [r for r in timed if int(r.get('M', 0)) == m]
        if rr:
            by_m[str(m)] = dict(
                n=len(rr),
                draft_ms=round(mean([float(r.get('draft_ms', 0.0)) for r in rr]), 4),
                verify_ms=round(mean([float(r.get('verify_ms', 0.0)) for r in rr]), 4),
                sample_ms=round(mean([float(r.get('sample_ms', 0.0)) for r in rr]), 4),
                step_ms=round(mean([float(r.get('step_ms', 0.0)) for r in rr]), 4),
                tau=round(mean([float(r.get('tau', 0)) for r in rr]), 4),
                accepted_mean=round(mean([float(r.get('accepted_drafts', 0)) for r in rr]), 4),
                suffix_sources={s: sum(1 for x in rr if x.get('suffix_source') == s)
                                for s in sorted({x.get('suffix_source') for x in rr})},
            )
    samples = extra.get('step_samples', [])
    t1_hits = sum(x.get('n_t1', 0) for x in samples)
    t2_hits = sum(x.get('n_t2', 0) for x in samples)
    t3_hits = sum(x.get('n_t3', 0) for x in samples)
    tot_ex = t1_hits + t2_hits + t3_hits
    t1_pct = round(100.0 * t1_hits / tot_ex, 3) if tot_ex else 0.0
    t2_bytes = [x.get('t2_bytes', 0) for x in samples if x.get('M', 0) > 0]
    # per-M t1 hit / t2 bytes
    for m in (1, 2, 4, 8):
        ss = [x for x in samples if int(x.get('M', 0)) == m]
        if str(m) in by_m and ss:
            tt = sum(x.get('n_t1', 0) + x.get('n_t2', 0) + x.get('n_t3', 0) for x in ss)
            by_m[str(m)]['t1_hit_pct'] = round(100.0 * sum(x.get('n_t1', 0) for x in ss) / max(1, tt), 3)
            by_m[str(m)]['t2_bytes_mean'] = round(mean([x.get('t2_bytes', 0) for x in ss]), 1)
    out = dict(
        kind='probe_dflash160', tier=tier, domain=domain,
        seed_label=seed_label, seed=int(seed), temperature=float(temperature),
        requested=int(requested), emitted=int(emitted), rounds=len(sts),
        timed_rounds=len(timed),
        wall_s=round(float(wall), 4), tok_s_req=round(float(tok), 2),
        tok_s_emit=round(float(emitted / max(wall, 1e-9)), 2),
        k0_ref=extra.get('k0_ref'), k0_ref_tok_s=extra.get('k0_ref_tok_s'),
        mean_tau=round(float(emitted / max(1, len(sts))), 4),
        mean_tau_rounds=round(mean([float(r.get('tau', 0)) for r in sts]) or 0.0, 4),
        m2_dflash_mean_tau=_tau_mean(m2_dflash),
        m2_all_mean_tau=_tau_mean(m2_all),
        m4_lookup_mean_tau=_tau_mean(m4_lookup),
        m8_lookup_mean_tau=_tau_mean(m8_lookup),
        m4_lookup_n=len(m4_lookup), m8_lookup_n=len(m8_lookup),
        m2_dflash_n=len(m2_dflash),
        M_counts=m_counts,
        lookup_trigger_rate=round(len(lookup_rounds) / max(1, len(timed)), 4),
        lookup_burst_n=len(bursts),
        lookup_zero_accept_rate=round(len(zero_acc) / max(1, len(bursts)), 4) if bursts else 0.0,
        lookup_zero_accept_n=len(zero_acc),
        lookup_no_draft_accept_rate=round(len(no_acc) / max(1, len(bursts)), 4) if bursts else 0.0,
        lookup_no_draft_accept_n=len(no_acc),
        suffix_source_counts=extra.get('suffix_source_counts', {}),
        probation_unload_fired=bool(extra.get('probation_unload_fired', False)),
        probation_unload_step=extra.get('probation_unload_step'),
        probation_unload_steps=extra.get('probation_unload_steps', []),
        lookup_heavy_end=bool(extra.get('lookup_heavy_end', False)),
        dyn_t1_gib_max=round(float(extra.get('dyn_t1_gib_max', 0.0)), 4),
        dyn_t1_gib_end=round(float(extra.get('dyn_t1_gib_end', 0.0)), 4),
        t1_total_gib_end=round(float(extra.get('t1_total_gib_end', 0.0)), 4),
        t1_expert_hit_pct=t1_pct,
        t2_expert_accesses=t2_hits,
        t2_bytes_step_mean=round(mean(t2_bytes), 1) if t2_bytes else 0.0,
        t2_bytes_step_max=int(max(t2_bytes)) if t2_bytes else 0,
        timing_by_M=by_m,
        output_prefix150=output_text[:150] if output_text else '',
        output_chars=len(output_text or ''),
    )
    out.update(extra.get('run_meta', {}))
    return out


def _step_tier_counts(eng, M):
    routes = getattr(eng, '_ver_routes_all_np', None)
    pl = getattr(eng, '_tier_placement', None)
    if routes is None or pl is None or int(M) <= 0:
        return dict(n_t1=0, n_t2=0, n_t3=0, t2_bytes=0, M=int(M))
    n_moe = len(getattr(eng, '_moe_graph_layers', []))
    rows = np.arange(n_moe, dtype=np.int64)[:, None]
    ids = routes[:n_moe, :int(M) * 10].astype(np.int64)
    if ids.size == 0:
        return dict(n_t1=0, n_t2=0, n_t3=0, t2_bytes=0, M=int(M))
    tiers = pl['tier_of'][rows, ids]
    pb = pl['pair_bytes'][rows, ids]
    n1 = int((tiers == 0).sum()); n2 = int((tiers == 1).sum()); n3 = int((tiers == 2).sum())
    t2_bytes = int(pb[tiers == 1].sum())
    return dict(n_t1=n1, n_t2=n2, n_t3=n3, t2_bytes=t2_bytes, M=int(M))


def run_one(sess, eng, tok, tier, domain, text, temperature, seed_label, seed,
            n, max_ctx, k0_refs, sess_unloads, wrap_round):
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    if len(ids) > max_ctx - n - 64:
        ids = ids[-(max_ctx - n - 64):]
    gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
    sess.reset_state()
    sess._probe_round = 0
    sess._probe_unload_steps = []
    sess._probe_samples = []
    sess._probe_dyn_log = []
    # wrapper installed once per session; read step counter
    if temperature == 0.0:
        sess.prefill_cached(ids, sample=False)
        # warmup 4 greedy rounds (not timed), capture output too
        out_ids = []
        for _ in range(4):
            em, _ = sess.step_greedy()
            out_ids.extend(int(x) for x in em)
            sess._probe_round += 1
        s0 = len(sess.stats)
        samples0 = len(sess._probe_samples) if hasattr(sess, '_probe_samples') else 0
        emitted = 0; t0 = time.perf_counter()
        while emitted < n:
            em, rec = sess.step_greedy()
            out_ids.extend(int(x) for x in em)
            emitted += len(em)
            sess._probe_round += 1
            if hasattr(sess, '_probe_samples'):
                sess._probe_samples.append(_step_tier_counts(eng, rec.get('M', 0)))
            sess._probe_dyn_log.append(float(getattr(eng, '_dyn_t1_bytes', 0.0) / 2**30))
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    else:
        sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            min_p=0.005, generator=gen)
        out_ids = []
        for _ in range(4):
            em, _ = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005,
                                      generator=gen)
            out_ids.extend(int(x) for x in em)
            sess._probe_round += 1
            sess._probe_dyn_log.append(float(getattr(eng, '_dyn_t1_bytes', 0.0) / 2**30))
        s0 = len(sess.stats)
        emitted = 0; t0 = time.perf_counter()
        while emitted < n:
            em, rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005,
                                        generator=gen, max_new=n - emitted)
            out_ids.extend(int(x) for x in em)
            emitted += len(em)
            sess._probe_round += 1
            if hasattr(sess, '_probe_samples'):
                sess._probe_samples.append(_step_tier_counts(eng, rec.get('M', 0)))
            sess._probe_dyn_log.append(float(getattr(eng, '_dyn_t1_bytes', 0.0) / 2**30))
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    # per-step samples: we only collected samples during warmup? reset samples before each run
    # run_one initializes _probe_samples externally; see main
    output_text = tok.decode([int(x) for x in out_ids], skip_special_tokens=False)
    unload_steps = list(getattr(sess, '_probe_unload_steps', []))
    dyn_max = max([float(getattr(eng, '_dyn_t1_bytes', 0.0) / 2**30)] + list(getattr(sess, '_probe_dyn_log', [0.0])))
    dyn_end = float(getattr(eng, '_dyn_t1_bytes', 0.0) / 2**30)
    pl = getattr(eng, '_tier_placement', {}) or {}
    t1_total = float(pl.get('bytes_t1', 0)) / 2**30
    k0 = k0_refs.get(tier, {})
    extra = dict(
        k0_ref=k0.get('k0'), k0_ref_tok_s=k0.get('k0_min'),
        probation_unload_fired=bool(unload_steps),
        probation_unload_step=(unload_steps[0] if unload_steps else None),
        probation_unload_steps=unload_steps,
        lookup_heavy_end=bool(getattr(sess, '_lookup_heavy', False)),
        dyn_t1_gib_max=dyn_max, dyn_t1_gib_end=dyn_end,
        t1_total_gib_end=t1_total,
        suffix_source_counts={s: sum(1 for r in sts if r.get('suffix_source') == s)
                              for s in sorted({r.get('suffix_source') for r in sts})},
        step_samples=list(getattr(sess, '_probe_samples', [])),
        output_text=output_text,
    )
    return summarize_stats(sts, tier, domain, seed_label, seed, temperature, n, emitted, wall,
                           n / max(wall, 1e-9), eng, k0_refs, output_text, extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.50,2.80,3.00')
    ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--domains', default=None)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--max-ctx', type=int, default=4096)
    ap.add_argument('--out', default=str(C.RES / 'probe_dflash160.jsonl'))
    ap.add_argument('--include-canonical', action='store_true', default=True)
    ap.add_argument('--ram-budget-gb', type=float, default=float(os.environ.get('WELQ_RAM_BUDGET_GB', '32.0')))
    ap.add_argument('--append', action='store_true')
    args = ap.parse_args()
    out = Path(args.out)
    if not args.append:
        out.unlink(missing_ok=True)
    k0_refs = C.load_k0_refs()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    tiers = [x.strip() for x in args.tiers.split(',') if x.strip()]
    dom_filter = set(args.domains.split(',')) if args.domains else None
    for tier in tiers:
        ckpt = C.CKPT[tier]
        tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
        t_load = time.time()
        eng = NemoChonkEngine(ckpt, max_ctx=args.max_ctx, kv_dtype='bf16', verbose=False,
                              offload='tiered', vram_budget_gb=14.0,
                              ram_budget_gb=args.ram_budget_gb,
                              offload_experts=os.environ.get('WELQ_OFFLOAD_EXPERTS'))
        eng.capture_graph(); eng.reset_state()
        eng._ver_tier_stats = True
        sess = NemoChonkDFlashSession(
            eng, None, max_draft=7, lookup=True, verbose=False,
            dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False))
        sess._probe_samples = []
        sess._probe_dyn_log = []
        sess._probe_round = 0
        sess._probe_unload_steps = []
        orig_after = sess._after_round_regime
        def _wrapped_after():
            had = sess.dflash is not None
            orig_after()
            if had and sess.dflash is None:
                sess._probe_unload_steps.append(int(getattr(sess, '_probe_round', -1)))
        sess._after_round_regime = _wrapped_after
        sess._probe_samples = []
        sess._probe_dyn_log = []
        print(f'[probe160:{tier}] loaded {time.time()-t_load:.1f}s vram={eng.vram_gib()}', flush=True)
        for di, (domain, text) in enumerate(PROMPTS_ORDER):
            if dom_filter and domain not in dom_filter: continue
            # T=0.0 greedy
            sess._probe_samples = []; sess._probe_dyn_log = []
            rec = run_one(sess, eng, tok, tier, domain, text, 0.0, 'greedy', 0, args.n,
                          args.max_ctx, k0_refs, sess._probe_unload_steps, None)
            C.append(out, rec)
            # T=1.0 seeds
            for sd in seeds:
                sess._probe_samples = []; sess._probe_dyn_log = []
                rec = run_one(sess, eng, tok, tier, domain, text, 1.0, f'seed{sd}', sd, args.n,
                              args.max_ctx, k0_refs, sess._probe_unload_steps, None)
                C.append(out, rec)
            if args.include_canonical:
                csd = 158000 + di * 37
                sess._probe_samples = []; sess._probe_dyn_log = []
                rec = run_one(sess, eng, tok, tier, domain, text, 1.0, 'canonical', csd, args.n,
                              args.max_ctx, k0_refs, sess._probe_unload_steps, None)
                C.append(out, rec)
        try: eng.close()
        except Exception: pass
        try:
            sess.dflash = None; sess.eng = None; sess.lookup = None; sess._dflash_factory = None
        except Exception: pass
        del sess, eng
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
