"""exp167 Part B clean sampled T=1.0 (top_p=.95, min_p=.005) A/B: legacy vs fast rejection."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['WELQ_DFLASH_RESERVE'] = '0'
os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
from partB_ab_interleaved167 import PROMPTS

OUT = ROOT / 'exp_opt/exp_opt167/results/partB_fast_ab167.jsonl'
CKPT = {t: ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
T_S, TP_S, MP_S = 1.0, 0.95, 0.005


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True)
    ap.add_argument('--modes', default='auto,dflash')
    ap.add_argument('--seeds', default='42,43')
    a = ap.parse_args(); tier = a.tier
    seeds = [int(x) for x in a.seeds.split(',')]
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)

    for mode in a.modes.split(','):
        sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                      dflash_factory=factory, spec_mode=mode)

        def spec_run(text, seed, fast):
            os.environ['WELQ_FAST_REJECTION'] = '1' if fast else '0'
            os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1'
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
            sess.reset_state()
            sess.prefill_cached(ids, sample=True, temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen)
            for _ in range(4):
                sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S,
                                  generator=gen, max_new=128)
            out = []
            torch.cuda.synchronize(); t0 = time.perf_counter()
            while len(out) < 128:
                em, rec = sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S,
                                            generator=gen, max_new=128 - len(out))
                out.extend(int(x) for x in em)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            os.environ['WELQ_FAST_REJECTION'] = '1'
            return out[:128], wall

        rows = []
        for dom, text in PROMPTS:
            for seed in seeds:
                ob, wb1 = spec_run(text, seed, False)
                oa, wa = spec_run(text, seed, True)
                ob2, wb2 = spec_run(text, seed, False)
                vb = 0.5 * (wb1 + wb2)
                tb = 128.0 / vb; ta = 128.0 / wa
                vr = eng.vram_gib()
                rec = dict(kind='partB_fast_ab167', tier=tier, mode=mode, domain=dom, seed=int(seed),
                           base_tok_s=round(tb, 3), fast_tok_s=round(ta, 3),
                           gain_pct=round((ta / tb - 1.0) * 100.0, 3),
                           base_wall_s=round(vb, 4), fast_wall_s=round(wa, 4),
                           peak_reserved_gib=round(vr['peak_reserved'], 4),
                           t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
                append(rec); rows.append(rec)
                print(f'[partB fastAB {tier} {mode}] {dom} s{seed} {tb:.2f} -> {ta:.2f} ({rec["gain_pct"]:+.2f}%) peakR {rec["peak_reserved_gib"]:.3f}', flush=True)
        # per-domain and overall summaries
        bm = statistics.mean(r['base_tok_s'] for r in rows); fm = statistics.mean(r['fast_tok_s'] for r in rows)
        summ = dict(kind='partB_fast_summary167', tier=tier, mode=mode,
                    base_tok_s_mean=round(bm, 3), fast_tok_s_mean=round(fm, 3),
                    mean_gain_pct=round(statistics.mean(r['gain_pct'] for r in rows), 3),
                    median_gain_pct=round(statistics.median(r['gain_pct'] for r in rows), 3),
                    ratio_of_means_gain_pct=round((fm / bm - 1.0) * 100.0, 3),
                    max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                    all_t3_zero=all(r['t3_zero'] for r in rows))
        append(summ)
        for dom in sorted({r['domain'] for r in rows}):
            dr = [r for r in rows if r['domain'] == dom]
            ds = dict(kind='partB_fast_domain167', tier=tier, mode=mode, domain=dom,
                      base_tok_s_mean=round(statistics.mean(x['base_tok_s'] for x in dr), 3),
                      fast_tok_s_mean=round(statistics.mean(x['fast_tok_s'] for x in dr), 3),
                      mean_gain_pct=round(statistics.mean(x['gain_pct'] for x in dr), 3))
            append(ds)
            print(f'[partB fastDOM {tier} {mode}] {dom}: {ds["base_tok_s_mean"]:.2f} -> {ds["fast_tok_s_mean"]:.2f} ({ds["mean_gain_pct"]:+.1f}%)', flush=True)
        print(f'[partB fastSUM {tier} {mode}] base {bm:.2f} -> fast {fm:.2f} mean {summ["mean_gain_pct"]:+.2f}% median {summ["median_gain_pct"]:+.2f}%', flush=True)
        del sess; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
