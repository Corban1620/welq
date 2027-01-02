"""exp167 Part B final sampled T=1.0 benchmark (T=1.0, top_p=0.95, min_p=0.005)."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['WELQ_DFLASH_RESERVE'] = '0'
os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
os.environ['WELQ_DYN_T1_SAFETY_MB'] = '96'
os.environ['WELQ_DFLASH_BASE_DRAFT'] = '3'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT_MAIN = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
CKPT = {t: ROOT_MAIN / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
DFLASH153 = ROOT_MAIN / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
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
T_S, TP_S, MP_S = 1.0, 0.95, 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--welq-root', default=str(ROOT_MAIN))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--tier', required=True)
    ap.add_argument('--modes', default='k0,auto,dflash')
    ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--out', required=True)
    ap.add_argument('--qtemp', default='')
    ap.add_argument('--baseline', action='store_true')
    a = ap.parse_args()
    sys.path.insert(0, a.welq_root)
    if a.baseline:
        os.environ['WELQ_FAST_REJECTION'] = '0'
        os.environ['WELQ_FAST_SAMPLE'] = '0'
        os.environ['WELQ_DFLASH_QTEMP'] = '1.0'
        os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1'
        os.environ['WELQ_FAST_SAMPLE_FILTER'] = '0'
        os.environ['WELQ_DFLASH_BREAKEVEN_WIN'] = '12'
    else:
        os.environ['WELQ_FAST_REJECTION'] = '1'
        os.environ.pop('WELQ_FAST_SAMPLE', None)
        os.environ.pop('WELQ_M1_SAMPLE_BURST_DISABLE', None)
        os.environ.pop('WELQ_M1_SAMPLE_BURST', None)
        os.environ.pop('WELQ_FAST_SAMPLE_FILTER', None)
        os.environ.pop('WELQ_DFLASH_BREAKEVEN_WIN', None)
        os.environ.pop('WELQ_DFLASH_NSTRONG_MIN', None)
        if a.qtemp:
            os.environ['WELQ_DFLASH_QTEMP'] = a.qtemp
        else:
            os.environ.pop('WELQ_DFLASH_QTEMP', None)
    import torch
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession, _filtered_probs_row
    from welq.spec.sampling import sample_logits_token
    from transformers import AutoTokenizer
    out_path = ROOT_MAIN / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    def append(rec):
        with open(out_path, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
    tier = a.tier; seeds = [int(x) for x in a.seeds.split(',')]
    tok = AutoTokenizer.from_pretrained(str(CKPT[tier]), trust_remote_code=True)
    eng = NemoChonkEngine(CKPT[tier], max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)
    for mode in a.modes.split(','):
        sess = None
        try:
            eng.reset_state()
        except Exception:
            pass
        try:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats()
        if mode != 'k0':
            sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                          dflash_factory=factory, spec_mode=mode)
            resolved = sess.resolved_spec_mode
        else:
            resolved = 'k0'
        def run(text, seed):
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
            if mode == 'k0':
                use_fast = os.environ.get('WELQ_FAST_SAMPLE', '1') != '0'
                def sample_cur(lg):
                    if use_fast:
                        return int(sample_logits_token(lg.detach(), T_S, TP_S, 0, MP_S, generator=gen))
                    p = _filtered_probs_row(lg.detach(), T_S, TP_S, 0, MP_S)
                    return int(torch.multinomial(p, 1, generator=gen).item())
                eng.reset_state()
                lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
                cur = sample_cur(lg)
                for _ in range(4):
                    eng.step(cur, use_graph=True)
                    cur = sample_cur(eng.logits)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(128):
                    eng.step(cur, use_graph=True)
                    cur = sample_cur(eng.logits)
                torch.cuda.synchronize()
                return 128.0 / (time.perf_counter() - t0), 128, 1.0, 0.0, {}, 0
            sess.reset_state()
            sess.prefill_cached(ids, sample=True, temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen)
            for _ in range(4):
                sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen, max_new=128)
            out = []; s0 = len(sess.stats)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            while len(out) < 128:
                em, rec = sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S,
                                            generator=gen, max_new=128 - len(out))
                out.extend(int(x) for x in em)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            sts = sess.stats[s0:]
            nround = max(1, len(sts))
            draft_ms = sum(float(r.get('draft_ms', 0.0)) for r in sts) / nround
            mh = {}
            for r in sts:
                kk = str(r.get('M'))
                mh[kk] = mh.get(kk, 0) + 1
            fb = sum(1 for r in sts if r.get('suffix_source') in ('target_m1', 'fallback'))
            return 128.0 / wall, nround, len(out) / nround, draft_ms, mh, fb
        rows = []
        for dom, text in PROMPTS:
            for seed in seeds:
                tp, nround, tau, dms, mh, fb = run(text, seed)
                rec = dict(kind='partB_final167', tag=a.tag, tier=tier, mode=mode, resolved_mode=resolved,
                           domain=dom, seed=seed, tok_s=round(tp, 3), rounds=nround,
                           tau=round(tau, 4), draft_ms=round(dms, 4), m_hist=mh, fallback_rounds=fb,
                           peak_reserved_gib=round(eng.vram_gib()['peak_reserved'], 4),
                           t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
                append(rec); rows.append(rec)
        bm = statistics.mean(r['tok_s'] for r in rows)
        rec = dict(kind='partB_final_summary167', tag=a.tag, tier=tier, mode=mode,
                   resolved_mode=resolved, n=len(rows), tok_s_mean=round(bm, 3),
                   tok_s_median=round(statistics.median(r['tok_s'] for r in rows), 3),
                   tau_mean=round(statistics.mean(r['tau'] for r in rows), 4),
                   fallback_rounds=int(sum(r.get('fallback_rounds', 0) for r in rows)),
                   peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                   all_t3_zero=all(r['t3_zero'] for r in rows))
        append(rec)
        for dom in sorted({r['domain'] for r in rows}):
            dr = [r for r in rows if r['domain'] == dom]
            append(dict(kind='partB_final_domain167', tag=a.tag, tier=tier, mode=mode, domain=dom,
                        tok_s_mean=round(statistics.mean(x['tok_s'] for x in dr), 3),
                        tau_mean=round(statistics.mean(x['tau'] for x in dr), 4)))
        print(f'[partB final {a.tag} {tier} {mode}] mean {bm:.2f} median {rec["tok_s_median"]:.2f} tau {rec["tau_mean"]:.3f} peakR {rec["peak_reserved_gib"]:.3f}', flush=True)
        if sess is not None:
            sess.grammar_session = None
            del sess; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
