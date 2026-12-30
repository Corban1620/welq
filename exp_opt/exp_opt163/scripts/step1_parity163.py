"""exp163 v1.0: 128/128 lossless greedy parity for lookup + dflash + auto modes and graph-vs-eager."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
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
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import torch
import common163 as C

CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')


@torch.no_grad()
def graph_vs_eager(eng, ids, n=64):
    def run(use_graph):
        eng.reset_state()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        cur = int(logits.argmax().item())
        outs = []
        for i in range(n):
            eng.step(cur, use_graph=use_graph)
            lg = eng.logits.detach().float().clone()
            outs.append(lg)
            cur = int(lg.argmax().item())
        return torch.stack(outs, 0)
    e = run(False); g = run(True)
    md = float((e - g).abs().max().item())
    eq = bool(torch.equal(e, g))
    del e, g
    torch.cuda.empty_cache()
    return dict(tokens=n, max_abs_diff=md, exact_equal=eq)


@torch.no_grad()
def run_tier(tier, out):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = C.CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    prompts = [('capital', 'The capital of France is'),
               ('code', CODE_EDIT_REPEAT)]
    gve = graph_vs_eager(eng, tok('The quick brown fox jumps over the lazy dog.', add_special_tokens=False)['input_ids'][:16], 64)
    C.append(out, dict(kind='graph_eager163', tier=tier, **gve))
    # Baseline target K=0 greedy (eager path)
    base = {}
    for pname, text in prompts:
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        t0 = time.time()
        gen = eng.generate_greedy(ids, n_tokens=64, use_graph=False)
        base[pname] = dict(ids=ids, gen=gen, wall=time.time() - t0)

    # Auto resolution check without loading DFlash weights
    auto_probe = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False),
        spec_mode='auto')
    res_auto = auto_probe.spec_mode
    auto_tel = auto_probe.spec_telemetry()
    C.append(out, dict(kind='auto_resolution163', tier=tier,
                       requested_spec_mode='auto', resolved_spec_mode=res_auto,
                       raw_post_dflash_headroom_gib=round(float(auto_tel['raw_post_dflash_headroom_gib']), 4),
                       threshold_gib=float(os.environ.get('WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB', '1.0') or 1.0),
                       lookup_enabled=bool(auto_tel['lookup_enabled']),
                       dflash_loaded=bool(auto_tel['dflash_loaded'])))
    # drop probe without loading DFlash (lazy)
    try: auto_probe._dflash_factory = None
    except Exception: pass
    del auto_probe; gc.collect()

    modes = [('lookup', None), ('dflash', lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False)),
             ('auto', lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False))]
    total = 0; matches = 0; all_pass = True
    for mode, factory in modes:
        sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                      dflash_factory=factory, spec_mode=mode)
        tel = sess.spec_telemetry()
        C.append(out, dict(kind='mode_init163', tier=tier, mode=mode,
                           requested_spec_mode=tel['requested_spec_mode'],
                           resolved_spec_mode=tel['resolved_spec_mode'],
                           raw_post_dflash_headroom_gib=round(float(tel['raw_post_dflash_headroom_gib']), 4),
                           lookup_enabled=bool(tel['lookup_enabled']),
                           dflash_loaded=bool(tel['dflash_loaded'])))
        for pname, text in prompts:
            ids = base[pname]['ids']; want = base[pname]['gen']
            sess.reset_state(); sess.prefill_cached(ids, sample=False)
            gen = []
            while len(gen) < 64:
                em, _rec = sess.step_greedy()
                gen.extend(int(x) for x in em)
            gen = gen[:64]
            m = sum(int(a == b) for a, b in zip(want, gen))
            total += 64; matches += m
            ok = bool(want == gen)
            all_pass = all_pass and ok
            C.append(out, dict(kind='parity_mode163', tier=tier, mode=mode,
                               prompt=pname, matches=m, total=64,
                               status='PASS' if ok else 'FAIL'))
        try:
            if mode == 'dflash':
                # leave DFlash object unreferenced only after all dflash parity
                pass
        finally:
            # drop session; DFlash graph-pool churn avoided by not creating another
            # dflash-reloading session in this process.
            try: sess.lookup = None; sess.eng = None; sess._dflash_factory = None
            except Exception: pass
            del sess; gc.collect()
            try: torch.cuda.empty_cache()
            except Exception: pass
    summ = dict(kind='parity_summary163', tier=tier, matches=int(matches),
                total=int(total), pass_=bool(all_pass and matches == total and total >= 384),
                auto_resolved=res_auto,
                auto_raw_headroom_gib=round(float(auto_tel['raw_post_dflash_headroom_gib']), 4),
                graph_eager_maxdiff=gve['max_abs_diff'],
                graph_vs_eager_equal=gve['exact_equal'])
    C.append(out, summ)
    print('PARITY163', tier, json.dumps(summ, sort_keys=True), flush=True)
    try: eng.close()
    except Exception: pass
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.50,2.80,3.00')
    ap.add_argument('--out', default=str(C.RES / 'step1_parity163.jsonl'))
    a = ap.parse_args()
    out = Path(a.out)
    for t in [x.strip() for x in a.tiers.split(',') if x.strip()]:
        # fresh process per tier is handled by caller; within one call loop cleanly
        run_tier(t, out)
    rows = C.rows(out)
    sums = [r for r in rows if r.get('kind') == 'parity_summary163']
    ok = bool(sums) and all(r.get('pass_') for r in sums)
    print('PARITY163_ALL', 'PASS' if ok else 'FAIL', len(sums), flush=True)
    if not ok: raise SystemExit(1)


if __name__ == '__main__':
    main()
