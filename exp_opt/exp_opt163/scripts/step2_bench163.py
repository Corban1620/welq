"""exp163 v1.0 benchmark: K0 vs dflash vs lookup vs auto across T=0/T=1 seeds (raw-headroom auto)."""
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
PROMPTS = [
    ('Coding', 'Write a concise Python function to merge two sorted lists and include two example calls.'),
    ('Code-Edit', CODE_EDIT_REPEAT),
    ('Tools/JSON', 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.'),
    ('Math', 'Compute 17 * 23 step by step and explain each arithmetic step concisely.'),
    ('Chat/Prose', 'Explain in two short paragraphs why the sky is blue and why sunsets are red.'),
]
CONDS = [('greedy', 0, 0.0), ('seed42', 42, 1.0), ('seed43', 43, 1.0),
         ('seed44', 44, 1.0), ('canonical', None, 1.0)]


def _seed_for(cond, di):
    for name, seed, temp in CONDS:
        if name == cond:
            return (158000 + di * 37) if seed is None else int(seed), temp
    raise ValueError(cond)


def _metrics(eng, tier, spec_mode, resolved, cond, domain, tok_s, emitted, tau, mh,
             copy_prefix, peak_reset=True, extra=None):
    vr = eng.vram_gib(); st = eng.offload_stats()
    dyn = float(getattr(eng, '_dyn_t1_bytes', 0) or 0) / 2**30
    rec = dict(kind='bench_spec163', tier=tier, spec_mode=spec_mode,
               resolved_mode=resolved, condition=cond, domain=domain,
               tok_s_req=round(float(tok_s), 2), emitted=int(emitted),
               tau=round(float(tau), 4), M_hist=mh,
               dyn_t1_gib=round(dyn, 4),
               peak_reserved_gib=round(float(vr.get('peak_reserved', 0.0)), 4),
               peak_alloc_gib=round(float(vr.get('peak_alloc', 0.0)), 4),
               rss_gib=round(float(st.get('rss_gib') or 0.0), 3),
               t3_zero=not bool(getattr(eng, '_tier_has_t3', False)),
               requested_spec_mode=None, resolved_spec_mode=resolved,
               raw_post_dflash_headroom_gib=None,
               lookup_enabled=False, dflash_loaded=False,
               copy_prefix=bool(copy_prefix))
    if extra:
        rec.update(extra)
    C.append(OUT, rec)
    return rec


@torch.no_grad()
def run_target_k0(eng, tok, tier, dom, text, di, cond):
    from welq.engine.nemochonk_dflash_spec import _filtered_probs_row
    seed, temp = _seed_for(cond, di)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    gen = None
    if temp > 0:
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
    eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
    if temp <= 0:
        cur = int(logits.argmax().item())
    else:
        p = _filtered_probs_row(logits.detach(), temp, 1.0, 0, 0.005)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
    out = []
    for _ in range(4):
        out.append(cur)
        eng.step(cur, use_graph=True)
        if temp <= 0:
            cur = eng.get_argmax()
        else:
            p = _filtered_probs_row(eng.logits.detach(), temp, 1.0, 0, 0.005)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
    torch.cuda.synchronize(); t0 = time.perf_counter()
    n = 128
    for _ in range(n):
        out.append(cur)
        eng.step(cur, use_graph=True)
        if temp <= 0:
            cur = eng.get_argmax()
        else:
            p = _filtered_probs_row(eng.logits.detach(), temp, 1.0, 0, 0.005)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    txt = tok.decode(out[-n:], skip_special_tokens=False)
    return _metrics(eng, tier, 'k0', 'k0', cond, dom, n / max(wall, 1e-9), n, 1.0,
                    {'1': n}, ('def load_config' in txt),
                    extra=dict(requested_spec_mode='off', resolved_spec_mode='off',
                               raw_post_dflash_headroom_gib=None, lookup_enabled=False,
                               dflash_loaded=False))


@torch.no_grad()
def run_session(sess, eng, tok, tier, spec_mode, dom, text, di, cond):
    seed, temp = _seed_for(cond, di)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    sess.reset_state()
    torch.cuda.reset_peak_memory_stats()
    emitted = 0; out = []
    if temp <= 0:
        sess.prefill_cached(ids, sample=False)
        for _ in range(4):
            em, _r = sess.step_greedy(); out.extend(int(x) for x in em)
        s0 = len(sess.stats); t0 = time.perf_counter()
        while emitted < 128:
            em, rec = sess.step_greedy()
            out.extend(int(x) for x in em); emitted += len(em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    else:
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            min_p=0.005, generator=gen)
        for _ in range(4):
            em, _r = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                       min_p=0.005, generator=gen)
            out.extend(int(x) for x in em)
        s0 = len(sess.stats); t0 = time.perf_counter()
        while emitted < 128:
            em, rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                        min_p=0.005, generator=gen, max_new=128 - emitted)
            out.extend(int(x) for x in em); emitted += len(em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    mh = {}
    for r in sts:
        k = str(r.get('M')); mh[k] = mh.get(k, 0) + 1
    txt = tok.decode(out[:128], skip_special_tokens=False)
    tel = sess.spec_telemetry()
    return _metrics(eng, tier, spec_mode, tel['resolved_spec_mode'], cond, dom,
                    128 / max(wall, 1e-9), emitted, emitted / max(1, len(sts)),
                    mh, ('def load_config' in txt),
                    extra=dict(requested_spec_mode=tel['requested_spec_mode'],
                               resolved_spec_mode=tel['resolved_spec_mode'],
                               raw_post_dflash_headroom_gib=round(float(tel['raw_post_dflash_headroom_gib']), 4),
                               lookup_enabled=bool(tel['lookup_enabled']),
                               dflash_loaded=bool(tel['dflash_loaded']),
                               spec_mode_requested=tel['requested_spec_mode']))


@torch.no_grad()
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=list(C.TIERS))
    ap.add_argument('--out', default=str(C.RES / 'step2_bench_spec163.jsonl'))
    a = ap.parse_args(); tier = a.tier; OUT = Path(a.out)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = C.CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    print(f'[bench_spec163:{tier}] loaded vram={eng.vram_gib()}', flush=True)
    # 1) target K=0 baseline rows
    for di, (dom, text) in enumerate(PROMPTS):
        for cond, _seed, _temp in CONDS:
            run_target_k0(eng, tok, tier, dom, text, di, cond)
        print(f'[bench_spec163:{tier}] k0 {dom} done', flush=True)
    # 2) auto resolution probe (does not load DFlash yet)
    eng.reset_state()
    auto_sess = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False),
        spec_mode='auto')
    auto_resolved = auto_sess.spec_mode
    atel = auto_sess.spec_telemetry()
    C.append(OUT, dict(kind='bench_auto_resolution163', tier=tier,
                       requested_spec_mode='auto', resolved_spec_mode=auto_resolved,
                       raw_post_dflash_headroom_gib=round(float(atel['raw_post_dflash_headroom_gib']), 4),
                       threshold_gib=float(os.environ.get('WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB', '1.0') or 1.0),
                       lookup_enabled=bool(atel['lookup_enabled']),
                       dflash_loaded=bool(atel['dflash_loaded']),
                       model_mean_expert_bpw=round(float(auto_sess.model_mean_expert_bpw), 4)))
    print(f'[bench_spec163:{tier}] auto resolved={auto_resolved} raw_headroom={atel["raw_post_dflash_headroom_gib"]:.4f}', flush=True)

    def run_condition_rows(sess, label):
        # Avoid DFlash lazy lifecycle: lookup session has no factory; auto and
        # dflash sessions are constructed with the proper requested mode.
        _ = getattr(sess, 'requested_spec_mode', label)
        for di, (dom, text) in enumerate(PROMPTS):
            for cond, _seed, _temp in CONDS:
                run_session(sess, eng, tok, tier, label, dom, text, di, cond)
            print(f'[bench_spec163:{tier}] {label} {dom} done', flush=True)

    # 3) lookup session always measured
    lookup_factory = None
    lookup_sess = NemoChonkDFlashSession(
        eng, None, max_draft=7, lookup=True, verbose=False,
        dflash_factory=lookup_factory, spec_mode='lookup')
    run_condition_rows(lookup_sess, 'lookup')
    try: lookup_sess.lookup = None; lookup_sess.eng = None
    except Exception: pass
    del lookup_sess; gc.collect(); torch.cuda.empty_cache()

    # 4) dflash and auto rows, sharing one DFlash-loaded session when auto resolves dflash
    if auto_resolved == 'dflash':
        run_condition_rows(auto_sess, 'auto')
        run_condition_rows(auto_sess, 'dflash')
        try: auto_sess.lookup = None; auto_sess.eng = None; auto_sess._dflash_factory = None
        except Exception: pass
        del auto_sess; gc.collect(); torch.cuda.empty_cache()
    else:
        # auto resolves lookup: run auto rows on the already-resolved auto session
        # (no DFlash weights loaded), then measure the dflash mode separately.
        run_condition_rows(auto_sess, 'auto')
        try: auto_sess.lookup = None; auto_sess.eng = None; auto_sess._dflash_factory = None
        except Exception: pass
        del auto_sess; gc.collect(); torch.cuda.empty_cache()
        df_sess = NemoChonkDFlashSession(
            eng, None, max_draft=7, lookup=True, verbose=False,
            dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False),
            spec_mode='dflash')
        run_condition_rows(df_sess, 'dflash')
        try: df_sess.lookup = None; df_sess.eng = None; df_sess._dflash_factory = None
        except Exception: pass
        del df_sess; gc.collect(); torch.cuda.empty_cache()
    try: eng.close()
    except Exception: pass
    print(f'[bench_spec163:{tier}] DONE', flush=True)


if __name__ == '__main__':
    main()
