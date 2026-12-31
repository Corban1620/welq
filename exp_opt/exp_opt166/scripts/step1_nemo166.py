"""exp166 NemoChonk fresh tier gate: parity, graph-vs-eager, K0 core, auto matched bench, dflash smoke."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
for _k, _v in (('WELQ_DFLASH_RESERVE', '0'),
               ('WELQ_PF_RECENCY_MAX', '0'),
               ('WELQ_VERIFY_MS', '2,4,8'), ('WELQ_DFLASH_BASE_DRAFT', '1'),
               ('WELQ_DFLASH_NSTRONG_MIN', '3'), ('WELQ_DFLASH_ADAPT', '0'),
               ('WELQ_DFLASH_LAZY', '1'), ('WELQ_DFLASH_PROBATION', '4'),
               ('WELQ_DFLASH_LAZY_SHORT', '64'), ('WELQ_DFLASH_FUZZY', '1'),
               ('WELQ_ATTN_SPLITS', '8'), ('WELQ_PF_BATCH_RATIO', '0.8'),
               ('WELQ_PF_DENSE8_PAIR', '0'), ('WELQ_VER_GRIDN', '8'),
               ('WELQ_DYN_T1_MAX_PROMPT', '512')):
    os.environ.setdefault(_k, _v)
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import torch
import common166 as C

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
# T=1 canonical + three fixed seeds for median T=1 gate
T1_CONDS = [('seed42', 42), ('seed43', 43), ('seed44', 44), ('canonical', None)]


def _seed(cond, di):
    if cond == 'canonical':
        return 158000 + di * 37
    return {'seed42': 42, 'seed43': 43, 'seed44': 44}[cond]


@torch.no_grad()
def _k0_run(eng, tok, text, cond, di, max_tokens=128):
    from welq.engine.nemochonk_dflash_spec import _filtered_probs_row
    seed = _seed(cond, di)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
    eng.reset_state(); torch.cuda.reset_peak_memory_stats()
    logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
    p = _filtered_probs_row(logits.detach(), 1.0, 1.0, 0, 0.005)
    cur = int(torch.multinomial(p, 1, generator=gen).item())
    out = []
    for _ in range(4):
        out.append(cur); eng.step(cur, use_graph=True)
        p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(max_tokens):
        out.append(cur); eng.step(cur, use_graph=True)
        p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    return max_tokens / max(wall, 1e-9), out[-max_tokens:], ids


@torch.no_grad()
def _session_run(sess, eng, tok, text, cond, di, max_tokens=128):
    seed = _seed(cond, di)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    sess.reset_state(); torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
    sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                        min_p=0.005, generator=gen)
    out = []
    for _ in range(4):
        em, _r = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                   min_p=0.005, generator=gen)
        out.extend(int(x) for x in em)
    emitted = 0; t0 = time.perf_counter()
    while emitted < max_tokens:
        em, rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                    min_p=0.005, generator=gen, max_new=max_tokens - emitted)
        out.extend(int(x) for x in em); emitted += len(em)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    return max_tokens / max(wall, 1e-9), out[:max_tokens]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.50', '2.80', '3.00', 'v146'])
    ap.add_argument('--out', default=str(C.RES / 'step1_nemo166.jsonl'))
    ap.add_argument('--full-bench', action='store_true')
    ap.add_argument('--stage', choices=['all', 'core', 'spec'], default='spec')
    a = ap.parse_args(); tier = a.tier; out = Path(a.out)
    if a.stage in ('core', 'all'):
        os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '7.30'
        os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.58'
    else:
        os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
        os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
        os.environ.setdefault('WELQ_DYN_T1_SAFETY_MB', '64')
    from transformers import AutoTokenizer
    ckpt = C.FROZEN146 if tier == 'v146' else C.NEMO_CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    t0 = time.time()
    eng = NemoChonkEngine(ckpt, max_ctx=8448, kv_dtype='bf16', verbose=False,
                          offload='hybrid' if tier == 'v146' else 'tiered',
                          vram_budget_gb=14.0, ram_budget_gb=32.0)
    load_s = time.time() - t0
    eng.capture_graph(); eng.reset_state()
    print(f'[nemo166:{tier}] loaded {load_s:.1f}s', flush=True)
    # core K0 regression spot-check (128/2K/8K) and v146 128/8K
    base_text = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                 'records every token latency across the long formatted prompt stream. ')
    base_ids = [int(x) for x in tok(base_text, add_special_tokens=False)['input_ids']]
    while len(base_ids) < 8192:
        base_ids = base_ids + base_ids
    base_ids = base_ids[:8192]
    if tier == 'v146':
        for ctx in (128, 8192):
            ids = base_ids[:ctx]
            eng.reset_state(); torch.cuda.reset_peak_memory_stats()
            tpre = time.perf_counter()
            logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
            torch.cuda.synchronize(); pre_s = time.perf_counter() - tpre
            cur = int(logits.argmax().item())
            for _ in range(8):
                eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
            torch.cuda.synchronize(); st = time.perf_counter(); gen = []
            for _ in range(128):
                gen.append(cur); eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
            torch.cuda.synchronize(); wall = time.perf_counter() - st
            rec = dict(kind='nemo_core166', tier=tier, ctx=ctx, tok_s=round(128 / max(wall, 1e-9), 2),
                       prefill_tok_s=round(ctx / max(pre_s, 1e-9), 1),
                       peak_reserved_gib=eng.vram_gib()['peak_reserved'])
            C.append(out, rec); print('[nemo166] v146 K0', rec, flush=True)
        try: eng.close()
        except Exception: pass
        return
    # full tier gate
    if not a.full_bench:
        # Core K0 regression first on the fresh engine, before speculative graph pools exist.
        core = {}
        for ctx in ((128, 2048, 8192) if a.stage != 'spec' else ()):
            ids = base_ids[:ctx]
            eng.reset_state(); torch.cuda.reset_peak_memory_stats()
            tpre = time.perf_counter(); logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
            torch.cuda.synchronize(); pre_s = time.perf_counter() - tpre
            cur = int(logits.argmax().item())
            for _ in range(8):
                eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
            torch.cuda.synchronize(); st = time.perf_counter(); gen = []
            for _ in range(128):
                gen.append(cur); eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
            torch.cuda.synchronize(); wall = time.perf_counter() - st
            vr = eng.vram_gib(); stt = eng.offload_stats()
            rec = dict(kind='nemo_core166', tier=tier, ctx=ctx, tok_s=round(128 / max(wall, 1e-9), 2),
                       prefill_tok_s=round(ctx / max(pre_s, 1e-9), 1),
                       peak_reserved_gib=float(vr['peak_reserved']),
                       rss_gib=float(stt.get('rss_gib') or 0.0),
                       t3_zero=bool(not getattr(eng, '_tier_has_t3', False)))
            core[ctx] = rec; C.append(out, rec); print('[nemo166] core', rec, flush=True)
        # fresh 2K prefill measurement (matches exp163 step3 protocol)
        rec2 = None
        if a.stage in ('core', 'all'):
            ids2 = base_ids[:2048]
            eng.reset_state(); torch.cuda.synchronize()
            tpre = time.perf_counter(); logits2, _ = eng.prefill_layer_major(ids2, capture_taps=False)
            torch.cuda.synchronize(); pre2_s = time.perf_counter() - tpre
            vr2 = eng.vram_gib(); stt2 = eng.offload_stats()
            rec2 = dict(kind='nemo_prefill2k166', tier=tier, tokens=2048,
                        tok_s=round(2048.0 / max(pre2_s, 1e-9), 2),
                        wall_s=round(pre2_s, 4), peak_reserved_gib=float(vr2['peak_reserved']),
                        rss_gib=float(stt2.get('rss_gib') or 0.0),
                        t3_zero=bool(not getattr(eng, '_tier_has_t3', False)), stage=a.stage)
            C.append(out, rec2); print('[nemo166] prefill2k', rec2, flush=True)
        try: eng._drop_dynamic_t1()
        except Exception: pass
        gc.collect(); torch.cuda.empty_cache()
        if a.stage == 'core':
            try: eng.close()
            except Exception: pass
            return
        C.append(out, dict(kind='nemo_load166', tier=tier, load_s=round(load_s, 2)))
        # parity + graph-vs-eager (same code structure as exp163)
        prompts = [('capital', 'The capital of France is'), ('code', CODE_EDIT_REPEAT)]
        # graph vs eager 64 logits
        test_ids = [int(x) for x in tok('The quick brown fox jumps over the lazy dog.', add_special_tokens=False)['input_ids']][:16]
        def gv(use_graph):
            eng.reset_state(); logits, _ = eng.prefill_layer_major(test_ids, capture_taps=False)
            cur = int(logits.argmax().item()); outs = []
            for _ in range(64):
                eng.step(cur, use_graph=use_graph); lg = eng.logits.detach().float().clone(); outs.append(lg); cur = int(lg.argmax().item())
            return torch.stack(outs, 0)
        e = gv(False); g = gv(True)
        md = float((e - g).abs().max().item()); eq = bool(torch.equal(e, g))
        del e, g; torch.cuda.empty_cache()
        C.append(out, dict(kind='nemo_gve166', tier=tier, max_abs_diff=md, exact_equal=eq, tokens=64))
        # baseline greedy K0 64 tokens
        base = {}
        for pname, text in prompts:
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            base[pname] = (ids, eng.generate_greedy(ids, n_tokens=64, use_graph=False))
        from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
        from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
        auto_probe = NemoChonkDFlashSession(
            eng, None, max_draft=7, lookup=True, verbose=False,
            dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False),
            spec_mode='auto')
        atel = auto_probe.spec_telemetry()
        C.append(out, dict(kind='nemo_auto166', tier=tier,
                           requested_spec_mode=atel['requested_spec_mode'],
                           resolved_spec_mode=atel['resolved_spec_mode'],
                           raw_post_dflash_headroom_gib=round(float(atel['raw_post_dflash_headroom_gib']), 4),
                           lookup_enabled=bool(atel['lookup_enabled']),
                           dflash_loaded=bool(atel['dflash_loaded'])))
        auto_res = auto_probe.spec_mode
        try: auto_probe._dflash_factory = None
        except Exception: pass
        del auto_probe; gc.collect()
        modes = [('lookup', None),
                 ('dflash', lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False)),
                 ('auto', lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False))]
        total = matches = 0; all_pass = True
        for mode, factory in modes:
            sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                          dflash_factory=factory, spec_mode=mode)
            for pname, text in prompts:
                ids, want = base[pname]
                sess.reset_state(); sess.prefill_cached(ids, sample=False)
                gen = []
                while len(gen) < 64:
                    em, _r = sess.step_greedy(); gen.extend(int(x) for x in em)
                gen = gen[:64]
                m = sum(int(a == b) for a, b in zip(want, gen))
                total += 64; matches += m; ok = bool(want == gen); all_pass = all_pass and ok
                C.append(out, dict(kind='nemo_parity166', tier=tier, mode=mode,
                                   prompt=pname, matches=m, total=64,
                                   status='PASS' if ok else 'FAIL'))
            try: sess.lookup = None; sess.eng = None; sess._dflash_factory = None
            except Exception: pass
            del sess; gc.collect(); torch.cuda.empty_cache()
        C.append(out, dict(kind='nemo_parity_summary166', tier=tier, matches=int(matches),
                           total=int(total), pass_=bool(all_pass and matches == total and total == 384),
                           auto_resolved=auto_res, auto_raw_headroom_gib=round(float(atel['raw_post_dflash_headroom_gib']), 4),
                           graph_eager_maxdiff=md, graph_vs_eager_equal=eq))
        # matched 5-domain T1 auto vs K0 (canonical + 3 seeds)
        bench = {}
        auto_sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                           dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False),
                                           spec_mode='auto')
        for di, (dom, text) in enumerate(PROMPTS):
            for cond, _seedv in T1_CONDS:
                k_tps, k_out, _ = _k0_run(eng, tok, text, cond, di)
                a_tps, a_out = _session_run(auto_sess, eng, tok, text, cond, di)
                vr = eng.vram_gib(); stt = eng.offload_stats(); tel = auto_sess.spec_telemetry()
                C.append(out, dict(kind='nemo_bench166', tier=tier, domain=dom, condition=cond,
                                   spec_mode='k0', tok_s_req=round(k_tps, 2),
                                   peak_reserved_gib=float(vr['peak_reserved']),
                                   rss_gib=float(stt.get('rss_gib') or 0.0),
                                   t3_zero=bool(not getattr(eng, '_tier_has_t3', False))))
                C.append(out, dict(kind='nemo_bench166', tier=tier, domain=dom, condition=cond,
                                   spec_mode='auto', tok_s_req=round(a_tps, 2),
                                   peak_reserved_gib=float(vr['peak_reserved']),
                                   rss_gib=float(stt.get('rss_gib') or 0.0),
                                   t3_zero=bool(not getattr(eng, '_tier_has_t3', False)),
                                   requested_spec_mode=tel['requested_spec_mode'],
                                   resolved_spec_mode=tel['resolved_spec_mode'],
                                   raw_post_dflash_headroom_gib=round(float(tel['raw_post_dflash_headroom_gib']), 4),
                                   lookup_enabled=bool(tel['lookup_enabled']),
                                   dflash_loaded=bool(tel['dflash_loaded'])))
            print(f'[nemo166:{tier}] bench {dom} done', flush=True)
        # explicit 3.00 dflash canonical Code-Edit smoke
        if tier == '3.00':
            df = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                        dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False),
                                        spec_mode='dflash')
            tps, out_df = _session_run(df, eng, tok, CODE_EDIT_REPEAT, 'canonical', 1)
            tel = df.spec_telemetry(); vr = eng.vram_gib()
            C.append(out, dict(kind='nemo_dflash300_166', tier=tier,
                               condition='canonical', domain='Code-Edit', tok_s_req=round(tps, 2),
                               peak_reserved_gib=float(vr['peak_reserved']),
                               t3_zero=bool(not getattr(eng, '_tier_has_t3', False)),
                               requested_spec_mode=tel['requested_spec_mode'],
                               resolved_spec_mode=tel['resolved_spec_mode'],
                               lookup_enabled=bool(tel['lookup_enabled']),
                               dflash_loaded=bool(tel['dflash_loaded']),
                               copy_prefix=('def load_config' in tok.decode(out_df, skip_special_tokens=False))))
        C.append(out, dict(kind='nemo_summary166', tier=tier,
                           core=core, parity_pass=bool(all_pass and matches == total == 384),
                           load_s=round(load_s, 2)))
        try: eng.close()
        except Exception: pass
        print(f'[nemo166:{tier}] DONE', flush=True)
        return
    # --full-bench path not used: all checks are in default path


if __name__ == '__main__':
    main()
