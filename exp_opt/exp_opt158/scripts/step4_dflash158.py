"""exp158 Step 4: DFlash-2 INT8 + Lookup greedy lossless parity and T=1.0 min_p=0.005 speed."""
from __future__ import annotations
import os, sys, json, time, argparse, gc, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ.setdefault('WELQ_DFLASH_RESERVE', '0')
os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
# exp158 final tuned DFlash engine defaults: 4-round warmup probation that
# switches long Lookup-copy prompts to a DFlash-free large dynamic T1 slab,
# edit-tolerant fuzzy lookup, M=2 base / M=8 strong burst, base widths prewarmed.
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
if os.environ.get('WELQ_OFFLOAD_MODE', 'hybrid') == 'disk':
    os.environ.setdefault('WELQ_NEMO_MIN_ADMIT', '0')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import torch
import common158 as C

CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')
# Canonical Code-Edit task: verbatim file edit whose copied lines exercise the
# strong-suffix Lookup NSTRONG path and the M=8 burst rule.  The short refactor
# prompt is retained as an extra domain for reporting.
REFACTOR_PROMPT = "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]"
PROMPTS = {
    'Coding': 'Write a concise Python function to merge two sorted lists and include two example calls.',
    'Code-Edit': CODE_EDIT_REPEAT,
    'Tools/JSON': 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.',
    'Math': 'Compute 17 * 23 step by step and explain each arithmetic step concisely.',
    'Chat/Prose': 'Explain in two short paragraphs why the sky is blue and why sunsets are red.',
}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--parity-tokens', type=int, default=64)
    ap.add_argument('--max-ctx', type=int, default=4096)
    ap.add_argument('--parts', default='parity,speed')
    ap.add_argument('--ram-budget-gb', type=float, default=float(os.environ.get('WELQ_RAM_BUDGET_GB','32.0')))
    args = ap.parse_args()
    tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / 'step4_dflash158.jsonl'
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    t_load = time.time()
    eng = NemoChonkEngine(ckpt, max_ctx=args.max_ctx, kv_dtype='bf16', verbose=False,
                          offload=os.environ.get('WELQ_OFFLOAD_MODE','tiered'), vram_budget_gb=14.0,
                              ram_budget_gb=args.ram_budget_gb,
                              offload_experts=os.environ.get('WELQ_OFFLOAD_EXPERTS'))
    eng.capture_graph(); eng.reset_state()
    load_s = time.time() - t_load
    if os.environ.get('WELQ_DFLASH_LAZY', '1') == '1':
        sess = NemoChonkDFlashSession(
            eng, None, max_draft=7, lookup=True, verbose=False,
            dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False))
    else:
        _df = NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False)
        sess = NemoChonkDFlashSession(eng, _df, max_draft=7, lookup=True, verbose=False)
    print(f'[dflash158:{tier}] engine+dflash loaded {load_s:.1f}s vram={eng.vram_gib()}', flush=True)
    parts = args.parts.split(',')
    if 'parity' in parts:
        # two prompts x 64 greedy tokens = 128 checks
        prompts = [('capital', 'The capital of France is'), ('code', CODE_EDIT_REPEAT)]
        total = 0; matches = 0
        for pname, text in prompts:
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            if len(ids) > args.max_ctx - args.n - 64:
                ids = ids[-(args.max_ctx - args.n - 64):]
            eng.reset_state()
            base = eng.generate_greedy(ids, n_tokens=args.parity_tokens, use_graph=False)
            sess.reset_state()
            sess.prefill_cached(ids, sample=False)
            gen = []
            t0 = time.time()
            while len(gen) < args.parity_tokens:
                em, rec = sess.step_greedy()
                gen.extend(em)
            gen = gen[:args.parity_tokens]
            m = sum(int(a == b) for a, b in zip(base, gen))
            total += len(base); matches += m
            rec = dict(kind='dflash_parity158', tier=tier, prompt_name=pname,
                       prompt_tokens=len(ids), n=args.parity_tokens, matches=m,
                       total=len(base), exact=bool(base == gen),
                       baseline=base, spec=gen, wall_s=round(time.time() - t0, 2),
                       status='PASS' if base == gen else 'FAIL')
            C.append(out, rec)
            print(f'[dflash158:{tier}] parity {pname} {m}/{len(base)} exact={base == gen} wall={rec["wall_s"]}', flush=True)
        mh = {}
        for rr in sess.stats:
            mh[str(rr.get('M'))] = mh.get(str(rr.get('M')), 0) + 1
        summ = dict(kind='dflash_parity_summary158', tier=tier, matches=int(matches),
                    total=int(total), pass_=bool(matches == total and total >= 128),
                    prompts=len(prompts), M_hist=mh,
                    status='PASS' if matches == total else 'FAIL')
        C.append(out, summ)
        print('DFLASH PARITY158', tier, json.dumps(summ, sort_keys=True), flush=True)
    if 'speed' in parts:
        # T=1.0, min_p=0.005 on 5 domains + repeated-code Code-Edit prompt
        speed_prompts = dict(PROMPTS)
        speed_prompts['Code-Refactor'] = REFACTOR_PROMPT
        rows = []
        for di, (dom, text) in enumerate(speed_prompts.items()):
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            if len(ids) > args.max_ctx - args.n - 64:
                ids = ids[-(args.max_ctx - args.n - 64):]
            gen = torch.Generator(device=eng.dev).manual_seed(158000 + di * 37)
            sess.reset_state()
            sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                min_p=0.005, generator=gen)
            # warmup 4 rounds (deterministically primes both M=4 and M=8 verify graphs
            # even if Lookup alternates draft width between rounds)
            for _ in range(4):
                em, _ = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                          min_p=0.005, generator=gen)
            s0 = len(sess.stats)
            emitted = 0; t0 = time.perf_counter()
            while emitted < args.n:
                em, _rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                             min_p=0.005, generator=gen, max_new=args.n - emitted)
                emitted += len(em)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            sts = sess.stats[s0:]; rounds = max(1, len(sts))
            mh = {}
            for x in sts:
                mh[str(x.get('M'))] = mh.get(str(x.get('M')), 0) + 1
            r = dict(kind='dflash_speed158', tier=tier, domain=dom, prompt_tokens=len(ids),
                     requested=args.n, emitted=int(emitted), rounds=len(sts),
                     tau=round(emitted / rounds, 4), wall_s=round(wall, 4),
                     tok_s_emit=round(emitted / wall, 2), tok_s_req=round(args.n / wall, 2),
                     draft_ms=round(statistics.mean(x['draft_ms'] for x in sts), 3),
                     verify_ms=round(statistics.mean(x['verify_ms'] for x in sts), 3),
                     M_hist=mh,
                     peak_reserved_gib=eng.vram_gib()['peak_reserved'],
                     rss_gib=eng.offload_stats().get('rss_gib'))
            C.append(out, r); rows.append(r)
            print(f'[dflash158:{tier}] speed {dom} req {r["tok_s_req"]} emit {r["tok_s_emit"]} tau {r["tau"]} '
                  f'draft {r["draft_ms"]}ms verify {r["verify_ms"]}ms', flush=True)
        # aggregates
        def agg(sub, label):
            mh = {}
            for x in sub:
                for k, v in (x.get('M_hist') or {}).items(): mh[k] = mh.get(k, 0) + int(v)
            return dict(kind='dflash_speed_agg158', tier=tier, domain=label,
                        tok_s_req=round(statistics.mean(x['tok_s_req'] for x in sub), 2),
                        tok_s_emit=round(statistics.mean(x['tok_s_emit'] for x in sub), 2),
                        tau=round(statistics.mean(x['tau'] for x in sub), 4),
                        draft_ms=round(statistics.mean(x['draft_ms'] for x in sub), 3),
                        verify_ms=round(statistics.mean(x['verify_ms'] for x in sub), 3),
                        M_hist=mh)
        for label, sub in (
                ('Overall', rows[:5]),
                ('Overall-all', rows),
                ('Coding', [r for r in rows if r['domain'] == 'Coding']),
                ('Tools', [r for r in rows if r['domain'] == 'Tools/JSON']),
                ('Code-Edit', [r for r in rows if r['domain'] == 'Code-Edit']),
                ('Code-Refactor', [r for r in rows if r['domain'] == 'Code-Refactor'])):
            if sub:
                a = agg(sub, label); C.append(out, a)
                print('[dflash158] AGG', tier, a['domain'], a['tok_s_req'], a['tok_s_emit'], flush=True)
    try: eng.close()
    except Exception: pass


if __name__ == '__main__':
    main()
