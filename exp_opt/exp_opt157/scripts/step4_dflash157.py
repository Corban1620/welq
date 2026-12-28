"""exp157 Step 4: DFlash-2 INT8 + Lookup greedy lossless parity and T=1.0 min_p=0.005 speed."""
from __future__ import annotations
import os, sys, json, time, argparse, gc, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
if os.environ.get('WELQ_OFFLOAD_MODE', 'hybrid') == 'disk':
    os.environ.setdefault('WELQ_NEMO_MIN_ADMIT', '0')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import torch
import common157 as C

PROMPTS = {
    'Coding': 'Write a concise Python function to merge two sorted lists and include two example calls.',
    'Code-Edit': "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]",
    'Tools/JSON': 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.',
    'Math': 'Compute 17 * 23 step by step and explain each arithmetic step concisely.',
    'Chat/Prose': 'Explain in two short paragraphs why the sky is blue and why sunsets are red.',
}
CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--parity-tokens', type=int, default=64)
    ap.add_argument('--max-ctx', type=int, default=4096)
    ap.add_argument('--parts', default='parity,speed')
    args = ap.parse_args()
    tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / 'step4_dflash157.jsonl'
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    t_load = time.time()
    eng = NemoChonkEngine(ckpt, max_ctx=args.max_ctx, kv_dtype='bf16', verbose=False,
                          offload=os.environ.get('WELQ_OFFLOAD_MODE','hybrid'), vram_budget_gb=14.0,
                              offload_experts=os.environ.get('WELQ_OFFLOAD_EXPERTS'))
    eng.capture_graph(); eng.reset_state()
    load_s = time.time() - t_load
    dflash = NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False)
    sess = NemoChonkDFlashSession(eng, dflash, max_draft=7, lookup=True, verbose=False)
    print(f'[dflash157:{tier}] engine+dflash loaded {load_s:.1f}s vram={eng.vram_gib()}', flush=True)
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
            rec = dict(kind='dflash_parity157', tier=tier, prompt_name=pname,
                       prompt_tokens=len(ids), n=args.parity_tokens, matches=m,
                       total=len(base), exact=bool(base == gen),
                       baseline=base, spec=gen, wall_s=round(time.time() - t0, 2),
                       status='PASS' if base == gen else 'FAIL')
            C.append(out, rec)
            print(f'[dflash157:{tier}] parity {pname} {m}/{len(base)} exact={base == gen} wall={rec["wall_s"]}', flush=True)
        summ = dict(kind='dflash_parity_summary157', tier=tier, matches=int(matches),
                    total=int(total), pass_=bool(matches == total and total >= 128),
                    prompts=len(prompts), status='PASS' if matches == total else 'FAIL')
        C.append(out, summ)
        print('DFLASH PARITY157', tier, json.dumps(summ, sort_keys=True), flush=True)
    if 'speed' in parts:
        # T=1.0, min_p=0.005 on 5 domains + repeated-code Code-Edit prompt
        speed_prompts = dict(PROMPTS)
        speed_prompts['Code-Edit-Edit'] = CODE_EDIT_REPEAT
        rows = []
        for di, (dom, text) in enumerate(speed_prompts.items()):
            ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
            if len(ids) > args.max_ctx - args.n - 64:
                ids = ids[-(args.max_ctx - args.n - 64):]
            gen = torch.Generator(device=eng.dev).manual_seed(157000 + di * 37)
            sess.reset_state()
            sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                min_p=0.005, generator=gen)
            # warmup 2 rounds
            for _ in range(2):
                em, _ = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                          min_p=0.005, generator=gen)
            s0 = len(sess.stats)
            emitted = 0; t0 = time.perf_counter()
            while emitted < args.n:
                em, _rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0,
                                             min_p=0.005, generator=gen)
                emitted += len(em)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            sts = sess.stats[s0:]; rounds = max(1, len(sts))
            r = dict(kind='dflash_speed157', tier=tier, domain=dom, prompt_tokens=len(ids),
                     requested=args.n, emitted=int(emitted), rounds=len(sts),
                     tau=round(emitted / rounds, 4), wall_s=round(wall, 4),
                     tok_s_emit=round(emitted / wall, 2), tok_s_req=round(args.n / wall, 2),
                     draft_ms=round(statistics.mean(x['draft_ms'] for x in sts), 3),
                     verify_ms=round(statistics.mean(x['verify_ms'] for x in sts), 3),
                     peak_reserved_gib=eng.vram_gib()['peak_reserved'],
                     rss_gib=eng.offload_stats().get('rss_gib'))
            C.append(out, r); rows.append(r)
            print(f'[dflash157:{tier}] speed {dom} req {r["tok_s_req"]} emit {r["tok_s_emit"]} tau {r["tau"]} '
                  f'draft {r["draft_ms"]}ms verify {r["verify_ms"]}ms', flush=True)
        # aggregates
        def agg(sub, label):
            return dict(kind='dflash_speed_agg157', tier=tier, domain=label,
                        tok_s_req=round(statistics.mean(x['tok_s_req'] for x in sub), 2),
                        tok_s_emit=round(statistics.mean(x['tok_s_emit'] for x in sub), 2),
                        tau=round(statistics.mean(x['tau'] for x in sub), 4),
                        draft_ms=round(statistics.mean(x['draft_ms'] for x in sub), 3),
                        verify_ms=round(statistics.mean(x['verify_ms'] for x in sub), 3))
        for label, sub in (
                ('Overall', rows[:5]),
                ('Overall-all', rows),
                ('Code-Edit', [r for r in rows if r['domain'] == 'Code-Edit']),
                ('Code-Edit-Edit', [r for r in rows if r['domain'] == 'Code-Edit-Edit']),
                ('Code-Edit-both', [r for r in rows if r['domain'].startswith('Code-Edit')])):
            if sub:
                a = agg(sub, label); C.append(out, a)
                print('[dflash157] AGG', tier, a['domain'], a['tok_s_req'], a['tok_s_emit'], flush=True)
    try: eng.close()
    except Exception: pass


if __name__ == '__main__':
    main()
