"""exp160 clean DFlash T=0 + T=1.0 seed sweep (no telemetry sync overhead)."""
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
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt160/scripts')]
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
PROMPTS = [
    ('Coding', 'Write a concise Python function to merge two sorted lists and include two example calls.'),
    ('Code-Edit', CODE_EDIT_REPEAT),
    ('Tools/JSON', 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.'),
    ('Math', 'Compute 17 * 23 step by step and explain each arithmetic step concisely.'),
    ('Chat/Prose', 'Explain in two short paragraphs why the sky is blue and why sunsets are red.'),
    ('Code-Refactor', "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]"),
]


@torch.no_grad()
def run_one(sess, eng, tok, tier, dom, text, seed_label, seed, temp, n):
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
    sess.reset_state()
    if temp == 0.0:
        sess.prefill_cached(ids, sample=False)
        out = []
        for _ in range(4):
            em, _ = sess.step_greedy(); out.extend(em)
        s0 = len(sess.stats); emitted = 0; t0 = time.perf_counter()
        while emitted < n:
            em, _r = sess.step_greedy(); out.extend(em); emitted += len(em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    else:
        sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            min_p=0.005, generator=gen)
        out = []
        for _ in range(4):
            em, _ = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005,
                                      generator=gen); out.extend(em)
        s0 = len(sess.stats); emitted = 0; t0 = time.perf_counter()
        while emitted < n:
            em, _r = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005,
                                       generator=gen, max_new=n - emitted)
            out.extend(em); emitted += len(em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    sts = sess.stats[s0:]; mh = {}
    for r in sts:
        k = str(r.get('M')); mh[k] = mh.get(k, 0) + 1
    txt = tok.decode(out[:n], skip_special_tokens=False)
    rec = dict(kind='dflash_seed160', tier=tier, domain=dom, seed_label=seed_label,
               seed=int(seed), temperature=float(temp), requested=int(n),
               emitted=int(emitted), rounds=len(sts), wall_s=round(wall, 4),
               tok_s_req=round(n / max(wall, 1e-9), 2),
               tok_s_emit=round(emitted / max(wall, 1e-9), 2),
               tau=round(emitted / max(1, len(sts)), 4),
               M_hist=mh,
               verify_ms=round(statistics.mean(float(r.get('verify_ms', 0.0)) for r in sts), 3),
               draft_ms=round(statistics.mean(float(r.get('draft_ms', 0.0)) for r in sts), 3),
               copy_prefix=bool(txt.startswith('```') and ('def load_config' in txt or 'load_config' in txt)),
               output_prefix150=txt[:150])
    return rec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.50,2.80,3.00')
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--max-ctx', type=int, default=4096)
    ap.add_argument('--out', default=str(C.RES / 'step4_dflash_seeds160.jsonl'))
    args = ap.parse_args()
    out = Path(args.out)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    for tier in [x.strip() for x in args.tiers.split(',') if x.strip()]:
        tok = AutoTokenizer.from_pretrained(str(C.CKPT[tier]), trust_remote_code=True)
        eng = NemoChonkEngine(C.CKPT[tier], max_ctx=args.max_ctx, kv_dtype='bf16',
                              verbose=False, offload='tiered', vram_budget_gb=14.0,
                              ram_budget_gb=32.0)
        eng.capture_graph(); eng.reset_state()
        sess = NemoChonkDFlashSession(
            eng, None, max_draft=7, lookup=True, verbose=False,
            dflash_factory=lambda: NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=False))
        print(f'[seeds160:{tier}] loaded vram={eng.vram_gib()}', flush=True)
        for di, (dom, text) in enumerate(PROMPTS):
            rec = run_one(sess, eng, tok, tier, dom, text, 'greedy', 0, 0.0, args.n)
            C.append(out, rec)
            print(f'[seeds160:{tier}] {dom} greedy {rec["tok_s_req"]} M={rec["M_hist"]}', flush=True)
            for sd in (42, 43, 44):
                rec = run_one(sess, eng, tok, tier, dom, text, f'seed{sd}', sd, 1.0, args.n)
                C.append(out, rec)
                print(f'[seeds160:{tier}] {dom} seed{sd} {rec["tok_s_req"]} M={rec["M_hist"]}', flush=True)
            csd = 158000 + di * 37
            rec = run_one(sess, eng, tok, tier, dom, text, 'canonical', csd, 1.0, args.n)
            C.append(out, rec)
            print(f'[seeds160:{tier}] {dom} canonical {rec["tok_s_req"]} M={rec["M_hist"]}', flush=True)
        try: eng.close()
        except Exception: pass
        try:
            sess.dflash = None; sess.eng = None; sess.lookup = None; sess._dflash_factory = None
        except Exception: pass
        del sess, eng; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
