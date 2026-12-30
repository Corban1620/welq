"""exp163 v1.0: 64-token exact-FP32 greedy parity for each locked exp162 tier (min cos >= 0.99999)."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import numpy as np
import torch
import common163 as C

PROMPTS = ['The capital of France is']


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.50', '2.80', '3.00', 'v146', 'all'], default='all')
    ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--ram-budget-gb', type=float, default=float(os.environ.get('WELQ_RAM_BUDGET_GB','32.0')))
    args = ap.parse_args()
    out = C.RES / 'step1_fp32_parity163.jsonl'
    if args.tier == 'all':
        # remove prior only once; each process appends its own tier summary
        pass
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tiers = list(C.TIERS) if args.tier == 'all' else [args.tier]
    for tier in tiers:
        ckpt = C.FROZEN146 if tier == 'v146' else C.CKPT[tier]
        label = 'v146' if tier == 'v146' else f'welq{tier.replace(".", "")}'
        tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
        t_load = time.time()
        eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='fp32', verbose=False,
                              offload=os.environ.get('WELQ_OFFLOAD_MODE','tiered'), vram_budget_gb=14.0,
                              ram_budget_gb=args.ram_budget_gb,
                              offload_experts=os.environ.get('WELQ_OFFLOAD_EXPERTS'))
        load_s = time.time() - t_load
        print(f'[parity163:{tier}] engine loaded {load_s:.1f}s vram={eng.vram_gib()}', flush=True)
        total = 0; matches = 0; min_cos_all = 1.0; max_err = 0.0; results = []
        for pi, prompt in enumerate(PROMPTS):
            ids = tok(prompt, add_special_tokens=False)['input_ids']
            t0 = time.time()
            gen = eng.generate_greedy(ids, n_tokens=args.tokens, use_graph=False)
            gen_wall = time.time() - t0
            print(f'[parity163:{tier}] generated {len(gen)} in {gen_wall:.1f}s', flush=True)
            full = list(ids) + list(gen)
            tlg = time.time()
            eng_logits = eng.logits_for_ids(full)
            print(f'[parity163:{tier}] engine logits {len(full)} in {time.time()-tlg:.1f}s', flush=True)
            if getattr(eng, 'offload', None) is not None:
                eng.offload.close(); eng.offload = None
            # Release tiered GPU T1 slabs + dense/expert layer weights so the FP32
            # reference re-decodes layers from safetensors within 16 GB VRAM.
            ctx = getattr(eng, '_tier_ctx', None)
            if ctx is not None:
                ctx['t1_bufs'] = []
                ctx['t2_arena'] = None
                lw = ctx.get('layer_writer')
                if lw is not None:
                    lw.t1_bufs = []
                ctx['layer_writer'] = None
            src = getattr(eng, '_source', None)
            if src is not None and hasattr(src, 't1_bufs'):
                src.t1_bufs = []; src._t1_base = []
            for lay in getattr(eng, 'layers', []):
                lay['dense'] = {}; lay['raw'] = {}; lay['exp'] = None
            eng._tier_ctx = None; eng._source = None
            gc.collect(); torch.cuda.empty_cache()
            t1 = time.time()
            ref_logits = eng.forward_fp32_reference(full)
            ref_wall = time.time() - t1
            print(f'[parity163:{tier}] fp32 ref in {ref_wall:.1f}s', flush=True)
            e_np = eng_logits.float().cpu().numpy(); r_np = ref_logits.float().cpu().numpy()
            min_cos_prompt = 1.0; gm = 0
            for k in range(args.tokens):
                p = len(ids) - 1 + k
                a = e_np[p]; b = r_np[p]
                cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
                min_cos_prompt = min(min_cos_prompt, cos)
                max_err = max(max_err, float(np.abs(a - b).max()))
                ok = (int(r_np[p].argmax()) == int(e_np[p].argmax()) == int(gen[k]))
                gm += int(ok)
            # also step0 cosine for all prompt positions if available? record generated min cos
            min_cos_all = min(min_cos_all, min_cos_prompt)
            total += args.tokens; matches += gm
            rec = dict(kind='parity_prompt163', tier=tier, label=label, prompt=prompt,
                       prompt_tokens=len(ids), generated=gen, gen_wall_s=round(gen_wall, 2),
                       ref_wall_s=round(ref_wall, 2), gen_matches=gm, gen_total=args.tokens,
                       min_cos=min_cos_prompt, status='PASS' if (gm == args.tokens and min_cos_prompt >= 0.99999) else 'FAIL')
            C.append(out, rec); results.append(rec)
            print(f'[parity163:{tier}] matches {gm}/{args.tokens} min_cos {min_cos_prompt:.8f} maxerr {max_err:.2e} ref {ref_wall:.1f}s', flush=True)
            del eng_logits, ref_logits, e_np, r_np
            torch.cuda.empty_cache()
        status = 'PASS' if (matches == total and total >= 64 and min_cos_all >= 0.99999) else 'FAIL'
        summ = dict(kind='parity_summary163_fp32', tier=tier, label=label, n_prompts=len(PROMPTS),
                    total_tokens=int(total), matches=int(matches),
                    greedy_match_pct=100.0 * matches / max(total, 1),
                    min_cos=float(min_cos_all), max_logit_err=float(max_err),
                    load_s=round(load_s, 2), status=status)
        C.append(out, summ)
        print('PARITY163_FP32', tier, status, json.dumps(summ, sort_keys=True), flush=True)
        try: eng.close()
        except Exception: pass
        del eng; gc.collect(); torch.cuda.empty_cache()
        # Record FAIL honestly without aborting the remaining tiers.


if __name__ == '__main__':
    main()
