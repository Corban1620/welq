"""exp146 Step 4: 64-token exact FP32-reference parity (min cos >=0.99995)."""
from __future__ import annotations
import os, sys, json, time, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common146 as C


PROMPTS = [
    'The capital of France is',
]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.RES / 'step4_engine_parity146.jsonl'))
    ap.add_argument('--tokens-per-prompt', type=int, default=64)
    args = ap.parse_args()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.CKPT), trust_remote_code=True)
    t_load = time.time()
    eng = NemoChonkEngine(C.CKPT, max_ctx=4096, kv_dtype='fp32', verbose=True,
                          offload='hybrid', vram_budget_gb=14.0)
    load_s = time.time() - t_load
    ntok = args.tokens_per_prompt
    results = []; total = 0; matches = 0; min_cos = 1.0; max_logit_err = 0.0; min_cos_gen = 1.0
    for pi, prompt in enumerate(PROMPTS):
        ids = tok(prompt, add_special_tokens=False)['input_ids']
        # engine greedy generation
        t0 = time.time()
        gen = eng.generate_greedy(ids, n_tokens=ntok, use_graph=False)
        gen_wall = time.time() - t0
        # engine logits for full sequence (prompt + all generated tokens)
        full = list(ids) + list(gen)
        eng_logits = eng.logits_for_ids(full)
        # free GPU offload cache before the memory-heavy FP32 reference (only one prompt checked)
        if getattr(eng, 'offload', None) is not None:
            eng.offload.close(); eng.offload = None
            torch.cuda.empty_cache()
        t1 = time.time()
        ref_logits = eng.forward_fp32_reference(full)
        ref_wall = time.time() - t1
        e_np = eng_logits.float().cpu().numpy(); r_np = ref_logits.float().cpu().numpy()
        for t in range(len(full)):
            a = e_np[t]; b = r_np[t]
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            min_cos = min(min_cos, cos)
            max_logit_err = max(max_logit_err, float(np.abs(a - b).max()))
        gm = 0
        for k in range(ntok):
            p = len(ids) - 1 + k
            a = e_np[p]; b = r_np[p]
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            min_cos_gen = min(min_cos_gen, cos)
            ok = (int(r_np[p].argmax()) == int(e_np[p].argmax()) == int(gen[k]))
            gm += int(ok)
        total += ntok; matches += gm
        rec = dict(kind='engine_parity_prompt146', prompt=prompt, prompt_tokens=len(ids), generated=gen,
                   gen_wall_s=round(gen_wall, 2), ref_wall_s=round(ref_wall, 2),
                   gen_matches=gm, gen_total=ntok,
                   min_cos=min_cos_gen, status='PASS' if (gm == ntok and min_cos_gen >= 0.99995) else 'FAIL')
        C.append(Path(args.out), rec); results.append(rec)
        print(f'[parity] prompt {pi+1}/{len(PROMPTS)} matches {gm}/{ntok} min_cos {min_cos_gen:.8f} ref_wall {ref_wall:.1f}s', flush=True)
        del eng_logits, ref_logits, e_np, r_np
        torch.cuda.empty_cache()
    status = 'PASS' if (matches == total and total >= 64 and min(min_cos, min_cos_gen) >= 0.99995) else 'FAIL'
    summary = dict(kind='engine_parity_summary146', n_prompts=len(PROMPTS), total_tokens=total,
                   matches=matches, greedy_match_pct=100.0 * matches / max(total, 1),
                   min_cos=float(min(min_cos, min_cos_gen)), max_logit_err=float(max_logit_err),
                   tokens_per_prompt=ntok, load_s=round(load_s, 2), status=status)
    C.append(Path(args.out), summary)
    print('ENGINE PARITY146', status, json.dumps(summary, sort_keys=True), flush=True)
    eng.close()
    if status != 'PASS': raise SystemExit(1)


if __name__ == '__main__':
    main()
