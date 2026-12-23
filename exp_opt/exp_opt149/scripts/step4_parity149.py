"""exp149 Step 4: exact-FP32 64/64 greedy parity for both new zero-pickle safetensors tiers."""
from __future__ import annotations
import os, sys, time, json, gc, math, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt118/scripts'),
                str(ROOT / 'exp_opt/exp_opt125/scripts')]
import numpy as np
import torch
import common149 as C
from welq.engine.qwen4_engine import Qwen4Engine
from qwen4_ref149 import RefRunner149, load_config

PROMPTS_TXT = [
    "Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:",
    "Write a Python function named add that takes two integers and returns their sum:\n\n```python\n",
]
NGEN = 64


def cmp(a, b):
    a = a.float().reshape(-1).cpu(); b = b.float().reshape(-1).cpu()
    cos = float((a @ b) / (a.norm() * b.norm() + 1e-30))
    rel = float((a - b).norm() / (b.norm() + 1e-30))
    mx = float((a - b).abs().max())
    return cos, rel, mx


@torch.no_grad()
def run_tier(tier, ckpt, out_path):
    tag = '225' if tier == '2.25' else '30'
    tok = C.load_qwen4_tok()
    prompts = [tok.encode(t, add_special_tokens=False) for t in PROMPTS_TXT]
    if out_path.exists(): out_path.unlink()
    t0 = time.time()
    eng = Qwen4Engine(str(ckpt), max_ctx=128, kv_dtype='fp32', verbose=False,
                      model_dir=str(C.BASE), engram_offload='ram')
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    print(f'[parity149:{tag}] engine loaded {time.time()-t0:.1f}s', flush=True)
    recs = []
    for pi, prompt in enumerate(prompts):
        eng.reset_state()
        tp = time.perf_counter()
        for tid in prompt:
            eng.run_token(tid, use_graph=True, sync=True)
        pre_s = time.perf_counter() - tp
        logits_list = [eng.logits.detach().float().cpu().clone()]
        first = int(eng.get_argmax()); gens = [first]
        tg = time.perf_counter()
        for k in range(NGEN - 1):
            eng.run_token(int(gens[-1]), use_graph=True, sync=True)
            logits_list.append(eng.logits.detach().float().cpu().clone())
            gens.append(int(eng.get_argmax()))
        gen_s = time.perf_counter() - tg
        sample = tok.decode(gens)
        recs.append(dict(prompt_index=pi, prompt_text=PROMPTS_TXT[pi], prompt_tokens=prompt,
                         engine_tokens=gens, logits_list=logits_list, sample=sample,
                         pre_s=round(pre_s, 3), gen63_s=round(gen_s, 3)))
        print(f'[parity149:{tag}] prompt {pi} pre {pre_s:.2f}s gen63 {gen_s:.2f}s sample {sample[:80]!r}', flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()
    cfg = load_config()
    rl = RefRunner149(cfg, ckpt, dtype=torch.float32)
    for pi, rec in enumerate(recs):
        prompt = rec['prompt_tokens']; gens = rec['engine_tokens']
        seq = prompt + gens[:NGEN - 1]
        ids = torch.tensor([seq], dtype=torch.long)
        tr = time.time(); h = rl.forward_hidden(ids); fwd_s = time.time() - tr
        P = len(prompt)
        positions = [P - 1 + k for k in range(NGEN)]
        lgs = rl.logits_rows(h, [positions])[0]
        ref_tokens = [int(x) for x in lgs.argmax(-1).tolist()]
        matches = sum(1 for a, b in zip(ref_tokens, gens) if int(a) == int(b))
        cos0, rel0, mx0 = cmp(lgs[0], rec['logits_list'][0])
        worst_cos = 1.0; worst_rel = 0.0; worst_max = 0.0
        for k in range(NGEN):
            c, r, m = cmp(lgs[k], rec['logits_list'][k])
            worst_cos = min(worst_cos, c); worst_rel = max(worst_rel, r); worst_max = max(worst_max, m)
        out = dict(kind='parity149', tier=tier, ckpt=str(ckpt), zero_pickle=bool(C.CKPT_225 == ckpt or C.CKPT_30 == ckpt),
                   prompt_index=pi, prompt_text=rec['prompt_text'], prompt_tokens=prompt,
                   tokens=NGEN, engine_tokens=gens, reference_tokens=ref_tokens,
                   exact_matches=int(matches), cos_sim=round(cos0, 9), rel_L2=round(rel0, 8),
                   max_abs=round(mx0, 6), argmax0_match=bool(ref_tokens[0] == gens[0]),
                   worst_pos_cos=round(worst_cos, 9), worst_pos_rel_L2=round(worst_rel, 8),
                   worst_pos_max_abs=round(worst_max, 6),
                   min_cos_ge_099999=bool(worst_cos >= 0.99999 and cos0 >= 0.99999),
                   pass_greedy=bool(matches == NGEN), reference='exact_fp32_decoded_safe_checkpoint',
                   sample=rec['sample'], engine_prefill_s=rec['pre_s'], engine_gen63_s=rec['gen63_s'],
                   ref_forward_s=round(fwd_s, 2))
        C.append(out_path, out)
        print(f'PARITY149 {tier} p{pi} cos {cos0:.9f} rel {rel0:.2e} worst cos {worst_cos:.9f} '
              f'rel {worst_rel:.2e} matches {matches}/{NGEN}', flush=True)
        assert matches == NGEN, (tier, pi, matches)
        del lgs, h, rec['logits_list']; gc.collect(); torch.cuda.empty_cache()
    rows = C.rows(out_path)
    total = sum(r['exact_matches'] for r in rows)
    assert total == NGEN * len(prompts)
    min_cos = min(min(r['worst_pos_cos'], r['cos_sim']) for r in rows)
    all_cos = all(r['min_cos_ge_099999'] and r['cos_sim'] >= 0.99999 for r in rows)
    C.append(out_path, dict(kind='parity_summary149', tier=tier, ckpt=str(ckpt),
                            prompts=len(prompts), tokens=NGEN * len(prompts),
                            exact_matches=total, min_cos=min_cos,
                            engine_kv_dtype='fp32', all_cos_pass=bool(all_cos),
                            pass_greedy=bool(total == NGEN * len(prompts)),
                            pass_all=bool(total == NGEN * len(prompts) and all_cos)))
    print(f'PARITY149 {tier} PASS {total}/{NGEN*len(prompts)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.25,3.0')
    args = ap.parse_args()
    for tier in args.tiers.split(','):
        ckpt = C.CKPT_225 if tier == '2.25' else C.CKPT_30
        tag = '225' if tier == '2.25' else '30'
        assert ckpt.exists(), ckpt
        run_tier(tier, ckpt, C.RES / f'step4_parity_{tag}.jsonl')


if __name__ == '__main__':
    main()
