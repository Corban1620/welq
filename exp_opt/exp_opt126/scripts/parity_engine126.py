"""exp126 Step1: 64-token greedy parity on two prompts (128 total) per checkpoint, engine graph vs exact FP32 reference.

Records per-step-0 full-vocab logit cos/rel/max and worst per-position logit parity across all 64
positions, plus greedy token match.  Reference uses exact float decode (decode_welq_packed_float)
and FP32 HF layer math; a separate BF16-decoded-reference diagnostic documents the BF16 rounding
root cause."""
import sys, os, time, json, gc, math, argparse
from pathlib import Path
import numpy as np, torch
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt118/scripts'),
                str(ROOT/'exp_opt/exp_opt119/scripts'), str(ROOT/'exp_opt/exp_opt122/scripts'), str(ROOT/'exp_opt/exp_opt125/scripts')]
from welq.engine.qwen4_engine import Qwen4Engine
V125 = ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121 = ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from packed118 import BASE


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
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',choices=['v125','v121'],default='v125'); args=ap.parse_args()
    ckpt = V125 if args.ckpt=='v125' else V121
    OUT = ROOT/f'exp_opt/exp_opt126/results/step1_parity_{args.ckpt}126.jsonl'
    tok = load_qwen4_tokenizer(BASE)
    prompts = [tok.encode(t, add_special_tokens=False) for t in PROMPTS_TXT]
    print('prompt lens', [len(p) for p in prompts], flush=True)
    t0 = time.time(); eng = Qwen4Engine(ckpt, verbose=False); print('engine load', round(time.time() - t0, 2), flush=True)
    eng.capture_graph(); eng.reset_state()
    recs = []
    for pi, prompt in enumerate(prompts):
        eng.reset_state()
        t_pre = time.perf_counter()
        for tid in prompt:
            eng.run_token(tid, use_graph=True, sync=True)
        pre_s = time.perf_counter() - t_pre
        logits_list = [eng.logits.detach().float().cpu().clone()]
        first = eng.get_argmax()
        gens = [first]
        t_gen = time.perf_counter()
        for k in range(NGEN - 1):
            eng.run_token(gens[-1], use_graph=True, sync=True)
            logits_list.append(eng.logits.detach().float().cpu().clone())
            gens.append(eng.get_argmax())
        gen_s = time.perf_counter() - t_gen
        sample = tok.decode(gens)
        recs.append(dict(prompt_index=pi, prompt_text=PROMPTS_TXT[pi], prompt_tokens=prompt,
                         engine_tokens=gens, logits_list=logits_list, sample=sample,
                         pre_s=round(pre_s, 3), gen63_s=round(gen_s, 3)))
        print('ENG prompt', pi, 'pre_s', round(pre_s, 2), 'gen63_s', round(gen_s, 3),
              'sample', repr(sample[:120]), flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()

    if args.ckpt == 'v125':
        from qwen4_ref125 import RefRunner, load_config
    else:
        from qwen4_ref122 import RefRunner, load_config
    cfg = load_config(); rl = RefRunner(cfg, ckpt, dtype=torch.float32)
    out_tmp = OUT.with_suffix('.jsonl.tmp')
    with open(out_tmp, 'w') as f:
        for pi, rec in enumerate(recs):
            prompt = rec['prompt_tokens']; gens = rec['engine_tokens']
            seq = prompt + gens[:NGEN - 1]
            ids = torch.tensor([seq], dtype=torch.long)
            t0 = time.time(); h = rl.forward_hidden(ids); print('ref prompt', pi, 'fwd', round(time.time() - t0, 2), flush=True)
            P = len(prompt)
            positions = [P - 1 + k for k in range(NGEN)]
            lgs = rl.logits_rows(h, [positions])[0]  # [64, V]
            ref_tokens = [int(x) for x in lgs.argmax(-1).tolist()]
            matches = sum(1 for a, b in zip(ref_tokens, gens) if int(a) == int(b))
            cos0, rel0, mx0 = cmp(lgs[0], rec['logits_list'][0])
            worst_cos = 1.0; worst_rel = 0.0; worst_max = 0.0; all_cos = True; all_rel = True
            for k in range(NGEN):
                c, r, m = cmp(lgs[k], rec['logits_list'][k])
                worst_cos = min(worst_cos, c); worst_rel = max(worst_rel, r); worst_max = max(worst_max, m)
                if c < 0.9999: all_cos = False
                if r > 0.015: all_rel = False
            del rec['logits_list']; del lgs, h; gc.collect(); torch.cuda.empty_cache()
            rec_out = dict(kind=f'parity_{args.ckpt}_engine126', ckpt=args.ckpt, prompt_index=pi, prompt_text=rec['prompt_text'],
                           prompt_tokens=prompt, tokens=NGEN, engine_tokens=gens, reference_tokens=ref_tokens,
                           exact_matches=int(matches), cos_sim=round(cos0, 9), rel_L2=round(rel0, 8),
                           max_abs=round(mx0, 6), argmax0_match=bool(ref_tokens[0] == gens[0]),
                           worst_pos_cos=round(worst_cos, 9), worst_pos_rel_L2=round(worst_rel, 8),
                           worst_pos_max_abs=round(worst_max, 6),
                           all_pos_cos_pass=bool(all_cos), all_pos_rel_pass=bool(all_rel),
                           reference=f'exact_fp32_decoded_{args.ckpt}', sample=rec['sample'],
                           engine_prefill_s=rec['pre_s'], engine_gen63_s=rec['gen63_s'])
            f.write(json.dumps(rec_out, sort_keys=True) + '\n'); f.flush()
            print('PARITY', pi, 'cos', cos0, 'rel', rel0, 'max', mx0,
                  'worst cos/rel', worst_cos, worst_rel, 'matches', matches, '/', NGEN, flush=True)
            assert cos0 >= 0.99999 and rel0 <= 5e-5, (pi, cos0, rel0)
            assert matches == NGEN, (pi, matches)
    os.replace(out_tmp, OUT)
    rows=[json.loads(l) for l in open(OUT) if l.strip()]
    total=sum(r['exact_matches'] for r in rows)
    assert total == NGEN*len(rows), total
    print('PARITY126', args.ckpt, 'PASS total greedy matches', total, '/', NGEN*len(rows), flush=True)

if __name__ == '__main__':
    main()
