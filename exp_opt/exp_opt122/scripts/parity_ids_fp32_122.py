"""exp122 Step0 supplementary parity: exp119 standard token-id test prompts [100,200,300,400] and
[500,600,700,800], 32 greedy tokens each vs exact FP32 decoded reference. Appends parity records."""
import sys, os, time, json, gc
from pathlib import Path
import numpy as np, torch
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt118/scripts'),
                str(ROOT/'exp_opt/exp_opt119/scripts'), str(ROOT/'exp_opt/exp_opt122/scripts')]
from welq.engine.qwen4_engine import Qwen4Engine, V121
from qwen4_ref122 import RefRunner, load_config
PROMPTS = [[100, 200, 300, 400], [500, 600, 700, 800]]
NGEN = 32
OUT = ROOT/'exp_opt/exp_opt122/results/step0_parity_fp32_122.jsonl'

def cmp(a, b):
    a = a.float().reshape(-1).cpu(); b = b.float().reshape(-1).cpu()
    return (float((a @ b) / (a.norm() * b.norm() + 1e-30)),
            float((a - b).norm() / (b.norm() + 1e-30)),
            float((a - b).abs().max()))

@torch.no_grad()
def main():
    eng = Qwen4Engine(V121, verbose=False); eng.capture_graph(); eng.reset_state()
    recs = []
    for pi, prompt in enumerate(PROMPTS):
        eng.reset_state()
        for tid in prompt:
            eng.run_token(tid, use_graph=True, sync=True)
        logs = [eng.logits.detach().float().cpu().clone()]
        gens = [eng.get_argmax()]
        for k in range(NGEN - 1):
            eng.run_token(gens[-1], use_graph=True, sync=True)
            logs.append(eng.logits.detach().float().cpu().clone())
            gens.append(eng.get_argmax())
        recs.append((prompt, gens, logs))
    del eng; gc.collect(); torch.cuda.empty_cache()
    cfg = load_config(); rl = RefRunner(cfg, V121, dtype=torch.float32)
    with open(OUT, 'a') as f:
        for j, (prompt, gens, logs) in enumerate(recs):
            seq = prompt + gens[:NGEN - 1]
            h = rl.forward_hidden(torch.tensor([seq], dtype=torch.long))
            P = len(prompt)
            lgs = rl.logits_rows(h, [[P - 1 + k for k in range(NGEN)]])[0]
            ref_tokens = [int(x) for x in lgs.argmax(-1).tolist()]
            matches = sum(int(a) == int(b) for a, b in zip(ref_tokens, gens))
            cos0, rel0, mx0 = cmp(lgs[0], logs[0])
            wc, wr, wm = 1.0, 0.0, 0.0; ac, ar = True, True
            for k in range(NGEN):
                c, r, m = cmp(lgs[k], logs[k]); wc = min(wc, c); wr = max(wr, r); wm = max(wm, m)
                if c < 0.9999: ac = False
                if r > 0.015: ar = False
            rec = dict(kind='parity_step0_fp32_122', prompt_index=2 + j, prompt_text='token_ids',
                       prompt_tokens=prompt, tokens=NGEN, engine_tokens=gens, reference_tokens=ref_tokens,
                       exact_matches=int(matches), cos_sim=round(cos0, 9), rel_L2=round(rel0, 8),
                       max_abs=round(mx0, 6), argmax0_match=bool(ref_tokens[0] == gens[0]),
                       worst_pos_cos=round(wc, 9), worst_pos_rel_L2=round(wr, 8),
                       worst_pos_max_abs=round(wm, 6), all_pos_cos_pass=bool(ac), all_pos_rel_pass=bool(ar),
                       reference='exact_fp32_decoded_v121', sample='(id prompt)')
            f.write(json.dumps(rec, sort_keys=True) + '\n'); f.flush()
            print('IDPARITY', rec['prompt_index'], 'cos', cos0, 'rel', rel0, 'matches', matches, '/', NGEN, flush=True)

if __name__ == '__main__':
    main()
