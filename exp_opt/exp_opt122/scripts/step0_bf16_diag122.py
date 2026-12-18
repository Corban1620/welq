"""exp122 Step0 diagnostic: native FP32 engine vs standard BF16-decoded qwen4_stream-style reference.
Documents the BF16 weight-rounding / router tie divergence honestly alongside the exact-FP32 parity pass."""
import sys, os, time, json, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt118/scripts'),
                str(ROOT/'exp_opt/exp_opt119/scripts'), str(ROOT/'exp_opt/exp_opt122/scripts')]
import numpy as np, torch
from welq.engine.qwen4_engine import Qwen4Engine, V121
from qwen4_ref122 import RefRunner, load_config

PROMPTS = [[100, 200, 300, 400], [500, 600, 700, 800]]
OUT = ROOT/'exp_opt/exp_opt122/results/step0_bf16_diag122.jsonl'

def cmp(a, b):
    a = a.float().reshape(-1).cpu(); b = b.float().reshape(-1).cpu()
    return (float((a @ b) / (a.norm() * b.norm() + 1e-30)),
            float((a - b).norm() / (b.norm() + 1e-30)),
            float((a - b).abs().max()))

@torch.no_grad()
def main():
    eng = Qwen4Engine(V121, verbose=False)
    eng.capture_graph(); eng.reset_state()
    eng_logits = []
    for pr in PROMPTS:
        eng.reset_state()
        for tid in pr:
            eng.run_token(tid, use_graph=True, sync=True)
        eng_logits.append(eng.logits.detach().float().cpu().clone())
    del eng; gc.collect(); torch.cuda.empty_cache()
    cfg = load_config(); rl = RefRunner(cfg, V121, dtype=torch.bfloat16)
    out = OUT.with_name(OUT.name + '.tmp')
    with open(out, 'w') as f:
        for pi, pr in enumerate(PROMPTS):
            ids = torch.tensor([pr], dtype=torch.long)
            t0 = time.time(); h = rl.forward_hidden(ids); fwd_s = time.time() - t0
            lgs = rl.logits_rows(h, [[len(pr) - 1]])[0]
            lg_ref = lgs[0]
            cos, rel, mx = cmp(eng_logits[pi], lg_ref)
            rec = dict(kind='step0_bf16_diag122', prompt_index=pi, prompt_tokens=pr,
                       reference='bf16_decoded_v121_qwen4_stream_style',
                       engine_argmax=int(eng_logits[pi].argmax()), ref_argmax=int(lg_ref.argmax()),
                       argmax_match=bool(int(eng_logits[pi].argmax()) == int(lg_ref.argmax())),
                       cos_sim=round(cos, 9), rel_L2=round(rel, 8), max_abs=round(mx, 6),
                       ref_fwd_s=round(fwd_s, 2))
            f.write(json.dumps(rec, sort_keys=True) + '\n'); f.flush()
            print('BF16DIAG', json.dumps(rec, sort_keys=True), flush=True)
    os.replace(out, OUT)

if __name__ == '__main__':
    main()
