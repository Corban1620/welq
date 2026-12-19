"""exp130 Step 2 adaptive-K controller test: unit transition test + live V128 adaptive run
and a live forced-rejection (corrupted draft) fault-injection run proving K3->K2->K0."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt130/scripts')]
import torch
from common130 import V127, V128, MTP, RES, load_tok
from step2_bench130 import (load_prompts, AdaptiveRunner, adaptive_unit_test, run_adaptive,
                            TEMP, TOP_P, TOP_K, NTARGET)
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP

OUT = RES / 'step2_adaptive130.jsonl'


@torch.no_grad()
def forced_live(eng, mtp, prompt, n=NTARGET):
    runner = AdaptiveRunner(eng, mtp)
    runner.prefill(prompt, sample=False)
    out = []; logs = []
    t0 = time.perf_counter()
    while len(out) < n:
        em, rec = runner.step(sampled=False, corrupt_drafts=True)
        out.extend(em); logs.append(rec)
    wall = time.perf_counter() - t0
    # K=0 greedy reference
    eng.reset_state()
    eng.prefill_chunked(prompt, chunk_size=256); torch.cuda.synchronize()
    ref = []; cur = int(eng.get_argmax())
    for _ in range(len(out)):
        ref.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
    match = sum(int(a == b) for a, b in zip(out, ref))
    ks = [r['K'] for r in logs]
    return dict(kind='step2_adaptive_forced130', ckpt='v128', mode='greedy_corrupted_drafts',
                tok_s=round(len(out) / wall, 3), emitted=len(out), rounds=len(logs),
                k_rounds={str(k): sum(1 for x in ks if x == k) for k in (0, 2, 3)},
                switches=sum(1 for a, b in zip(ks, ks[1:]) if a != b),
                first_K=ks[0], final_K=ks[-1], k_sequence=ks[:40],
                exact_vs_k0=match, exact_total=len(ref),
                pass_transitions=bool(set(ks) == {0, 2, 3} or (3 in ks and 2 in ks and 0 in ks)),
                pass_exact=bool(match == len(ref)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--ckpt', default='v128'); ap.add_argument('--n', type=int, default=NTARGET)
    args = ap.parse_args(); out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    unit = adaptive_unit_test(); unit['kind'] = 'step2_controller_unit130'
    print(json.dumps(unit, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(unit, sort_keys=True) + '\n')
    tok, md = load_tok()
    prompts = load_prompts()
    ck = V128 if args.ckpt == 'v128' else V127
    t0 = time.time()
    eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
    print('[adaptive] loaded %.1fs' % (time.time() - t0), flush=True)
    # live adaptive sampled on all 24 prompts (controller stays at K3 if acceptance is high)
    per = run_adaptive(eng, mtp, prompts, True, out, args.ckpt, n=args.n)
    tot_rounds = sum(r['rounds'] for r in per)
    dist = {str(k): sum(r['k_rounds'].get(str(k), 0) for r in per) for k in (0, 2, 3)}
    summ = dict(kind='step2_adaptive_summary130', ckpt=args.ckpt, mode='sampled',
                prompts=len(per), mean_tok_s=round(sum(r['tok_s'] for r in per) / len(per), 3),
                mean_tau=round(sum(r['tau'] for r in per) / len(per), 4),
                mean_acceptance_pct=round(sum(r['acceptance_pct'] for r in per) / len(per), 3),
                k_rounds=dist, total_rounds=tot_rounds,
                total_switches=sum(r['switches'] for r in per),
                pass_live=bool(all(r['tok_s'] > 0 for r in per)))
    print(json.dumps(summ, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(summ, sort_keys=True) + '\n')
    forced = forced_live(eng, mtp, prompts[0]['prompt'], n=args.n)
    print(json.dumps(forced, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(forced, sort_keys=True) + '\n')
    del mtp, eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
