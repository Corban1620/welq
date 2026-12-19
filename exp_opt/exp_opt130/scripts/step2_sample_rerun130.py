"""Re-run sampled MTP benchmark configs (K=2,3) with the faster exact-acceptance path,
replacing only those rows in results/step2_bench130.jsonl."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt130/scripts')]
import torch
from common130 import V127, V128, MTP, RES, load_tok
from step2_bench130 import (load_prompts, bench_mtp, TEMP, TOP_P, TOP_K, OUT)
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args(); out = Path(args.out)
    partial = out.with_suffix('.rerun.partial.jsonl')
    if partial.exists():
        partial.unlink()
    old = [json.loads(l) for l in open(out) if l.strip()]
    kept = [r for r in old if not (r.get('kind') == 'step2_bench130' and r.get('mode') == 'sampled'
                                   and r.get('K') in (2, 3))]
    assert len(old) - len(kept) == 2 * 24 * 2, (len(old), len(kept))
    tok, md = load_tok(); prompts = load_prompts()
    new_rows = []
    for name, ck in (('v127', V127), ('v128', V128)):
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[rerun-sampled] {name} loaded {time.time()-t0:.1f}s', flush=True)
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        for K in (2, 3):
            sess = Qwen4SpecSession(eng, mtp, K=K, verbose=False)
            for p in prompts:
                seed = 500000 + p['idx'] * 31 + K * 100 + 7
                r = bench_mtp(sess, p['prompt'], 'sampled', seed)
                rec = dict(kind='step2_bench130', ckpt=name, K=K, mode='sampled', **r,
                           idx=p['idx'], item_id=p['item_id'], domain=p['domain'],
                           category=p['category'], prompt_tokens=p['prompt_tokens'],
                           sampled=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                           pass_speed=None)
                new_rows.append(rec)
                with open(out.with_suffix('.rerun.partial.jsonl'), 'a') as f:
                    f.write(json.dumps(rec, sort_keys=True) + '\n')
                print(json.dumps({k: rec[k] for k in ('ckpt', 'K', 'mode', 'category', 'item_id', 'tok_s', 'tau', 'acceptance_pct')}, sort_keys=True), flush=True)
            del sess; gc.collect(); torch.cuda.empty_cache()
        del mtp, eng; gc.collect(); torch.cuda.empty_cache()
    assert len(new_rows) == 2 * 24 * 2
    with open(out, 'w') as f:
        for r in kept + new_rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('RERUN_DONE', len(kept), len(new_rows), flush=True)


if __name__ == '__main__':
    main()
