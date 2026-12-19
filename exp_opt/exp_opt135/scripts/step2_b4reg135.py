"""exp135 Step 2: B=4 continuous-batching ctx128 replicated regression gate (<=1% vs exp134,
>=318 tok/s)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt134/scripts')]
import torch
from common135 import RES, V127, V128, append
from common134 import PROMPTS, make_ctx
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_batch import Qwen4Batch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_b4reg135.jsonl'
CKPTS = {'v127': V127, 'v128': V128}

@torch.no_grad()
def bench_batch(eng, batch, idss, gen, warm=16):
    B = len(idss); cur = []
    for s, ids in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        batch.copy_engine_to_slot(s); batch.hist_slots[s] = list(eng.hist)
        cur.append(int(eng.get_argmax()))
    for _ in range(warm):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    t0 = time.perf_counter()
    for _ in range(gen):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    wall = time.perf_counter() - t0
    return dict(per_stream_tok_s=gen / wall, aggregate_tok_s=B * gen / wall,
                wall_s=wall, step_ms=wall / gen * 1000.0)

@torch.no_grad()
def main():
    if OUT.exists(): OUT.unlink()
    # baseline exp134 B=4 ctx128 replicated values
    base_rows = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt134/results/step2_bench134.jsonl') if l.strip()]
    base = {(r['ckpt'], r['ctx'], r['B']): r['aggregate_tok_s'] for r in base_rows if r.get('kind') == 'bench134'}
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompt = PROMPTS['coding']
    for name, ck in CKPTS.items():
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='int4', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        batch = Qwen4Batch(eng, max_batch=4); batch.capture_graphs((2, 3, 4))
        ids = make_ctx(tok, prompt, 128); idss = [ids] * 4
        rb = bench_batch(eng, batch, idss, 128, warm=16)
        b0 = float(base[(name, 128, 4)])
        reg_pct = (rb['aggregate_tok_s'] - b0) / b0 * 100.0
        ok = bool(rb['aggregate_tok_s'] >= 318.0 and reg_pct >= -1.0)
        rec = dict(kind='b4reg135', ckpt=name, ctx=128, B=4, gen_tokens=128, warm=16,
                   aggregate_tok_s=round(rb['aggregate_tok_s'], 3),
                   per_stream_tok_s=round(rb['per_stream_tok_s'], 3),
                   baseline134_tok_s=round(b0, 3), regression_pct=round(reg_pct, 3),
                   target_tok_s=318.0, pass_all=ok)
        append(OUT, rec)
        del batch, eng; gc.collect(); torch.cuda.empty_cache()
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    ok = all(r['pass_all'] for r in rows)
    print('B4REG135 DONE all_ok', ok, flush=True)
    if not ok: raise SystemExit(1)

if __name__ == '__main__':
    main()
