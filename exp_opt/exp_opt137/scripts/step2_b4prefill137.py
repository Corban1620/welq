"""exp137 Step 2: B=4 ctx128 replicated regression (>=318 tok/s) + heated 2K/8K
pure-BF16 prefill regression (>=2300/2700 tok/s) on v127/v128."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt137/scripts')]
import torch
from common137 import RES, V127, V128, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_batch import Qwen4Batch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_b4prefill137.jsonl'
CKPTS = {'v127': V127, 'v128': V128}
PROMPT = ("Write a Python function that returns the longest increasing subsequence of an integer list, "
          "then write the equivalent Rust implementation using binary search. Include comments and example calls.")
FILLER = ("The quick brown fox jumps over the lazy dog while noting historical facts and "
          "technical details in a steady prose style. ")


def make_ctx(tok, prompt, ctx):
    p = [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    if len(p) >= ctx: return p[:ctx]
    filler = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    need = ctx - len(p); f = []
    while len(f) < need: f.extend(filler)
    return f[:need] + p


def heated_prefill(eng, ids, cs=512, trials=3):
    ts = []; peaks = []
    for _ in range(trials):
        eng.reset_state(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=cs); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0); peaks.append(torch.cuda.max_memory_reserved() / 2**30)
    return min(ts), max(peaks)


@torch.no_grad()
def bench_b4(eng, batch, idss, gen_tokens=128, warm=16):
    B = len(idss); cur = []
    for s, ids in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        batch.copy_engine_to_slot(s); batch.hist_slots[s] = list(eng.hist)
        cur.append(int(eng.get_argmax()))
    for _ in range(warm):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    wall = time.perf_counter() - t0
    return dict(per_stream_tok_s=gen_tokens / wall, aggregate_tok_s=B * gen_tokens / wall,
                wall_s=wall, step_ms=wall / gen_tokens * 1000.0)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctxs', default='2048,8192')
    ap.add_argument('--ckpts', default='v127,v128')
    args = ap.parse_args()
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    base_rows = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt134/results/step2_bench134.jsonl') if l.strip()]
    base = {(r['ckpt'], r['ctx'], r['B']): r['aggregate_tok_s'] for r in base_rows if r.get('kind') == 'bench134'}
    for name in args.ckpts.split(','):
        torch.cuda.empty_cache(); gc.collect()
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md),
                          engram_offload='ram')
        warm_ids = make_ctx(tok, PROMPT, 128)
        eng.reset_state(); eng.prefill_chunked(warm_ids, chunk_size=512); torch.cuda.synchronize()
        for ctx in [int(x) for x in args.ctxs.split(',')]:
            ids = make_ctx(tok, PROMPT, ctx)
            wall, peak = heated_prefill(eng, ids, 512, 3)
            tok_s = ctx / wall
            target = 2300.0 if ctx == 2048 else 2700.0
            rec = dict(kind='prefill137', phase='heated_bf16', ckpt=name, ctx=ctx,
                       kv_dtype='bf16', chunk_size=512, trials=3,
                       wall_ms=round(wall * 1000.0, 3), tok_s=round(tok_s, 2),
                       target_tok_s=target, peak_reserved_gib=round(peak, 4),
                       peak_limit_gib=14.5, pass_speed=bool(tok_s >= target),
                       pass_vram=bool(peak <= 14.5),
                       pass_all=bool(tok_s >= target and peak <= 14.5))
            append(OUT, rec)
            print(f'[b4prefill137] {name} ctx{ctx} bf16 {tok_s:.1f} tok/s peak {peak:.3f} GiB', flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
        # B=4 ctx128 replicated regression (int4 KV)
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='int4', verbose=False, model_dir=str(md),
                          engram_offload='ram')
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        batch = Qwen4Batch(eng, max_batch=4); batch.capture_graphs((2, 3, 4))
        ids = make_ctx(tok, PROMPT, 128); idss = [ids] * 4
        rb = bench_b4(eng, batch, idss, 128, warm=16)
        b0 = float(base[(name, 128, 4)])
        reg_pct = (rb['aggregate_tok_s'] - b0) / b0 * 100.0
        rec = dict(kind='b4reg137', ckpt=name, ctx=128, B=4, gen_tokens=128, warm=16,
                   aggregate_tok_s=round(rb['aggregate_tok_s'], 3),
                   per_stream_tok_s=round(rb['per_stream_tok_s'], 3),
                   baseline134_tok_s=round(b0, 3), regression_pct=round(reg_pct, 3),
                   target_tok_s=318.0,
                   pass_all=bool(rb['aggregate_tok_s'] >= 318.0 and reg_pct >= -1.0))
        append(OUT, rec)
        print(f'[b4prefill137] {name} B4 {rb["aggregate_tok_s"]:.1f} tok/s reg {reg_pct:.2f}%', flush=True)
        del batch, eng; gc.collect(); torch.cuda.empty_cache()
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    print('B4PREFILL137 DONE all_pass', all(r['pass_all'] for r in rows), flush=True)
    if not all(r['pass_all'] for r in rows):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
