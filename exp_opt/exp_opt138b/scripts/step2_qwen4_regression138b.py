"""exp138b: zero Qwen4 regression check (v127 K=0 ctx128 graph + B=4 ctx128 vs frozen baselines)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138b/scripts'), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import torch, common138b as C
from welq.engine.qwen4_engine import Qwen4Engine
from welq.engine.qwen4_batch import Qwen4Batch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400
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


@torch.no_grad()
def graph_loop(eng, n=128):
    st = torch.cuda.Event(True); en = torch.cuda.Event(True)
    t0 = time.perf_counter(); gpu = 0.0
    for _ in range(n):
        cur = eng.get_argmax()
        eng.pre_step(cur); st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu, tokens=n)


@torch.no_grad()
def bench_b4(eng, batch, idss, gen_tokens=64, warm=16):
    B = len(idss); cur = []
    for s, ids in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        batch.copy_engine_to_slot(s)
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
    out = C.RES / 'step2_qwen4_regression138b.jsonl'
    if out.exists(): out.unlink()
    _ensure_tokenizer_deps()
    md = str(ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8')
    tok = load_qwen4_tokenizer(md)
    base127 = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt127/results/step2_engine_bench127.jsonl') if l.strip()]
    b0 = next(r for r in base127 if r.get('ctx') == 128 and r.get('kv_dtype') == 'bf16')['graph']['wall_tok_s']
    base137 = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt137/results/step2_b4prefill137.jsonl') if l.strip()]
    bb4 = next(r for r in base137 if r.get('kind') == 'b4reg137' and r.get('ckpt') == 'v127')['aggregate_tok_s']
    eng = Qwen4Engine(str(C.V127), max_ctx=2048, kv_dtype='bf16', verbose=False, model_dir=md, engram_offload='ram')
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    ids = tok.encode(TEXT, add_special_tokens=False)[:128]
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=128); torch.cuda.synchronize()
    for _ in range(16):
        cur = eng.get_argmax(); eng.run_token(cur, use_graph=True, sync=True)
    k0 = graph_loop(eng, n=128)
    reg0 = (b0 - k0['wall_tok_s']) / b0 * 100.0
    rec0 = dict(kind='qwen4_reg_k0_138b', ckpt='v127', ctx=128, tok_s=round(k0['wall_tok_s'], 3),
                baseline_tok_s=round(b0, 3), regression_pct=round(reg0, 3),
                pass_zero_regression=bool(reg0 <= 1.0), **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in k0.items()})
    C.append(out, rec0); print('[qwen4reg138b] K0', rec0, flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()
    eng = Qwen4Engine(str(C.V127), max_ctx=2048, kv_dtype='bf16', verbose=False, model_dir=md, engram_offload='ram')
    batch = Qwen4Batch(eng, max_batch=4)
    batch.capture_graphs((2, 3, 4))
    idss = [make_ctx(tok, PROMPT, 128) for _ in range(4)]
    b4 = bench_b4(eng, batch, idss)
    reg4 = (bb4 - b4['aggregate_tok_s']) / bb4 * 100.0
    rec4 = dict(kind='qwen4_reg_b4_138b', ckpt='v127', ctx=128, B=4,
                tok_s=round(b4['aggregate_tok_s'], 3), baseline_tok_s=round(bb4, 3),
                regression_pct=round(reg4, 3), pass_zero_regression=bool(reg4 <= 1.0),
                **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in b4.items()})
    C.append(out, rec4); print('[qwen4reg138b] B4', rec4, flush=True)
    print('QWEN4 REGRESSION 138B DONE', flush=True)


if __name__ == '__main__':
    main()
