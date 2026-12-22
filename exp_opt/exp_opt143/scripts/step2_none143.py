"""exp143 Step2: --offload none Qwen4 v127 zero-regression (K0, T0.6 sample, B4, 2K prefill)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np, torch
import common143 as C
from welq.engine.qwen4_engine import Qwen4Engine
from welq.engine.qwen4_batch import Qwen4Batch
from welq.cli import _ensure_tokenizer_deps
from welq.eval.qwen4_chat import load_qwen4_tokenizer

OUT = C.RES / 'step2_noneref143.jsonl'
PROMPT = ("Write a Python function that returns the longest increasing subsequence of an integer list, "
          "then write the equivalent Rust implementation using binary search. Include comments and example calls.")
FILLER = ("The quick brown fox jumps over the lazy dog while noting historical facts and "
          "technical details in a steady prose style. ")


def make_ctx(tok, prompt, ctx):
    p = [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    if len(p) >= ctx:
        return p[:ctx]
    filler = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    need = ctx - len(p); f = []
    while len(f) < need:
        f.extend(filler)
    return f[:need] + p


@torch.no_grad()
def main():
    _ensure_tokenizer_deps()
    md = str(C.MODEL_DIR)
    tok = load_qwen4_tokenizer(md)
    # baselines from frozen previous experiments
    b127 = [json.loads(l) for l in open(C.ROOT / 'exp_opt/exp_opt127/results/step2_engine_bench127.jsonl') if l.strip()]
    base_k0 = next(r for r in b127 if r.get('ctx') == 128 and r.get('kv_dtype') == 'bf16')['graph']['wall_tok_s']
    b137 = [json.loads(l) for l in open(C.ROOT / 'exp_opt/exp_opt137/results/step2_b4prefill137.jsonl') if l.strip()]
    base_b4 = next(r for r in b137 if r.get('kind') == 'b4reg137' and r.get('ckpt') == 'v127')['aggregate_tok_s']
    p127 = [json.loads(l) for l in open(C.ROOT / 'exp_opt/exp_opt127/results/step2_prefill127.jsonl') if l.strip()]
    base_pre = next(r for r in p127 if r.get('kind') == 'step2_prefill_bench127' and r.get('ntok') == 2048)['tok_s']

    # --- K=0 + T=0.6 sampling + 2K prefill ---
    eng = Qwen4Engine(str(C.V127), max_ctx=4096, kv_dtype='bf16', verbose=False,
                      model_dir=md, engram_offload='nvme', offload='none')
    fast_ok = (eng.offload is None)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    ids = make_ctx(tok, PROMPT, 128)
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    for _ in range(8):
        cur = int(eng.get_argmax()); eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
    import statistics
    st = torch.cuda.Event(True); en = torch.cuda.Event(True)
    trial_toks = []; gpu_toks = []
    for trial in range(3):
        t0 = time.perf_counter(); gpu = 0.0
        for _ in range(128):
            cur = int(eng.get_argmax())
            eng.pre_step(cur)
            st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
            gpu += st.elapsed_time(en)
        wall = time.perf_counter() - t0
        trial_toks.append(128 / wall); gpu_toks.append(1000.0 * 128 / gpu)
    k0_tok = statistics.median(trial_toks)
    wall = 128 / k0_tok
    gpu = 128 * 1000.0 / statistics.median(gpu_toks)
    reg0 = (base_k0 - k0_tok) / base_k0 * 100.0
    rec0 = dict(kind='none_q4_k0_143', ckpt='v127', offload_none_fast_path=fast_ok,
                graph_type=type(eng.graph).__name__, tok_s=round(k0_tok, 3),
                gpu_tok_s=round(1000.0 * 128 / gpu, 3), baseline_tok_s=round(base_k0, 3),
                regression_pct=round(reg0, 3), pass_zero_regression=bool(reg0 <= 1.0 and fast_ok),
                tokens=128, wall_s=round(wall, 4), load_s=eng.load_s,
                trial_tok_s=[round(x, 3) for x in trial_toks])
    C.append(OUT, rec0); print('[none q4 k0]', rec0, flush=True)

    # T=0.6 top_p=0.95 sampled path (16 tokens with fixed seed)
    from welq.engine.spec_sampling import sample_next_token
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    torch.manual_seed(1234)
    cur = int(eng.get_argmax()); gen = []
    for _ in range(16):
        gen.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        cur = int(sample_next_token(eng.logits, 0.6, 0.95, 0))
    rec_s = dict(kind='none_q4_t06_143', ckpt='v127', temperature=0.6, top_p=0.95,
                 top_k=0, tokens=gen, n=16, pass_sample=bool(all(0 <= x < eng.V for x in gen)))
    C.append(OUT, rec_s); print('[none q4 t06]', rec_s, flush=True)

    # 2K prefill (fresh engine with fp32 KV to match exp127 prefill baseline)
    del eng; gc.collect(); torch.cuda.empty_cache()
    engp = Qwen4Engine(str(C.V127), max_ctx=4096, kv_dtype='fp32', verbose=False,
                       model_dir=md, engram_offload='nvme', offload='none')
    engp.reset_state()
    ids2k = make_ctx(tok, PROMPT, 2048)
    # warm lazy prefill scratch then measure fresh state
    engp.prefill_chunked(ids2k, chunk_size=256); torch.cuda.synchronize()
    engp.reset_state(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); engp.prefill_chunked(ids2k, chunk_size=256); torch.cuda.synchronize()
    tp = time.perf_counter() - t0
    pre_tok = 2048 / tp
    regp = (base_pre - pre_tok) / base_pre * 100.0
    recp = dict(kind='none_q4_prefill2k_143', ckpt='v127', chunk=256, tokens=2048,
                tok_s=round(pre_tok, 2), time_s=round(tp, 4),
                baseline_tok_s=round(base_pre, 2), regression_pct=round(regp, 3),
                pass_zero_regression=bool(regp <= 1.0),
                peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
    C.append(OUT, recp); print('[none q4 prefill]', recp, flush=True)

    # B=4 continuous batch
    del engp; gc.collect(); torch.cuda.empty_cache()
    eng = Qwen4Engine(str(C.V127), max_ctx=2048, kv_dtype='bf16', verbose=False,
                      model_dir=md, engram_offload='nvme', offload='none')
    batch = Qwen4Batch(eng, max_batch=4)
    batch.capture_graphs((2, 3, 4))
    idss = [make_ctx(tok, PROMPT, 128) for _ in range(4)]
    cur = []
    for s, ids_s in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids_s, chunk_size=256); torch.cuda.synchronize()
        batch.copy_engine_to_slot(s)
        cur.append(int(eng.get_argmax()))
    for _ in range(16):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:4].detach().cpu().tolist()]
    b4_trials = []
    for trial in range(3):
        t0 = time.perf_counter()
        for _ in range(64):
            batch.step(cur); cur = [int(x) for x in batch.argmax_m[:4].detach().cpu().tolist()]
        wb_t = time.perf_counter() - t0
        b4_trials.append(4 * 64 / wb_t)
    b4_tok = statistics.median(b4_trials)
    wb = 4 * 64 / b4_tok
    reg4 = (base_b4 - b4_tok) / base_b4 * 100.0
    rec4 = dict(kind='none_q4_b4_143', ckpt='v127', B=4, tokens=4 * 64,
                tok_s=round(b4_tok, 3), baseline_tok_s=round(base_b4, 3),
                regression_pct=round(reg4, 3), pass_zero_regression=bool(reg4 <= 1.0),
                wall_s=round(wb, 4), trial_tok_s=[round(x, 3) for x in b4_trials])
    C.append(OUT, rec4); print('[none q4 b4]', rec4, flush=True)
    print('NONE Q4 REGRESSION DONE', flush=True)


if __name__ == '__main__':
    main()
