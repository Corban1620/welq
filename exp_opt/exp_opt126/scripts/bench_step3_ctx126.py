"""exp126 Step3: max_ctx=32768 + FP8 KV cache long-context prefill + live HIP graph decode bench."""
import sys, os, argparse, time, json, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
OUT = ROOT / 'exp_opt/exp_opt126/results/step3_maxctx126.jsonl'
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 1000

def run_graph_loop(eng, n=128):
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter(); gpu = 0.0; pre = 0.0
    for _ in range(n):
        cur = eng.get_argmax()
        a = time.perf_counter(); eng.pre_step(cur); b = time.perf_counter(); pre += (b - a) * 1e6
        st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(tokens=n, wall_s=round(wall, 4), wall_tok_s=round(n / wall, 2),
                gpu_ms_per_tok=round(gpu / n, 4), gpu_tok_s=round(1000.0 * n / gpu, 2),
                pre_us=round(pre / n, 2))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ctxs', default='16384,32768')
    ap.add_argument('--out', default=str(OUT)); ap.add_argument('--max-ctx', type=int, default=32768)
    ap.add_argument('--chunk', type=int, default=256); ap.add_argument('--gen', type=int, default=128)
    ap.add_argument('--kv-dtype', default='fp8')
    args = ap.parse_args()
    tok = load_qwen4_tokenizer(next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir()))
    ids_all = tok.encode(TEXT, add_special_tokens=False)
    assert len(ids_all) >= args.max_ctx, len(ids_all)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); eng = Qwen4Engine(V125, verbose=False, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype)
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    print('loaded', round(load_s, 2), 's max_ctx', args.max_ctx, 'kv', args.kv_dtype, flush=True)
    for ctx in [int(x) for x in args.ctxs.split(',')]:
        eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); eng.prefill_chunked(ids_all[:ctx], chunk_size=args.chunk); pre_s = time.perf_counter() - t0
        peak_pre_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_pre_res = torch.cuda.max_memory_reserved() / 2**30
        arg0 = int(eng.get_argmax())
        for _ in range(8):
            cur = int(eng.get_argmax()); eng.run_token(cur, use_graph=True, sync=True)
        g = run_graph_loop(eng, n=args.gen)
        pos_after = int(eng.pos.item()); kv_after = int(eng.kv_len.item())
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        rec = dict(kind='step3_maxctx126', ckpt='v125', max_ctx=args.max_ctx, ctx=ctx, kv_dtype=args.kv_dtype,
                   load_s=round(load_s, 2), prefill_s=round(pre_s, 4),
                   prefill_tok_s=round(ctx / pre_s, 2),
                   prefill_peak_alloc_gib=round(peak_pre_alloc, 4),
                   prefill_peak_reserved_gib=round(peak_pre_res, 4),
                   peak_alloc_gib=round(peak_alloc, 4), peak_reserved_gib=round(peak_res, 4),
                   pass_vram=bool(peak_alloc <= 15.2 and peak_res <= 15.2),
                   argmax_after_prefill=arg0, pos_after=pos_after, kv_after=kv_after,
                   dynamic_pos_ok=bool(pos_after == ctx + 8 + args.gen),
                   graph=g)
        with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        print(json.dumps(rec, sort_keys=True), flush=True)
        gc.collect()
    print('STEP3_MAXCTX_DONE', flush=True)

if __name__ == '__main__':
    main()
