"""exp126 Step3 probe: run v125 engine with bf16 or fp8 KV cache at ctx=2048,
save ctx logits, 32-step greedy trajectory, first-step logits and committed KV cache."""
import sys, os, argparse, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kv', choices=['bf16', 'fp8'], required=True)
    ap.add_argument('--ctx', type=int, default=2048)
    ap.add_argument('--gen', type=int, default=32)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    tok = load_qwen4_tokenizer(next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir()))
    ids = tok.encode(TEXT, add_special_tokens=False)[:args.ctx]
    t0 = time.perf_counter()
    eng = Qwen4Engine(V125, verbose=False, kv_dtype=args.kv)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=256); pre_s = time.perf_counter() - t0
    logits = eng.logits.detach().float().cpu().clone()
    # committed KV cache (dequantized to f16) right after prefill
    kv_blocks = []
    for lay in eng.layers:
        if lay['type'] != 'qsa': continue
        n = min(args.ctx, eng.max_ctx)
        if args.kv == 'bf16':
            k = lay['kcache'][:n].view(torch.bfloat16).float()
            v = lay['vcache'][:n].view(torch.bfloat16).float()
        else:
            k = (lay['kcache'][:n].view(torch.float8_e4m3fn).float()
                 * lay['kscale'][:n, :, None])
            v = (lay['vcache'][:n].view(torch.float8_e4m3fn).float()
                 * lay['vscale'][:n, :, None])
        kv_blocks.append(torch.cat((k.reshape(-1), v.reshape(-1))).to(torch.float16).cpu())
    kv = torch.cat(kv_blocks)
    del kv_blocks
    toks = []; steps = []
    for _ in range(args.gen):
        cur = int(eng.get_argmax()); toks.append(cur)
        eng.run_token(cur, use_graph=True, sync=True)
        steps.append(eng.logits.detach().float().cpu().clone())
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    torch.save(dict(kv_dtype=args.kv, ctx=args.ctx, logits=logits, toks=toks,
                    step_logits=torch.stack(steps), kv_cache_f16=kv,
                    prefill_s=pre_s, load_s=load_s, peak_alloc_gib=peak_alloc,
                    peak_reserved_gib=peak_res, argmax_ctx=int(logits.argmax())), args.out)
    print('saved', args.out, 'prefill_s', round(pre_s, 3), 'toks', toks[:8], flush=True)

if __name__ == '__main__':
    main()
