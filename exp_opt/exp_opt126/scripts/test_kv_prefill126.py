"""exp126 Step3 sanity: prefill vs sequential decode with bf16/fp8 KV cache."""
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

def cmp(a, b):
    a = a.float().reshape(-1).cpu(); b = b.float().reshape(-1).cpu()
    return (float((a @ b) / (a.norm() * b.norm() + 1e-30)),
            float((a - b).norm() / (b.norm() + 1e-30)), float((a - b).abs().max()))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kv-dtype', choices=['fp32', 'bf16', 'fp8'], default='bf16')
    ap.add_argument('--ntok', type=int, default=128)
    ap.add_argument('--gen', type=int, default=8)
    args = ap.parse_args()
    tok = load_qwen4_tokenizer(next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir()))
    ids = tok.encode(TEXT, add_special_tokens=False)[:args.ntok]
    eng = Qwen4Engine(V125, verbose=False, kv_dtype=args.kv_dtype)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    eng.reset_state()
    for t in ids: eng.run_token(int(t), use_graph=True, sync=True)
    ldec = eng.logits.detach().float().cpu().clone()
    gdec = []
    for _ in range(args.gen):
        cur = int(eng.get_argmax()); gdec.append(cur); eng.run_token(cur, use_graph=True, sync=True)
    eng.reset_state(); t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=256); dt = time.perf_counter() - t0
    lpre = eng.logits.detach().float().cpu().clone()
    cos, rel, mx = cmp(lpre, ldec)
    gpre = []
    for _ in range(args.gen):
        cur = int(eng.get_argmax()); gpre.append(cur); eng.run_token(cur, use_graph=True, sync=True)
    match = sum(int(a == b) for a, b in zip(gdec, gpre))
    print(f'kv {args.kv_dtype} ntok {args.ntok} prefill_s {dt:.3f} cos {cos:.9f} rel {rel:.6f} max {mx:.6f} gen {match}/{args.gen}')
    print('gdec', gdec); print('gpre', gpre)

if __name__ == '__main__':
    main()
