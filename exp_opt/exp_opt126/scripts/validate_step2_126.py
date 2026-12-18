"""exp126 Step2 validation: prefill-vs-decode parity (chunk 128/256) + 2K/8K throughput/VRAM.
Runs one checkpoint per process; writes JSONL rows to results/step2_prefill126.jsonl."""
import sys, os, argparse, time, json, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer

V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
OUT = ROOT / 'exp_opt/exp_opt126/results/step2_prefill126.jsonl'
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400

def cmp(a, b):
    a = a.detach().float().reshape(-1).cpu(); b = b.detach().float().reshape(-1).cpu()
    return (float((a @ b) / (a.norm() * b.norm() + 1e-30)),
            float((a - b).norm() / (b.norm() + 1e-30)),
            float((a - b).abs().max()))

@torch.no_grad()
def parity(eng, ids, chunk, gen=32):
    # decode reference (single token graph loop)
    eng.reset_state()
    for t in ids:
        eng.run_token(int(t), use_graph=True, sync=True)
    ldec = eng.logits.detach().float().cpu().clone()
    gens_dec = []
    for _ in range(gen):
        cur = int(eng.get_argmax()); gens_dec.append(cur)
        eng.run_token(cur, use_graph=True, sync=True)
    # fresh chunked prefill
    eng.reset_state()
    t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=chunk); dt = time.perf_counter() - t0
    lpre = eng.logits.detach().float().cpu().clone()
    cos, rel, mx = cmp(lpre, ldec)
    arg_ok = bool(int(lpre.argmax()) == int(ldec.argmax()))
    gens_pre = []
    for _ in range(gen):
        cur = int(eng.get_argmax()); gens_pre.append(cur)
        eng.run_token(cur, use_graph=True, sync=True)
    match = sum(int(a == b) for a, b in zip(gens_dec, gens_pre))
    return dict(prefill_s=round(dt, 5), cos=cos, rel_l2=rel, max_abs=mx, argmax_match=arg_ok,
                greedy_match=match, greedy_total=gen, gen_dec=gens_dec, gen_pre=gens_pre)

def bench(eng, ids, chunk):
    eng.reset_state(); eng.prefill_chunked(ids[:64], chunk_size=chunk)  # warmup / kernels
    eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=chunk); dt = time.perf_counter() - t0
    return dict(time_s=round(dt, 4), tok_s=round(len(ids) / dt, 2),
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                tokens=len(ids))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', choices=['v125', 'v121'], required=True)
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    ck = V125 if args.ckpt == 'v125' else V121
    tok = load_qwen4_tokenizer(next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir()))
    ids_all = tok.encode(TEXT, add_special_tokens=False)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); eng = Qwen4Engine(ck, verbose=False)
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    rows = []
    for chunk in (128, 256):
        p = parity(eng, ids_all[:128], chunk, gen=32)
        rec = dict(kind='step2_prefill_parity126', ckpt=args.ckpt, chunk=chunk,
                   ntok=128, kv_dtype=eng.kv_dtype, load_s=round(load_s, 2),
                   cos=p['cos'], rel_l2=p['rel_l2'], max_abs=p['max_abs'],
                   argmax_match=p['argmax_match'], greedy_match=p['greedy_match'],
                   greedy_total=p['greedy_total'], prefill_s=p['prefill_s'],
                   pass_cos=bool(p['cos'] >= 0.9995), pass_rel=bool(p['rel_l2'] <= 0.03),
                   pass_greedy=bool(p['greedy_match'] >= 30),
                   gen_dec=p['gen_dec'], gen_pre=p['gen_pre'])
        rows.append(rec); print(json.dumps(rec, sort_keys=True), flush=True)
        for ntok in (2048, 8192):
            b = bench(eng, ids_all[:ntok], chunk)
            rec = dict(kind='step2_prefill_bench126', ckpt=args.ckpt, chunk=chunk, ntok=ntok,
                       kv_dtype=eng.kv_dtype, **b,
                       pass_speed=bool(b['tok_s'] >= 1000.0))
            rows.append(rec); print(json.dumps(rec, sort_keys=True), flush=True)
    with open(args.out, 'a') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    del eng; gc.collect(); torch.cuda.empty_cache()
    print('STEP2_DONE', args.ckpt, len(rows), flush=True)

if __name__ == '__main__':
    main()
