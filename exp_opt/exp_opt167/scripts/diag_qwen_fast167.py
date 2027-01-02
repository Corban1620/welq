"""exp167 Qwen4 2.25 16K: test MoE single-BF16 fast path + dense term variants."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, statistics, gc, traceback, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

OUT = ROOT / 'exp_opt/exp_opt167/results/diag_qwen_fast167.jsonl'
QCKPT = {
    '2.25': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
    '3.0': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra',
}
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 900


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--ctx', type=int, default=16384)
    ap.add_argument('--head-alias', action='store_true')
    a = ap.parse_args(); tier = a.tier; ctx = a.ctx
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt))
    tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:ctx]
    ref = load_file(str(ROOT / f'exp_opt/exp_opt167/work/step0/prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu() if ctx == 16384 else None
    eng = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=bool(a.head_alias), kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
    torch.cuda.empty_cache()

    def one(dense_terms, moe_fast, oseg=0):
        os.environ['WELQ_PREFILL_DENSE_TERMS'] = str(dense_terms)
        os.environ['WELP_PREFILL_DENSE_TERMS'] = str(dense_terms)
        os.environ['WELQ_QPF_MOE_FAST'] = str(moe_fast)
        os.environ['WELQ_QPF_OSEG'] = str(oseg)
        eng.reset_state(); torch.cuda.synchronize()
        for _ in range(2):
            gc.collect(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=2048, resume=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        lg = eng.logits.detach().float().cpu().clone()
        pa = torch.cuda.max_memory_allocated() / 2**30
        pr = torch.cuda.max_memory_reserved() / 2**30
        return dt, lg, pa, pr

    def greedy32():
        cur = int(eng.logits.argmax().item()); out = []
        for _ in range(32):
            out.append(cur)
            eng.run_token(cur, use_graph=False, sync=True)
            cur = int(eng.get_argmax())
        return out

    variants = [(3, 0, 0), (3, 1, 0), (3, 2, 0), (2, 1, 0), (1, 1, 0), (2, 0, 0), (1, 0, 0)]
    base_dt = None; base_lg = None; base_g = None
    for dense_terms, moe_fast, oseg in variants:
        tag = f'd{dense_terms}_m{moe_fast}_o{oseg}'
        try:
            dt, lg, pa, pr = one(dense_terms, moe_fast, oseg)
            if base_lg is None:
                base_dt = dt; base_lg = lg; base_g = greedy32()
            cos_base = float(F.cosine_similarity(lg, base_lg, dim=0).item())
            maxd = float((lg - base_lg).abs().max().item())
            am = int(lg.argmax().item() == base_lg.argmax().item())
            g = greedy32(); gm = sum(int(x == y) for x, y in zip(g, base_g))
            rec = dict(kind='diag_qwen_fast167', tier=tier, ctx=ctx, head_alias=bool(a.head_alias),
                       tag=tag, dense_terms=dense_terms, moe_fast=moe_fast, oseg=oseg,
                       dt=round(dt, 4), tok_s=round(ctx / dt, 2),
                       speedup_vs_base=round(base_dt / dt, 4),
                       peak_alloc_gib=round(pa, 4), peak_reserved_gib=round(pr, 4),
                       cos_vs_base=round(cos_base, 8), max_abs_diff=round(maxd, 5),
                       argmax_match=am, greedy32_match=gm)
            if ref is not None:
                rec['cos_vs_step0_ref'] = round(float(F.cosine_similarity(lg, ref, dim=0).item()), 8)
            append(rec); print('[diag_fast]', json.dumps(rec), flush=True)
        except Exception as e:
            append(dict(kind='diag_qwen_fast167', tier=tier, ctx=ctx, tag=tag,
                        dense_terms=dense_terms, moe_fast=moe_fast, error=f'{type(e).__name__}: {str(e)[:200]}',
                        tb=traceback.format_exc()[-800:]))
            print('[diag_fast]', tag, 'ERR', type(e).__name__, str(e)[:150], flush=True)
            for _ in range(2):
                gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
