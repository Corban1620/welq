"""exp167 Qwen4 FP16 single-term fast paths correctness/speed probe."""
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
import sys, json, time, gc, argparse, traceback
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

OUT = ROOT / 'exp_opt/exp_opt167/results/diag_qwen_f16_167.jsonl'
QCKPT = {'2.25': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
         '3.0': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra'}
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 900


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', default='2.25'); ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--tags', default=''); ap.add_argument('--oseg', type=int, default=0)
    a = ap.parse_args(); tier = a.tier; ctx = a.ctx
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_prefill16 import get_prefill16_ext
    get_prefill16_ext()
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt)); tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:ctx]
    ref = None
    if ctx == 16384:
        ref = load_file(str(ROOT / f'exp_opt/exp_opt167/work/step0/prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu()
    eng = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=True, kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()

    cfgs = [
        ('base', 0, 3, 0),
        ('moe_f16', 0, 3, 3),
        ('dense_f16', 1, 3, 0),
        ('both_f16', 1, 3, 3),
    ]
    if a.tags:
        want = set(a.tags.split(','))
        cfgs = [c for c in cfgs if c[0] in want]
    base_lg = None; base_dt = None; base_g = None
    for tag, dense_fast, dense_terms, moe_fast in cfgs:
        os.environ['WELQ_QPF_DENSE_FAST'] = str(dense_fast)
        os.environ['WELQ_PREFILL_DENSE_TERMS'] = str(dense_terms)
        os.environ['WELQ_QPF_MOE_FAST'] = str(moe_fast)
        os.environ['WELQ_QPF_OSEG'] = str(a.oseg)
        try:
            def one():
                eng.reset_state(); torch.cuda.synchronize()
                for _ in range(2): gc.collect(); torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=2048, resume=False); torch.cuda.synchronize()
                return time.perf_counter() - t0, eng.logits.detach().float().cpu().clone()
            one()  # warm buffers
            dt, lg = one()
            if base_lg is None and tag == 'base':
                base_lg, base_dt = lg, dt
                cur = int(eng.logits.argmax().item()); base_g = []
                for _ in range(32):
                    base_g.append(cur); eng.run_token(cur, use_graph=False, sync=True); cur = int(eng.get_argmax())
            if base_lg is not None:
                cos = float(F.cosine_similarity(lg, base_lg, dim=0).item())
                maxd = float((lg - base_lg).abs().max().item())
                cur = int(eng.logits.argmax().item()); g = []
                for _ in range(32):
                    g.append(cur); eng.run_token(cur, use_graph=False, sync=True); cur = int(eng.get_argmax())
                gm = sum(int(x == y) for x, y in zip(g, base_g))
                am = int(lg.argmax().item() == base_lg.argmax().item())
            else:
                cos = 0.0; maxd = 0.0; gm = -1; am = int(lg.argmax().item() == ref.argmax().item()) if ref is not None else -1
                if ref is not None:
                    cos = float(F.cosine_similarity(lg, ref, dim=0).item())
                    maxd = float((lg - ref).abs().max().item())
            rec = dict(kind='diag_qwen_f16_167', tier=tier, ctx=ctx, tag=tag, dense_fast=dense_fast,
                       dense_terms=dense_terms, moe_fast=moe_fast, dt=round(dt, 4),
                       tok_s=round(ctx / dt, 2),
                       speedup_vs_base=round(base_dt / dt, 4) if base_dt else None,
                       gain_pct=round((base_dt / dt - 1.0) * 100.0, 2) if base_dt else None,
                       peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                       cos_vs_base=round(cos, 8), max_abs_diff=round(maxd, 5),
                       argmax_match=am,
                       greedy32_match=gm)
            if ref is not None:
                rec['cos_vs_step0_ref'] = round(float(F.cosine_similarity(lg, ref, dim=0).item()), 8)
            with open(OUT, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
            print('[qwen f16]', json.dumps(rec), flush=True)
        except Exception as e:
            with open(OUT, 'a') as f:
                f.write(json.dumps(dict(kind='diag_qwen_f16_167', tier=tier, ctx=ctx, tag=tag,
                                        error=f'{type(e).__name__}: {str(e)[:180]}',
                                        tb=traceback.format_exc()[-700:])) + '\n')
            print('[qwen f16]', tag, 'ERR', type(e).__name__, str(e)[:150], flush=True)
            for _ in range(2): gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
