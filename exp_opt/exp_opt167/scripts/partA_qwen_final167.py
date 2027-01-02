"""exp167 Part A Qwen4 16K clean config benchmark (steady-state, repeats, parity vs base)."""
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
import sys, json, time, statistics, gc, argparse, traceback
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

OUT = ROOT / 'exp_opt/exp_opt167/results/partA_qwen_final167.jsonl'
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
    ap.add_argument('--tier', required=True)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--configs', default='')
    a = ap.parse_args(); tier = a.tier
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_prefill16 import get_prefill16_ext
    get_prefill16_ext()  # compile outside timing
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt))
    tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:16384]
    ref = load_file(str(ROOT / f'exp_opt/exp_opt167/work/step0/prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu()
    eng = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=True, kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
    for _ in range(2):
        gc.collect(); torch.cuda.empty_cache()

    # config tuple: tag, dense_terms, moe_fast, oseg, cs, pad, slab
    if tier == '2.25':
        configs = [
            ('base_d3_m0', 3, 0, 0, 2048, None, None),
            ('d3_m1', 3, 1, 0, 2048, None, None),
            ('d3_m2', 3, 2, 0, 2048, None, None),
            ('d2_m1', 2, 1, 0, 2048, None, None),
            ('d2_m2', 2, 2, 0, 2048, None, None),
            ('d1_m1', 1, 1, 0, 2048, None, None),
            ('d2_m1_o8192', 2, 1, 8192, 2048, None, None),
        ]
    else:
        configs = [
            ('base_o1024_cs256_step0cfg', 3, 0, 1024, 256, None, None),
            ('base_single_cs2048', 3, 0, 0, 2048, None, None),
            ('o4096_cs2048_s12_p4096_d3_m0', 3, 0, 4096, 2048, 4096, 12),
            ('o4096_cs2048_s12_p4096_d3_m2', 3, 2, 4096, 2048, 4096, 12),
            ('o4096_cs2048_s12_p4096_d2_m1', 2, 1, 4096, 2048, 4096, 12),
            ('o4096_cs2048_s12_p4096_d2_m2', 2, 2, 4096, 2048, 4096, 12),
            ('o4096_cs1024_s8_p2048_d3_m0', 3, 0, 4096, 1024, 2048, 8),
            ('o4096_cs1024_s8_p2048_d2_m1', 2, 1, 4096, 1024, 2048, 8),
        ]
    if a.configs:
        want = set(a.configs.split(','))
        configs = [c for c in configs if c[0] in want]

    def run_cfg(dense_terms, moe_fast, oseg, cs, pad, slab):
        os.environ['WELQ_PREFILL_DENSE_TERMS'] = str(dense_terms)
        os.environ['WELQ_QPF_MOE_FAST'] = str(moe_fast)
        os.environ['WELQ_QPF_OSEG'] = str(oseg)
        if pad is not None:
            os.environ['WELQ_PREFILL_MAX_PAD'] = str(pad); os.environ['WELQ_PF_PAD_16K'] = str(pad)
        else:
            os.environ.pop('WELQ_PREFILL_MAX_PAD', None); os.environ.pop('WELQ_PF_PAD_16K', None)
        if slab is not None:
            os.environ['WELQ_PREFILL_MAX_SLAB'] = str(slab)
        else:
            os.environ.pop('WELQ_PREFILL_MAX_SLAB', None)
        os.environ.pop('WELQ_PF_DN_STACK_MAX_L', None)
        def one():
            eng.reset_state(); torch.cuda.synchronize()
            for _ in range(2):
                gc.collect(); torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            eng.prefill_chunked(ids, chunk_size=cs, resume=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lg = eng.logits.detach().float().cpu().clone()
            return dt, lg, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30
        # warmup (also builds slab buffers for this config)
        one()
        dts = []; lg = None; pa = 0.0; pr = 0.0
        for _ in range(a.reps):
            dt, lg, pa1, pr1 = one()
            dts.append(dt); pa = max(pa, pa1); pr = max(pr, pr1)
        return statistics.mean(dts), dts, lg, pa, pr

    def greedy32():
        cur = int(eng.logits.argmax().item()); out = []
        for _ in range(32):
            out.append(cur); eng.run_token(cur, use_graph=False, sync=True); cur = int(eng.get_argmax())
        return out

    base_lg = None; base_g = None; base_dt = None
    for tag, dense_terms, moe_fast, oseg, cs, pad, slab in configs:
        try:
            ms, dts, lg, pa, pr = run_cfg(dense_terms, moe_fast, oseg, cs, pad, slab)
            if base_lg is None:
                base_dt = ms; base_lg = lg; base_g = greedy32()
            cos_base = float(F.cosine_similarity(lg, base_lg, dim=0).item())
            cos_ref = float(F.cosine_similarity(lg, ref, dim=0).item())
            maxd = float((lg - base_lg).abs().max().item())
            g = greedy32(); gm = sum(int(x == y) for x, y in zip(g, base_g))
            rec = dict(kind='partA_qwen_final167', tier=tier, tag=tag, dense_terms=dense_terms,
                       moe_fast=moe_fast, oseg=oseg, cs=cs, pad=pad, slab=slab, reps=a.reps,
                       mean_s=round(ms, 4), tok_s=round(16384.0 / ms, 2), per_rep=dts,
                       speedup_vs_base=round(base_dt / ms, 4) if base_dt else None,
                       gain_vs_base_pct=round((base_dt / ms - 1.0) * 100.0, 2) if base_dt else None,
                       peak_alloc_gib=round(pa, 4), peak_reserved_gib=round(pr, 4),
                       cos_vs_base=round(cos_base, 8), cos_vs_step0_ref=round(cos_ref, 8),
                       max_abs_logit_diff_vs_base=round(maxd, 5),
                       argmax_match_base=int(lg.argmax().item() == base_lg.argmax().item()),
                       greedy32_match_base=gm)
            append(rec)
            print('[qwen final]', json.dumps(rec), flush=True)
        except Exception as e:
            append(dict(kind='partA_qwen_final167', tier=tier, tag=tag, error=f'{type(e).__name__}: {str(e)[:180]}',
                        tb=traceback.format_exc()[-700:]))
            print('[qwen final]', tag, 'ERR', type(e).__name__, str(e)[:150], flush=True)
            for _ in range(2):
                gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
