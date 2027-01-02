"""Focused Qwen4 16K prefill tuning: MoE slab pad/packing, HC tile, attn sc, outer oseg."""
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

OUT = ROOT / 'exp_opt/exp_opt167/results/partA_qwen_tune2_167.jsonl'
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
def tune(tier):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    import welq.engine.qwen4_prefill as qpf
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt))
    tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:16384]
    ref = load_file(str(ROOT / f'exp_opt/exp_opt167/work/step0/prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu()
    eng = Qwen4Engine(str(ckpt), max_ctx=16384, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=True, kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
    torch.cuda.empty_cache()

    def run_cfg(oseg, cs, pad, slab, pr, tile, sc, nrep=2):
        os.environ['WELQ_PREFILL_MAX_PAD'] = str(pad)
        os.environ['WELQ_PREFILL_MAX_SLAB'] = str(slab)
        os.environ['WELQ_PF_PAD_16K'] = str(pad)
        os.environ['WELQ_PF_HC_TILE'] = str(tile)
        os.environ['WELQ_PF_ATTN_SC'] = str(sc)
        os.environ['WELQ_PF_DN_STACK_MAX_L'] = '16384'
        qpf._MOE_PACK_RATIO = float(pr)
        def _one():
            eng.reset_state(); torch.cuda.synchronize()
            for _ in range(2):
                gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            pos = 0
            while pos < len(ids):
                e = min(len(ids), pos + oseg)
                eng.prefill_chunked(ids[pos:e], chunk_size=cs, resume=(pos > 0))
                pos = e
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lg = eng.logits.detach().float().clone()
            pa = torch.cuda.max_memory_allocated() / 2**30
            prm = torch.cuda.max_memory_reserved() / 2**30
            return dt, lg, pa, prm
        # warmup once (untimed) for slab buffer shapes
        dt0, lg, pa, prm = _one()
        times = [dt0]; cos = float(F.cosine_similarity(lg.detach().float().cpu(), ref, dim=0).item())
        am = int(lg.argmax().item() == ref.argmax().item())
        for _ in range(nrep):
            dt, lg, pa, prm = _one()
            times.append(dt)
        return statistics.mean(times), lg, pa, prm, cos, am

    if tier == '2.25':
        configs = [
            ('base_equiv_s16', 16384, 2048, 4096, 16, 1.25, 1024, 2048),
            ('p4096_s16_pr2_t2048', 16384, 2048, 4096, 16, 2.0, 2048, 2048),
            ('p8192_s16_pr2_t2048', 16384, 2048, 8192, 16, 2.0, 2048, 2048),
            ('p8192_s24_pr2_t2048', 16384, 2048, 8192, 24, 2.0, 2048, 2048),
            ('p16384_s24_pr2_t2048', 16384, 2048, 16384, 24, 2.0, 2048, 2048),
            ('p16384_s24_pr3_t2048', 16384, 2048, 16384, 24, 3.0, 2048, 2048),
            ('p8192_s24_pr3_t2048_sc4096', 16384, 2048, 8192, 24, 3.0, 2048, 4096),
            ('p16384_s24_pr3_t2048_sc4096', 16384, 2048, 16384, 24, 3.0, 2048, 4096),
            ('o8192_p8192_s24_pr3_sc4096', 8192, 2048, 8192, 24, 3.0, 2048, 4096),
            ('p8192_s32_pr2_t2048', 16384, 2048, 8192, 32, 2.0, 2048, 2048),
        ]
    else:
        configs = [
            ('base_o1024_cs256', 1024, 256, 4096, 16, 1.25, 1024, 2048),
            ('o4096_p4096_s16_pr1.25', 4096, 2048, 4096, 16, 1.25, 1024, 2048),
            ('o4096_p4096_s12_pr1.25', 4096, 2048, 4096, 12, 1.25, 1024, 2048),
            ('o4096_p8192_s16_pr2_t2048', 4096, 2048, 8192, 16, 2.0, 2048, 2048),
            ('o8192_p4096_s12_pr1.25', 8192, 2048, 4096, 12, 1.25, 1024, 2048),
            ('o8192_p4096_s16_pr2_t2048', 8192, 2048, 4096, 16, 2.0, 2048, 2048),
            ('o8192_p8192_s12_pr2_t2048', 8192, 2048, 8192, 12, 2.0, 2048, 2048),
            ('o16384_p4096_s12_pr2_t2048', 16384, 2048, 4096, 12, 2.0, 2048, 2048),
            ('o16384_p4096_s16_pr2_t1024', 16384, 2048, 4096, 16, 2.0, 1024, 2048),
            ('o8192_p8192_s16_pr2_t2048', 8192, 2048, 8192, 16, 2.0, 2048, 2048),
        ]
    for tag, oseg, cs, pad, slab, pr, tile, sc in configs:
        try:
            ms, lg, pa, prm, cos, am = tune.run if False else run_cfg(oseg, cs, pad, slab, pr, tile, sc, nrep=2)
            ts = 16384.0 / ms
            rec = dict(kind='partA_qwen_tune2_167', tier=tier, tag=tag, oseg=oseg, cs=cs, pad=pad, slab=slab,
                       pr=pr, tile=tile, sc=sc, mean_s=round(ms, 4), tok_s=round(ts, 2),
                       peak_alloc_gib=round(pa, 4), peak_reserved_gib=round(prm, 4),
                       cos=round(cos, 7), am_match=am)
            append(rec)
            print(f'[qwen tune2 {tier}] {tag}: {ms:.4f}s {ts:.1f} tok/s peakA {pa:.3f} peakR {prm:.3f} cos {cos:.6f} am {am}', flush=True)
        except Exception as e:
            append(dict(kind='partA_qwen_tune2_167', tier=tier, tag=tag, error=f'{type(e).__name__}: {str(e)[:160]}', tb=traceback.format_exc()[-900:]))
            print(f'[qwen tune2 {tier}] {tag} ERROR {type(e).__name__}: {str(e)[:100]}', flush=True)
            gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True)
    a = ap.parse_args()
    tune(a.tier)


if __name__ == '__main__':
    main()
