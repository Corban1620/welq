"""Find which Part A Qwen change shifts 16K logits vs Step 0 saved reference."""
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

OUT = ROOT / 'exp_opt/exp_opt167/results/diag_qwen_parity167.jsonl'
QCKPT = {'2.25': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
         '3.0': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra'}
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 900


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', default='2.25'); a = ap.parse_args()
    tier = a.tier
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt)); tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:16384]
    ref = load_file(str(ROOT / f'exp_opt/exp_opt167/work/step0/prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu()
    eng = Qwen4Engine(str(ckpt), max_ctx=16384, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=(tier == '3.0'), kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
    torch.cuda.empty_cache()
    cfgs = [
        ('current', dict()),
        ('oldQB', dict(WELQ_PF_QSA_QB='-1')),
        ('oldQB_slab8', dict(WELQ_PF_QSA_QB='-1', WELQ_PREFILL_MAX_SLAB='8')),
        ('oldQB_slab8_pad2048', dict(WELQ_PF_QSA_QB='-1', WELQ_PREFILL_MAX_SLAB='8', WELQ_PREFILL_MAX_PAD='2048', WELQ_PF_PAD_16K='2048')),
        ('oldQB_slab8_pad2048_dnl2048', dict(WELQ_PF_QSA_QB='-1', WELQ_PREFILL_MAX_SLAB='8', WELQ_PREFILL_MAX_PAD='2048', WELQ_PF_PAD_16K='2048', WELQ_PF_DN_STACK_MAX_L='2048')),
        ('allold_headalias_false', dict(WELQ_PF_QSA_QB='-1', WELQ_PREFILL_MAX_SLAB='8', WELQ_PREFILL_MAX_PAD='2048', WELQ_PF_PAD_16K='2048', WELQ_PF_DN_STACK_MAX_L='2048')),
    ]
    for tag, env in cfgs:
        for k in ('WELQ_PF_QSA_QB', 'WELQ_PREFILL_MAX_SLAB', 'WELQ_PREFILL_MAX_PAD', 'WELQ_PF_PAD_16K', 'WELQ_PF_DN_STACK_MAX_L'):
            os.environ.pop(k, None)
        os.environ.update(env)
        try:
            eng.reset_state(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter(); eng.prefill_chunked(ids, chunk_size=2048, resume=False); torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lg = eng.logits.detach().float().cpu().clone()
            cos = float(F.cosine_similarity(lg, ref, dim=1).item()) if ref.ndim > 1 else float(F.cosine_similarity(lg, ref.reshape(-1), dim=0).item())
            maxd = float((lg - ref).abs().max().item())
            rec = dict(kind='diag_qwen_parity167', tier=tier, tag=tag, env=env, dt=round(dt, 4),
                       tok_s=round(16384.0 / dt, 2), cos_vs_step0_ref=round(cos, 8),
                       max_abs_diff_vs_step0_ref=round(maxd, 5),
                       argmax_match=int(lg.argmax().item() == ref.argmax().item()),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
            with open(OUT, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
            print('[qwen parity]', json.dumps(rec), flush=True)
        except Exception as e:
            print('[qwen parity]', tag, 'ERR', type(e).__name__, str(e)[:130], flush=True)
            for _ in range(2):
                gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
