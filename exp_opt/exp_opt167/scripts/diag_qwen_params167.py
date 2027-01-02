"""exp167 Qwen4 16K parameter diagnostics: head_alias, dense terms, timings, logits cos."""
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

OUT = ROOT / 'exp_opt/exp_opt167/results/diag_qwen_params167.jsonl'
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
    a = ap.parse_args(); tier = a.tier
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt))
    tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:16384]
    ref = load_file(str(ROOT / f'exp_opt/exp_opt167/work/step0/prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu()
    eng = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=False, kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
    torch.cuda.empty_cache()

    def one(dense_terms, dnl='16384', pad=None, sc=None, oseg=None):
        os.environ['WELQ_PREFILL_DENSE_TERMS'] = str(dense_terms)
        os.environ['WELQ_PF_DN_STACK_MAX_L'] = str(dnl)
        if pad is not None:
            os.environ['WELQ_PREFILL_MAX_PAD'] = str(pad)
        if sc is not None:
            os.environ['WELQ_PF_ATTN_SC'] = str(sc)
        if oseg is not None:
            os.environ['WELQ_QPF_OSEG'] = str(oseg)
        eng.reset_state(); torch.cuda.synchronize()
        for _ in range(2):
            gc.collect(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=2048, resume=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        lg = eng.logits.detach().float().clone()
        pa = torch.cuda.max_memory_allocated() / 2**30
        pr = torch.cuda.max_memory_reserved() / 2**30
        return dt, lg, pa, pr

    # baseline run (3 terms, canonical)
    dt0, lg0, pa0, pr0 = one(3)
    lg0 = lg0.detach().float().cpu()
    print(f'[{tier}] base3: {dt0:.4f}s peakA {pa0:.3f} peakR {pr0:.3f}', flush=True)
    g0 = []
    eng.reset_state(); one(3)
    cur = int(eng.logits.argmax().item())
    for _ in range(32):
        g0.append(cur); eng.run_token(cur, use_graph=False, sync=True); cur = int(eng.get_argmax())

    for tag, dense_terms, extra in [
        ('terms2', 2, {}), ('terms1', 1, {}),
        ('terms3_plain_again', 3, {}),
        ('terms2_dnl2048', 2, dict(dnl='2048')),
        ('terms1_dnl2048', 1, dict(dnl='2048')),
    ]:
        try:
            dt, lg, pa, pr = one(dense_terms, **extra)
            lg_cpu = lg.detach().float().cpu()
            cos = float(F.cosine_similarity(lg_cpu, ref, dim=0).item())
            cos0 = float(F.cosine_similarity(lg_cpu, lg0, dim=0).item())
            am_ref = int(lg.argmax().item() == ref.argmax().item())
            am0 = int(lg.argmax().item() == lg0.argmax().item())
            maxd = float((lg_cpu - lg0).abs().max().item())
            rec = dict(kind='diag_qwen_params167', tier=tier, tag=tag, dense_terms=dense_terms,
                       extra=extra, dt=round(dt, 4), tok_s=round(16384.0 / dt, 2),
                       peak_alloc_gib=round(pa, 4), peak_reserved_gib=round(pr, 4),
                       cos_vs_step0_ref=round(cos, 7), cos_vs_base3=round(cos0, 7),
                       argmax_match_ref=am_ref, argmax_match_base3=am0,
                       max_abs_logit_diff_vs_base3=round(maxd, 5))
            append(rec); print('[diag_qwen]', rec, flush=True)
        except Exception as e:
            append(dict(kind='diag_qwen_params167', tier=tier, tag=tag, error=str(e)[:150],
                        tb=traceback.format_exc()[-500:]))
            print('[diag_qwen]', tag, 'ERR', e, flush=True)
            gc.collect(); torch.cuda.empty_cache()

    # head_alias comparison: free primary engine first to avoid overlapping 14GB engines
    lg0_cpu = lg0
    try:
        eng.close()
    except Exception:
        pass
    del eng
    gc.collect(); torch.cuda.empty_cache()
    try:
        eng2 = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                           model_dir=str(md), engram_offload='ram',
                           prefill_head_alias=True, kv_vram_fraction=1.0)
        eng2.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); eng2.prefill_chunked(ids, chunk_size=2048, resume=False); torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        lg = eng2.logits.detach().float().cpu().clone()
        cos = float(F.cosine_similarity(lg, ref, dim=0).item())
        cos0 = float(F.cosine_similarity(lg, lg0_cpu, dim=0).item())
        rec = dict(kind='diag_qwen_params167', tier=tier, tag='head_alias_true', dense_terms=3,
                   dt=round(dt, 4), tok_s=round(16384.0 / dt, 2),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                   cos_vs_step0_ref=round(cos, 7), cos_vs_base3=round(cos0, 7),
                   argmax_match_ref=int(lg.argmax().item() == ref.argmax().item()),
                   max_abs_logit_diff_vs_base3=round(float((lg - lg0_cpu).abs().max().item()), 5))
        append(rec); print('[diag_qwen]', rec, flush=True)
        del eng2; gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        append(dict(kind='diag_qwen_params167', tier=tier, tag='head_alias_true', error=str(e)[:200]))
        print('[diag_qwen] head_alias ERR', e, flush=True)


if __name__ == '__main__':
    main()
