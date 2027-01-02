"""exp167 Part A Qwen4 16K prefill production-defaults before/after benchmark."""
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

OUT = ROOT / 'exp_opt/exp_opt167/results/partA_qwen_default167.jsonl'
WORK = ROOT / 'exp_opt/exp_opt167/work/step0'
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
    ap.add_argument('--tier', required=True, choices=['2.25', '3.0'])
    ap.add_argument('--mode', required=True, choices=['before', 'after'])
    ap.add_argument('--reps', type=int, default=2)
    a = ap.parse_args(); tier = a.tier
    for k in ('WELQ_QPF_DENSE_FAST', 'WELQ_QPF_MOE_FAST', 'WELQ_PREFILL_DENSE_TERMS',
              'WELQ_QPF_OSEG', 'WELQ_PREFILL_MAX_PAD', 'WELQ_PF_PAD_16K',
              'WELQ_PREFILL_MAX_SLAB', 'WELQ_PF_DN_STACK_MAX_L'):
        os.environ.pop(k, None)
    if a.mode == 'before':
        os.environ['WELQ_QPF_DENSE_FAST'] = '0'
        os.environ['WELQ_QPF_MOE_FAST'] = '0'
        os.environ['WELQ_PREFILL_DENSE_TERMS'] = '3'
        os.environ['WELQ_QPF_OSEG'] = '1024' if tier == '3.0' else '0'
        cs = 256 if tier == '3.0' else 2048
    else:
        cs = 2048
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt)); tok = load_qwen4_tokenizer(md)
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)][:16384]
    ref = load_file(str(WORK / f'prefill_ref_qwen_{tier}.safetensors'))['logits'].float().cpu()
    eng = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=True, kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()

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
        pa = torch.cuda.max_memory_allocated() / 2**30
        pr = torch.cuda.max_memory_reserved() / 2**30
        return dt, lg, pa, pr

    one()  # warmup
    times = []; lg = None; pa = 0.0; pr = 0.0
    for _ in range(a.reps):
        dt, lg, pa1, pr1 = one()
        times.append(dt); pa = max(pa, pa1); pr = max(pr, pr1)
    ms = statistics.mean(times)
    cos_ref = float(F.cosine_similarity(lg, ref, dim=0).item())
    maxd = float((lg - ref).abs().max().item())
    am = int(lg.argmax().item() == ref.argmax().item())
    cur = int(lg.argmax().item()); g = []
    for _ in range(32):
        g.append(cur); eng.run_token(cur, use_graph=False, sync=True); cur = int(eng.get_argmax())
    gp = WORK / f'prefill_greedy_qwen_{tier}.json'
    gmatch = -1
    if a.mode == 'before':
        gp.write_text(json.dumps({'tier': tier, 'greedy': g}))
    elif gp.exists():
        bg = json.loads(gp.read_text())['greedy']
        gmatch = sum(int(x == y) for x, y in zip(g, bg))
    rec = dict(kind='partA_qwen_default167', tier=tier, mode=a.mode, cs=cs, reps=a.reps,
               mean_s=round(ms, 4), tok_s=round(16384.0 / ms, 2), per_rep=[round(x, 4) for x in times],
               peak_alloc_gib=round(pa, 4), peak_reserved_gib=round(pr, 4),
               cos_vs_step0_ref=round(cos_ref, 8), max_abs_diff_vs_ref=round(maxd, 5),
               argmax_match_ref=am, greedy32_match_before=gmatch,
               rate_expert_counts=getattr(eng, '_rate_expert_counts', {}))
    append(rec)
    print('[qwen default]', json.dumps(rec), flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        with open(OUT, 'a') as f:
            f.write(json.dumps(dict(kind='partA_qwen_default167', error=f'{type(e).__name__}: {str(e)[:180]}',
                                    tb=traceback.format_exc()[-700:]), sort_keys=True) + '\n')
        print('[qwen default] ERR', type(e).__name__, str(e)[:300], flush=True)
        raise
