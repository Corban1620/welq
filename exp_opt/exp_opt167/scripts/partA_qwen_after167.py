"""exp167 Part A Qwen4 16K after benchmark + clean isolated-engine baseline comparison."""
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

import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partA_qwen_after167.jsonl'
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
def run_method(tier, method, ctx):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]; md = resolve_model_dir(str(ckpt))
    tok = load_qwen4_tokenizer(md)
    ids_all = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)]
    ids = ids_all[:ctx]
    head_alias = (tier == '3.0')
    eng = Qwen4Engine(str(ckpt), max_ctx=16640, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=head_alias, kv_vram_fraction=1.0)

    def single():
        torch.cuda.synchronize(); t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=2048, resume=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, eng.logits.detach().float().clone()

    def outer():
        oseg = 1024 if tier == '3.0' else 8192
        cs = 256 if tier == '3.0' else min(8192, oseg)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        pos = 0
        while pos < len(ids):
            e = min(len(ids), pos + oseg)
            eng.prefill_chunked(ids[pos:e], chunk_size=cs, resume=(pos > 0))
            pos = e
        torch.cuda.synchronize()
        return time.perf_counter() - t0, eng.logits.detach().float().clone()

    fn = single if method == 'single' else outer
    # standard warmup from reset state
    eng.prefill_chunked(ids_all[:128], chunk_size=256); torch.cuda.synchronize()
    eng.reset_state(); fn(); torch.cuda.synchronize(); eng.reset_state()
    times = []; prs = []; pas = []; lg = None
    err = None
    for _ in range(3):
        eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        try:
            dt, lg = fn()
        except Exception as ex:
            err = f'{type(ex).__name__}: {str(ex)[:140]}'
            break
        times.append(dt)
        prs.append(torch.cuda.max_memory_reserved() / 2**30)
        pas.append(torch.cuda.max_memory_allocated() / 2**30)
    res = None
    if err is None:
        eng.reset_state(); _, lg_ref = fn()
        res = dict(mean_s=round(statistics.mean(times), 4),
                   tok_s=round(ctx / statistics.mean(times), 2),
                   lg=lg_ref.cpu(),
                   peak_alloc_gib=round(max(pas), 4), peak_reserved_gib=round(max(prs), 4),
                   greedy_ids=None)
        # greedy 32 after fresh prefill (reset pos to prompt length so decode graph not needed)
        cur = int(lg_ref.argmax().item()); gt = []
        for _ in range(32):
            gt.append(cur); eng.run_token(cur, use_graph=False, sync=True)
            cur = int(eng.get_argmax())
        res['greedy32'] = gt
        res['greedy_ids'] = gt
    # cleanup engine + tensors cleanly before next isolated method
    try:
        eng.close()
    except Exception:
        pass
    del eng
    gc.collect(); torch.cuda.empty_cache()
    return res, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.25', '3.0'])
    a = ap.parse_args(); tier = a.tier
    # Step 0 baseline mean from step0 summary jsonl
    s0_rows = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt167/results/step0_profile167.jsonl') if l.strip()]
    for ctx in (16384, 2048):
        base_mode = 'outer' if tier == '3.0' else 'single'
        b, berr = run_method(tier, base_mode, ctx)
        # Also measure after running the baseline method on optimized code (in-process repeat uses fresh engine above)
        base_sum = [r for r in s0_rows if r.get('kind') == 'qwen_prefill_summary167'
                    and r.get('phase') == 'step0' and r.get('tier') == tier and r.get('ctx') == ctx]
        s0_mean_s = base_sum[-1]['mean_s'] if base_sum else (b['mean_s'] if b else None)
        s0_tok_s = base_sum[-1]['mean_tok_s'] if base_sum else (b['tok_s'] if b else None)
        # after baseline mode on modified code (clean isolated engine)
        am_b, err_ob = run_method(tier, base_mode, ctx)
        if am_b and s0_tok_s:
            append(dict(kind='partA_qwen_same_mode_after167', tier=tier, ctx=ctx,
                        mode=base_mode, before_mean_s=s0_mean_s, after_mean_s=am_b['mean_s'],
                        before_tok_s=s0_tok_s, after_tok_s=am_b['tok_s'],
                        ratio=round(am_b['tok_s'] / s0_tok_s, 4),
                        gain_pct=round((am_b['tok_s'] / s0_tok_s - 1.0) * 100.0, 2),
                        peak_alloc_gib=am_b['peak_alloc_gib'], peak_reserved_gib=am_b['peak_reserved_gib']))
            print(f'[partA qwen same-mode {tier}] ctx={ctx} {base_mode} before {s0_tok_s:.1f} -> after {am_b["tok_s"]:.1f} gain {(am_b["tok_s"]/s0_tok_s-1)*100:.1f}% peakR {am_b["peak_reserved_gib"]:.3f}', flush=True)
        # after single call
        am_s, err_s = run_method(tier, 'single', ctx)
        if am_s and b and base_mode == 'outer' and ctx == 16384:
            cos = float(torch.nn.functional.cosine_similarity(am_s['lg'].reshape(1, -1), b['lg'].reshape(1, -1)).item())
            gm = sum(1 for x, y in zip(am_s['greedy32'], b['greedy32']) if x == y)
        elif am_s and b:
            cos = float(torch.nn.functional.cosine_similarity(am_s['lg'].reshape(1, -1), b['lg'].reshape(1, -1)).item())
            gm = sum(1 for x, y in zip(am_s['greedy32'], b['greedy32']) if x == y) if am_s['greedy32'] and b['greedy32'] else None
        else:
            cos = None; gm = None
        if am_s:
            append(dict(kind='partA_qwen_single_after167', tier=tier, ctx=ctx,
                        before_mean_s=s0_mean_s, after_mean_s=am_s['mean_s'],
                        before_tok_s=s0_tok_s, after_tok_s=am_s['tok_s'],
                        gain_pct=round((am_s['tok_s'] / s0_tok_s - 1.0) * 100.0, 2) if s0_tok_s else None,
                        ratio=round(am_s['tok_s'] / s0_tok_s, 4) if s0_tok_s else None,
                        peak_alloc_gib=am_s['peak_alloc_gib'], peak_reserved_gib=am_s['peak_reserved_gib'],
                        logits_cos_vs_step0_base=round(cos, 7) if cos is not None else None,
                        greedy32_match_vs_step0_base=gm, error=None))
            print(f'[partA qwen single-after {tier}] ctx={ctx} before {s0_tok_s} -> after {am_s["tok_s"]} gain {(am_s["tok_s"]/s0_tok_s-1)*100:.1f}% peakA {am_s["peak_alloc_gib"]:.3f} peakR {am_s["peak_reserved_gib"]:.3f} cos {cos} gm {gm}', flush=True)
        else:
            append(dict(kind='partA_qwen_single_after167', tier=tier, ctx=ctx, error=err_s, failed=True))
            print(f'[partA qwen single-after {tier}] ctx={ctx} FAILED {err_s}', flush=True)


if __name__ == '__main__':
    main()
