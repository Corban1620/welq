"""exp167 Part A NemoChonk 16K clean same-config baseline-vs-after benchmark."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import save_file, load_file

OUT = ROOT / 'exp_opt/exp_opt167/results/partA_nemo_clean167.jsonl'
CKPT = {
    '2.50': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
    '2.80': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
    '3.00': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
}


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.50', '2.80', '3.00'])
    ap.add_argument('--t1-gib', default='6.20')
    a = ap.parse_args(); tier = a.tier
    os.environ['WELQ_TIER1_GIB'] = str(a.t1_gib)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=16640, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    base = tok('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
               'records every token latency across the long formatted prompt stream. ',
               add_special_tokens=False)['input_ids']
    ids = ([int(x) for x in base] * 200)[:16384]
    ids = ids[:16384] if len(ids) >= 16384 else (ids * (16384 // len(ids) + 1))[:16384]

    # Warmup 2K
    eng.reset_state(); eng.prefill_layer_major(ids[:2048]); torch.cuda.synchronize(); eng.reset_state()

    # Baseline legacy 16K (unmodified v1.0.0 legacy chunked method) at identical T1/placement
    leg_s = []; leg_lg = None
    eng.reset_state(); eng.prefill_layer_major_legacy(ids, capture_taps=False); torch.cuda.synchronize()
    for r in range(2):
        eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
        leg_lg, _ = eng.prefill_layer_major_legacy(ids, capture_taps=False)
        torch.cuda.synchronize(); leg_s.append(time.perf_counter() - t0)
    leg_mean = statistics.mean(leg_s)
    leg_tps = 16384.0 / leg_mean
    # Baseline greedy continuation 16 tokens
    cur_b = int(leg_lg.argmax().item()); base_g = []
    for _ in range(16):
        base_g.append(cur_b); eng.step(cur_b, use_graph=False); cur_b = eng.get_argmax()
    append(dict(kind='partA_nemo_base16k_167', tier=tier, t1_gib=float(a.t1_gib),
                mean_s=round(leg_mean, 4), tok_s=round(leg_tps, 2), method='legacy_unmodified',
                max_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                t3_zero=not bool(getattr(eng, '_tier_has_t3', False))))
    print(f'[partA clean base {tier}] legacy16K {leg_mean:.3f}s {leg_tps:.1f} tok/s', flush=True)

    # After fast prefill 16K
    fast_s = []; fast_lg = None; fast_prs = []; fast_pas = []
    eng.reset_state()
    for r in range(4):
        eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
        lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        pr = torch.cuda.max_memory_reserved() / 2**30; pa = torch.cuda.max_memory_allocated() / 2**30
        if r >= 1:
            fast_s.append(dt); fast_prs.append(pr); fast_pas.append(pa)
        print(f'[partA clean after {tier}] 16K r={r} {dt:.4f}s {16384/dt:.1f} tok/s peakA {pa:.3f} peakR {pr:.3f}', flush=True)
    fast_mean = statistics.mean(fast_s); fast_tps = 16384.0 / fast_mean
    # Greedy continuation after a fresh prefill (restore state cleanly)
    eng.reset_state(); lg_ref, _ = eng.prefill_layer_major(ids, capture_taps=False)
    cur_f = int(lg_ref.argmax().item()); after_g = []
    for _ in range(16):
        after_g.append(cur_f); eng.step(cur_f, use_graph=False); cur_f = eng.get_argmax()
    cos = float(torch.nn.functional.cosine_similarity(lg_ref.float().cpu().reshape(1, -1), leg_lg.float().cpu().reshape(1, -1)).item())
    gm16 = sum(1 for x, y in zip(base_g, after_g) if x == y)
    append(dict(kind='partA_nemo_after16k_167', tier=tier, t1_gib=float(a.t1_gib),
                mean_s=round(fast_mean, 4), tok_s=round(fast_tps, 2), method='fast_chunked_dsa',
                gain_pct=round((fast_tps / leg_tps - 1.0) * 100.0, 2),
                speedup_x=round(fast_tps / leg_tps, 3),
                base_tok_s=round(leg_tps, 2), base_mean_s=round(leg_mean, 4),
                peak_alloc_gib=round(max(fast_pas), 4), peak_reserved_gib=round(max(fast_prs), 4),
                max_timed_peak_reserved_gib=round(max(fast_prs), 4),
                pass_vram=bool(max(fast_prs) <= 14.800 and max(fast_pas) <= 14.800),
                logits_cos_vs_legacy=round(cos, 7), top1_match=bool(int(lg_ref.argmax()) == int(leg_lg.argmax())),
                greedy16_match=gm16, t3_zero=not bool(getattr(eng, '_tier_has_t3', False))))
    print(f'[partA clean {tier}] gain {(fast_tps/leg_tps-1)*100:.1f}% cos {cos:.6f} gm16 {gm16}/16 maxPeakR {max(fast_prs):.3f}', flush=True)

    # 2K prefill after at this config + standard T1 unset note
    p2 = []
    for r in range(3):
        eng.reset_state(); torch.cuda.synchronize()
        t0 = time.perf_counter(); eng.prefill_layer_major(ids[:2048], capture_taps=False)
        torch.cuda.synchronize()
        if r >= 0: p2.append(time.perf_counter() - t0)
    append(dict(kind='partA_nemo_after2k_samecfg167', tier=tier, t1_gib=float(a.t1_gib),
                mean_s=round(statistics.mean(p2), 4), tok_s=round(2048.0 / statistics.mean(p2), 2)))


if __name__ == '__main__':
    main()
