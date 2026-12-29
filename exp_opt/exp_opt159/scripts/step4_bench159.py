"""exp159 Step 4 live engine benchmark for one checkpoint (K=0 ctx 128/2K/8K + 2K prefill fit)."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt159/scripts')]
import numpy as np
import torch
import common159 as C


def _tier_sizing(eng):
    pl = getattr(eng, '_tier_placement', None)
    if pl is None:
        ctx = getattr(eng, '_tier_ctx', None) or {}
        pl = ctx.get('placement')
    if pl is None:
        return dict(n_t1=0, n_t2=0, n_t3=0, bytes_t1=0, bytes_t2=0, bytes_t3=0,
                    t1_gib=0.0, t2_gib=0.0, t3_gib=0.0, arena_gib=0.0, t3_zero=False)
    ctx = getattr(eng, '_tier_ctx', None) or {}
    arena = int(ctx.get('t2_arena_bytes', 0))
    return dict(n_t1=int(pl.get('n_t1', 0)), n_t2=int(pl.get('n_t2', 0)), n_t3=int(pl.get('n_t3', 0)),
                bytes_t1=int(pl.get('bytes_t1', 0)), bytes_t2=int(pl.get('bytes_t2', 0)),
                bytes_t3=int(pl.get('bytes_t3', 0)),
                t1_gib=round(int(pl.get('bytes_t1', 0)) / 2**30, 4),
                t2_gib=round(int(pl.get('bytes_t2', 0)) / 2**30, 4),
                t3_gib=round(int(pl.get('bytes_t3', 0)) / 2**30, 4),
                arena_gib=round(arena / 2**30, 4), t3_zero=bool(int(pl.get('n_t3', 0)) == 0))


@torch.no_grad()
def _graph_vs_eager(eng, ids, n=64):
    def run(use_graph):
        eng.reset_state()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        cur = int(logits.argmax().item())
        outs = []
        for i in range(n):
            eng.step(cur, use_graph=use_graph)
            lg = eng.logits.detach().float().clone()
            outs.append(lg)
            cur = int(lg.argmax().item())
        return torch.stack(outs, 0)
    e = run(False); g = run(True)
    md = float((e - g).abs().max().item())
    eq = bool(torch.equal(e, g))
    del e, g
    torch.cuda.empty_cache()
    return dict(tokens=int(n), max_abs_diff=md, exact_equal=eq)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.50', '2.80', '3.00', 'v146'], required=True)
    ap.add_argument('--gen-tokens', type=int, default=128)
    ap.add_argument('--max-ctx', type=int, default=8448)
    ap.add_argument('--ram-budget-gb', type=float, default=float(os.environ.get('WELQ_RAM_BUDGET_GB','32.0')))
    args = ap.parse_args()
    tier = args.tier
    ckpt = C.FROZEN146 if tier == 'v146' else C.CKPT[tier]
    out = C.RES / 'step4_bench159.jsonl'
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    base_text = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                 'records every token latency across the long formatted prompt stream. ')
    base_ids = [int(x) for x in tok(base_text, add_special_tokens=False)['input_ids']]
    while len(base_ids) < args.max_ctx:
        base_ids = base_ids + base_ids
    base_ids = base_ids[:args.max_ctx]
    t0 = time.time()
    eng = NemoChonkEngine(ckpt, max_ctx=args.max_ctx, kv_dtype='bf16', verbose=False,
                          offload=os.environ.get('WELQ_OFFLOAD_MODE',('hybrid' if tier == 'v146' else 'tiered')), vram_budget_gb=14.0,
                              ram_budget_gb=args.ram_budget_gb,
                              offload_experts=os.environ.get('WELQ_OFFLOAD_EXPERTS'))
    load_s = time.time() - t0
    print(f'[bench159:{tier}] loaded {load_s:.1f}s vram={eng.vram_gib()} rss={eng.offload_stats().get("rss_gib")}', flush=True)
    tcap = time.time(); eng.capture_graph(); eng.reset_state(); cap_s = time.time() - tcap
    print(f'[bench159:{tier}] captured graph {cap_s:.1f}s full_moe={bool(getattr(eng, "_moe_full_graph", False))}', flush=True)
    sizing = _tier_sizing(eng)
    gve = _graph_vs_eager(eng, base_ids[:128], 64) if getattr(eng, 'captured', False) and tier != 'v146' else dict(tokens=0, max_abs_diff=None, exact_equal=None)
    print(f'[bench159:{tier}] graph_vs_eager={gve} sizing={sizing}', flush=True)
    _load_vr = eng.vram_gib(); _load_st = eng.offload_stats()
    max_peak = float(_load_vr.get('peak_reserved', 0.0)); max_rss = float(_load_st.get('rss_gib') or 0.0)
    rows = []
    for ctx in (128, 2048, 8192):
        ids = base_ids[:ctx]
        eng.reset_state(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        tpre = time.perf_counter()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize(); pre_s = time.perf_counter() - tpre
        cur = int(logits.argmax().item())
        # warmup 8 steps
        for _ in range(8):
            eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
        torch.cuda.synchronize()
        st = time.perf_counter(); gen = []
        for _ in range(args.gen_tokens):
            gen.append(cur)
            eng.step(cur, use_graph=eng.captured)
            cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - st
        tok_s = args.gen_tokens / max(wall, 1e-9)
        vr = eng.vram_gib(); stt = eng.offload_stats()
        max_peak = max(max_peak, vr['peak_reserved']); max_rss = max(max_rss, float(stt.get('rss_gib') or 0.0))
        rec = dict(kind='bench_k0_159', tier=tier, ctx=ctx, kv_dtype='bf16', offload=os.environ.get('WELQ_OFFLOAD_MODE',('hybrid' if tier == 'v146' else 'tiered')),
                   prompt_tokens=ctx, prefill_s=round(pre_s, 3), prefill_tok_s=round(ctx / max(pre_s, 1e-9), 1),
                   gen_tokens=args.gen_tokens, wall_s=round(wall, 4), tok_s=round(tok_s, 2),
                   ms_per_tok=round(1000.0 / max(tok_s, 1e-9), 3),
                   peak_alloc_gib=vr['peak_alloc'], peak_reserved_gib=vr['peak_reserved'],
                   rss_gib=stt.get('rss_gib'), adaptive_hit_pct=stt.get('adaptive_hit_pct', 0.0),
                   full_moe_graph=bool(getattr(eng, '_moe_full_graph', False)),
                   load_s=round(load_s, 2), cap_s=round(cap_s, 1), gen_sample=gen[:8])
        C.append(out, rec); rows.append(rec)
        print(f'[bench159:{tier}] K0 ctx {ctx} {tok_s:.2f} tok/s ({1000/max(tok_s,1e-9):.2f} ms) '
              f'prefill {ctx/max(pre_s,1e-9):.0f} tok/s peak {vr["peak_reserved"]:.3f} rss {stt.get("rss_gib")}', flush=True)
    # 2K prefill fresh
    ids2 = base_ids[:2048]
    eng.reset_state(); torch.cuda.synchronize()
    tpre = time.perf_counter()
    logits, _ = eng.prefill_layer_major(ids2, capture_taps=False)
    torch.cuda.synchronize(); prefill2k_s = time.perf_counter() - tpre
    stt = eng.offload_stats(); vr = eng.vram_gib()
    max_peak = max(max_peak, vr['peak_reserved']); max_rss = max(max_rss, float(stt.get('rss_gib') or 0.0))
    rec2 = dict(kind='bench_prefill2k_159', tier=tier, tokens=2048, wall_s=round(prefill2k_s, 4),
                tok_s=round(2048.0 / max(prefill2k_s, 1e-9), 2), peak_reserved_gib=vr['peak_reserved'],
                rss_gib=stt.get('rss_gib'))
    C.append(out, rec2)
    summ = dict(kind='bench_summary159', tier=tier, load_s=round(load_s, 2), cap_s=round(cap_s, 1),
                k0={str(r['ctx']): r['tok_s'] for r in rows}, k0_min=min(r['tok_s'] for r in rows),
                prefill2k_tok_s=rec2['tok_s'],
                peak_reserved_gib=round(float(max_peak), 4), rss_gib=round(float(max_rss), 3),
                fit_vram_ok=bool(max_peak <= 15.0), fit_rss_ok=bool(max_rss <= 27.0),
                t3_zero=bool(sizing.get('t3_zero', False)), tier_sizing=sizing,
                graph_vs_eager=gve,
                graph_eager_maxdiff=gve.get('max_abs_diff'),
                full_moe_graph=bool(getattr(eng, '_moe_full_graph', False)))
    C.append(out, summ)
    print('BENCH159', tier, json.dumps(summ, sort_keys=True), flush=True)
    try: eng.close()
    except Exception: pass


if __name__ == '__main__':
    main()
