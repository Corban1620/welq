"""exp167 Part B profiling evidence: sampled decode vs greedy T=0 hardware ceiling."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['WELQ_DFLASH_RESERVE'] = '0'
os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partB_profile167.jsonl'
CKPT = {t: ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
TEXT = 'Write a concise Python function to merge two sorted lists and include two example calls.'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', required=True); a = ap.parse_args()
    tier = a.tier
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.nemochonk_dflash_spec import _filtered_probs_row
    from welq.spec.sampling import sample_logits_token
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(CKPT[tier]), trust_remote_code=True)
    ids = [int(x) for x in tok(TEXT, add_special_tokens=False)['input_ids']]
    eng = NemoChonkEngine(CKPT[tier], max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()

    def prefill():
        eng.reset_state()
        lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
        return int(lg.argmax().item())

    def warm_host():
        cur = prefill()
        for _ in range(4):
            eng.step(cur, use_graph=True); cur = int(eng.get_argmax())
        return cur

    n = 128
    # 1) greedy T=0 synchronous host loop (no sampling at all)
    cur = warm_host(); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        eng.step(cur, use_graph=True); cur = int(eng.get_argmax())
    torch.cuda.synchronize(); greedy_s = time.perf_counter() - t0
    # 2) sampled T=1.0 top_p=.95 min_p=.005 synchronous loop
    cur = warm_host(); gen = torch.Generator(device=eng.dev).manual_seed(42)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        eng.step(cur, use_graph=True)
        p = _filtered_probs_row(eng.logits.detach(), 1.0, 0.95, 0, 0.005)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
    torch.cuda.synchronize(); sampled_s = time.perf_counter() - t0
    # 2b) fast GPU-resident shortlist sampler (single packed scalar readback)
    cur = warm_host(); gen = torch.Generator(device=eng.dev).manual_seed(42)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        eng.step(cur, use_graph=True)
        cur = int(sample_logits_token(eng.logits.detach(), 1.0, 0.95, 0, 0.005, generator=gen))
    torch.cuda.synchronize(); sampled_fast_s = time.perf_counter() - t0
    # 3) device-token greedy shortest path (no host token readback, no sampling)
    cur = prefill()
    for _ in range(4):
        eng.step(cur, use_graph=True); cur = int(eng.get_argmax())
    ct = torch.tensor(cur, device=eng.dev, dtype=torch.int64)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        eng.step_graph_device_pos(ct, int(eng.pos)); eng.pos = int(eng.pos) + 1
        ct = eng._argmax_buf.to(torch.int64).reshape(1).squeeze(0).clone()
    torch.cuda.synchronize(); device_greedy_s = time.perf_counter() - t0
    greedy_ms = greedy_s / n * 1000.0; sampled_ms = sampled_s / n * 1000.0
    rec = dict(kind='partB_profile167', tier=tier, prompt='Coding', n=n,
               greedy_tok_s=round(n / greedy_s, 2), sampled_k0_tok_s=round(n / sampled_s, 2),
               device_greedy_tok_s=round(n / device_greedy_s, 2),
               sampled_fast_tok_s=round(n / sampled_fast_s, 2),
               greedy_ms_per_tok=round(greedy_ms, 3), sampled_ms_per_tok=round(sampled_ms, 3),
               sampled_fast_ms_per_tok=round(sampled_fast_s / n * 1000.0, 3),
               sampling_overhead_ms_per_tok=round(sampled_ms - greedy_ms, 3),
               fast_gain_vs_exact_pct=round((sampled_s / sampled_fast_s - 1.0) * 100.0, 2),
               max_sampling_gain_pct=round((sampled_s / greedy_s - 1.0) * 100.0, 2),
               sampled_pct_of_greedy=round(greedy_s / sampled_s * 100.0, 2),
               sampled_fast_pct_of_greedy=round(greedy_s / sampled_fast_s * 100.0, 2),
               peak_reserved_gib=round(eng.vram_gib()['peak_reserved'], 4),
               t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print('[partB profile]', json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
