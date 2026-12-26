"""exp154 Step 1: larger VRAM cache budget (margin 256 MiB) hit-rate benchmark."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['WELQ_OFFLOAD_MARGIN_MB'] = '512'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt154/scripts')]
import torch
import common154 as C

@torch.no_grad()
def main():
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    out = C.RES / 'step1_cache154.jsonl'; out.unlink(missing_ok=True)
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    base = tok('The quick brown fox jumps over the lazy dog while a precise engineering benchmark records latency. ' * 200,
               add_special_tokens=False)['input_ids']
    base = [int(x) for x in base]
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=13.0)
    load_s = time.time() - t0
    for ctx in (128, 2048):
        ids = base[:ctx]
        torch.cuda.reset_peak_memory_stats()
        logits, _ = eng.prefill_layer_major(ids); cur = int(logits.argmax().item())
        for _ in range(8):
            eng.step(cur); cur = eng.get_argmax()
        torch.cuda.synchronize(); st0 = time.perf_counter(); n = 64
        for _ in range(n):
            eng.step(cur); cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - st0
        st = eng.offload_stats(); vr = eng.vram_gib()
        rec = dict(kind='step1_cache154', ctx=ctx, n=n, tok_s=round(n / wall, 2),
                   ms_per_tok=round(1000.0 / (n / wall), 2),
                   adaptive_hit_pct=st.get('adaptive_hit_pct'), accesses=st.get('accesses'),
                   misses=st.get('misses'), hits=st.get('hits'),
                   budget_gib=round(st.get('budget_bytes', 0) / 2**30, 3),
                   base_gib=round(st.get('base_reserved_bytes', 0) / 2**30, 3),
                   cache_gib=round(st.get('cache_bytes', 0) / 2**30, 3),
                   rate_slots=st.get('rate_slots'),
                   vram_alloc_gib=vr['alloc'], vram_reserved_gib=vr['reserved'],
                   peak_reserved_gib=vr['peak_reserved'], rss_gib=st.get('rss_gib'),
                   load_s=round(load_s, 1), margin_mb=512, budget_arg_gib=13.0)
        C.append(out, rec); print('[step1]', {k: rec[k] for k in ('ctx','tok_s','adaptive_hit_pct','vram_reserved_gib','peak_reserved_gib','cache_gib')}, flush=True)
    # prefill 2K on fresh state
    ids = base[:2048]
    eng.reset_state(); torch.cuda.reset_peak_memory_stats()
    st0 = eng.offload_stats(); t0 = time.perf_counter(); eng.prefill_layer_major(ids); torch.cuda.synchronize()
    wall = time.perf_counter() - t0; st1 = eng.offload_stats()
    rec = dict(kind='step1_prefill154', tokens=2048, wall_s=round(wall, 3),
               tok_s=round(2048 / wall, 1),
               source_reads_delta=int(st1['source_reads'] - st0['source_reads']),
               prefill_accesses_delta=int(st1['prefill_accesses'] - st0['prefill_accesses']),
               peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
               rss_gib=st1.get('rss_gib'))
    C.append(out, rec); print('[step1] prefill', rec, flush=True)
    eng.close()

if __name__ == '__main__': main()
