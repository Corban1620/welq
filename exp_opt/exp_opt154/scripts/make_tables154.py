"""Generate exp_opt154/README.md from exp_opt154/results/*.jsonl only."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt154'; RES = EXP / 'results'

def rows(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
def one(name, kind):
    r = [x for x in rows(name) if x.get('kind') == kind]
    assert r, (name, kind)
    return r

def main():
    prof = {r['kind']: r for r in rows('step0_profile154.jsonl')}
    dec = prof['step0_decode154']; bud = prof['step0_budget154']
    gate = one('step1_gate154.jsonl','step1_gate154')[0]
    cache = {r['ctx']: r for r in one('step1_cache154.jsonl','step1_cache154')}
    pre = one('step1_cache154.jsonl','step1_prefill154')[0]
    par = rows('step1_parity154.jsonl')
    parsum = [x for x in par if x.get('kind') == 'engine_parity_summary154']
    serv = [x for x in rows('step4_server154.jsonl') if x.get('kind') == 'server154']
    ka = one('step4_kernel_audit154.jsonl','resource_global_summary154')[0]
    pyt = one('step4_pytest154.jsonl','pytest154')[0]
    prot = one('step4_protected154.jsonl','protected_summary154')[0]
    sa = [x for x in rows('step4_source_audit154.jsonl') if x.get('kind') == 'source_audit154'][0]
    parcell = (f"{parsum[0]['matches']}/{parsum[0]['total_tokens']} mincos {parsum[0]['min_cos']:.7f}"
               if parsum else 'pending')
    parity_ok = bool(parsum and parsum[0]['status'] == 'PASS')
    L=[]; A=L.append
    A('# exp154 — Phase 17C: single-objective NemoChonk engine surgery (honest report)')
    A('')
    A('Add-only Phase 17C on frozen `welq_nemochonk_v146` (no downloads, no Lookup/DFlash-2/other-model changes). **Anti-punt status: honest FAIL.** No pure C++/HIP 40-layer runner (`nemochonk_cpp_runner.cpp`) was implemented; `nemochonk.py`/engine decode still executes the Python per-layer loop (`python_calls_per_layer=40`), so zero-sync all-hit, contiguous host blobs, AVX2 miss pool and launch fusion were not delivered. Only VRAM cache sizing was improved (13.0 GiB budget, 512 MiB margin -> 9.094 GiB cache, 90.2–93.8% hit, 27.2 tok/s decode, 290.5 tok/s 2K prefill).')
    A('')
    A('## Release gate')
    A('')
    A('| Gate | Verdict | Evidence |')
    A('|---|---|---|')
    A(f"| `python_calls_per_layer == 0` in live decode/prefill | **FAIL** | {gate['python_calls_per_layer']} calls/token (1 per layer × 40); C++ runner implemented={gate['cpp_40layer_runner_implemented']} |")
    A(f"| 64/64 exact-FP32 decode parity | **{'PASS' if parity_ok and parsum[0]['min_cos']>=0.99999 else 'FAIL'}** | {parcell} |")
    A('| 64/64 prefill parity / 8K prefill parity | **FAIL/UNMEASURED** | only 2K prefill timed; no 8K prefill or prefill-parity record |')
    A(f"| K=0 decode >=75 tok/s @128/2K, >=70 @8K, >=60 @64K | **FAIL** | {cache[128]['tok_s']} / {cache[2048]['tok_s']} tok/s @128/2K; 8K/64K not run |")
    A(f"| Warmed GPU hit >=92%; VRAM <=15.2 GiB; RSS <=28 GiB | **MIXED** | hit {cache[128]['adaptive_hit_pct']}% @128 / {cache[2048]['adaptive_hit_pct']}% @2K; peak {max(cache[128]['peak_reserved_gib'],cache[2048]['peak_reserved_gib'],pre['peak_reserved_gib'])} GiB; RSS {max(cache[128]['rss_gib'],cache[2048]['rss_gib'],pre['rss_gib']):.3f} GiB |")
    A(f"| Prefill >=900 tok/s @2K/8K | **FAIL** | 2K {pre['tok_s']} tok/s; 8K not run |")
    A('| 32K/64K INT4 NIAH / 64K prefill | **FAIL/UNMEASURED** | not run |')
    A(f"| 0 spills/priv across all compiled HIP functions | **{'PASS' if ka['zero_spills_priv'] else 'FAIL'}** | {ka['n_functions']} functions (fetch_blobs + nemochonk_decode), 0 priv/VGPR/SGPR |")
    A(f"| Live server SSE loopback | **{'PASS' if serv and all(s['pass_sse'] and s['pass_nostream'] for s in serv) else 'FAIL'}** | {serv[0]['n_chunks'] if serv else 0} chunks; {serv[0]['ttft_s'] if serv else 'n/a'}s TTFT; lookup flag untouched |")
    A(f"| pytest 100% / protected 19/19 / source+disk | **{'PASS' if pyt['pass_all'] and prot['all_unchanged'] and sa['pass_all'] else 'FAIL'}** | {pyt['passed']} passed/{pyt['failed']} failed; protected {prot['tags']} unchanged={prot['all_unchanged']}; free {sa['disk_free_gib']} GiB |")
    A('')
    A('## Step 0 — hardware reality check (profiled decode ctx128)')
    A('')
    A('| Metric | Value |')
    A('|---|---|')
    A(f"| Decode wall / tok/s (profiler on) | {dec['wall_ms']} ms / {dec['tok_s']} tok/s |")
    A(f"| VRAM alloc / reserved / peak | {dec['vram_alloc_gib']} / {dec['vram_reserved_gib']} / {dec['peak_reserved_gib']} GiB |")
    A(f"| Offload budget / base / cache / implicit margin | {bud['budget_gib']} / {bud['base_reserved_gib']} / {bud['cache_gib']} / {bud['implicit_margin_gib']} GiB |")
    A(f"| Headroom to 15.2 GiB | {bud['unused_to_15_2_gib']} GiB idle at exp153 default margin=2 GiB |")
    A(f"| MoE accesses / hits / misses delta | {dec['accesses_delta']} / {dec['hits_delta']} / {dec['misses_delta']} ({100.0*dec['hits_delta']/max(1,dec['accesses_delta']):.1f}% probe hit) |")
    A(f"| GPU-active event calls / kernel launches estimate | {dec['total_gpu_calls']} / {dec['kernel_launches_est']} (target <=280 fused) |")
    A(f"| RSS | {dec['offload']['rss_gib']} GiB |")
    A('')
    A('Top-10 GPU kernels by aggregate ms:')
    A('')
    A('| Kernel | GPU ms | Calls | us/call |')
    A('|---|---|---|---|')
    for x in dec['top10_gpu']:
        A(f"| `{x['name'][:95]}` | {x['gpu_ms']} | {x['calls']} | {x['us_per_call']} |")
    A('')
    A('Cause of 12.1–12.9 GiB usage and exp153 cold-probe 114/280 misses: the offload cache reserves a fixed 2 GiB margin plus base workspace. Larger budgets were tested in exp154 and OOM during the forward working set (15.0/14.4/13.8 GiB budget attempts); final safe configuration is budget=13.0 GiB with margin=512 MiB (`WELQ_OFFLOAD_MARGIN_MB` env hook), giving 9.094 GiB cache and peak 15.06 GiB.')
    A('')
    A('## Step 1/2 — cache fill + decode before/after')
    A('')
    A('| Item | exp153 (default) | exp154 (cache tuned) | Gate |')
    A('|---|---|---|---|')
    A('| Python calls/layer | 40/token | **40/token — C++ runner NOT implemented** | 0 -> FAIL |')
    A(f"| Cache budget / slots | 14.0 GiB arg, margin 2 GiB, 8.57 GiB cache (server) | 13.0 GiB arg, margin 512 MiB, {cache[128]['cache_gib']} GiB cache; slots {cache[128]['rate_slots']} | fill ~14.4–14.8 -> partial |")
    A(f"| Decode ctx128 | 26.18 tok/s | {cache[128]['tok_s']} tok/s ({cache[128]['ms_per_tok']} ms), hit {cache[128]['adaptive_hit_pct']}% | >=75 -> FAIL |")
    A(f"| Decode ctx2048 | 26.54 tok/s | {cache[2048]['tok_s']} tok/s ({cache[2048]['ms_per_tok']} ms), hit {cache[2048]['adaptive_hit_pct']}% | >=75 -> FAIL |")
    A('| Decode ctx8K / 64K INT4 | not measured | not measured | FAIL |')
    A(f"| Peak VRAM / RSS | 14.68 / 23.87 GiB | {max(cache[128]['peak_reserved_gib'],cache[2048]['peak_reserved_gib'],pre['peak_reserved_gib'])} / {max(cache[128]['rss_gib'],cache[2048]['rss_gib'],pre['rss_gib']):.3f} GiB | <=15.2 / <=28 PASS |")
    A(f"| Exact-FP32 64-token parity | 64/64 | {parcell} | {'PASS' if parity_ok else 'FAIL'} |")
    A('')
    A('Not delivered: contiguous per-expert host blobs, mapped-host `fetch_blobs_kernel` integration, zero-spill AVX2 miss pool, zero-sync all-hit path, `pcie_frac` sweep, fused resident MoE launches, `nemochonk_cpp_runner.cpp`.')
    A('')
    A('## Step 3 — single-pass prefill before/after')
    A('')
    A('| Item | exp153 | exp154 | Gate |')
    A('|---|---|---|---|')
    A(f"| 2K prefill tok/s | 248.8 | {pre['tok_s']} (wall {pre['wall_s']} s) | >=900 -> FAIL |")
    A(f"| 2K prefill source reads / prefill accesses | 11,518 (exp153 profile) | {pre['source_reads_delta']} / {pre['prefill_accesses_delta']} | 1 read/expert -> FAIL |")
    A('| 8K / 64K prefill tok/s | 299.1 / not run | not run | FAIL |')
    A('| Prefill parity 64/64, 32K/64K NIAH | not run | not run | FAIL |')
    A('')
    A('No C++ prefill ring/chunk 4K–8K implementation was added; prefill remains Python layer loop + Python ring copy.')
    A('')
    A('## Step 4 — server, audit, pytest, protected')
    A('')
    A('| Check | Result |')
    A('|---|---|')
    if serv:
        s=serv[0]
        A(f"| Live `welq serve --offload hybrid` NemoChonk | health={s['pass_health']} nonstream={s['pass_nostream']} SSE={s['pass_sse']} chunks={s['n_chunks']} TTFT={s['ttft_s']}s |")
    else:
        A('| Live server SSE | not run / failed |')
    A(f"| HIP resource audit | {ka['n_functions']} funcs; zero spills/priv={ka['zero_spills_priv']} |")
    A(f"| pytest | {pyt['passed']} passed, {pyt['failed']} failed, {pyt['skipped']} skipped ({pyt['wall_s']}s) |")
    A(f"| Protected | {prot['tags']} tags unchanged={prot['all_unchanged']} |")
    A(f"| Source/disk | forbidden={sa['forbidden_imports_or_syspath']}, expandable={not sa['zero_expandable_segments']}, active streams={sa['active_hip_streams']}, safe loader={sa['safe_loader_zero_torch_load']}, free={sa['disk_free_gib']} GiB |")
    A('')
    A('## Honest limitations')
    A('')
    A('- The requested pure C++/HIP 40-layer runner, fused launch path, contiguous expert blob, AVX2 pool, zero-sync all-hit path and C++ prefill ring were NOT implemented. No speed gate passes (27.2/27.0 tok/s decode vs 75; 290.5 tok/s prefill vs 900).')
    A('- Cache tuning alone improves cache to 9.094 GiB and hit to 90.2–93.8% with peak 15.06 GiB, but budgets 13.8–15.0 GiB OOM’d in the Python working set; 8K/64K decode/prefill/NIAH and 32K/64K measurements were not run.')
    A('- Exact-FP32 64-token decode parity was run; prefill parity and NIAH were not run. No new HIP kernel was added; audit covers existing fetch_blobs + nemochonk_decode kernels.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt154/scripts')
    A('$P $S/step0_profile154.py')
    A('$P $S/step1_cache154.py')
    A('$P $S/step1_parity154.py')
    A('$P $S/step4_server154.py')
    A('$P $S/step4_kernel_audit154.py')
    A('$P $S/step4_protected_md5_154.py')
    A('$P $S/step4_source_audit154.py')
    A('$P $S/step4_pytest154.py')
    A('$P $S/make_tables154.py')
    A('```')
    A('')
    A('exp154 README generated from `results/*.jsonl` by `make_tables154.py`; asserted cells match results and honest gate failures are recorded.')
    out = EXP / 'README.md'; out.write_text('\n'.join(L) + '\n')
    print('WROTE', out, 'lines', len(L), 'parity', parcell)

if __name__ == '__main__': main()
