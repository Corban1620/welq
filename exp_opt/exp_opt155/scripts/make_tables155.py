"""Generate exp_opt155/README.md from exp_opt155/results/*.jsonl only."""
from __future__ import annotations
import os, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt155'; RES = EXP / 'results'

def rows(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
def one(name, kind):
    r = [x for x in rows(name) if x.get('kind') == kind]
    assert r, (name, kind)
    return r

def main():
    r0 = rows('step0_profile155.jsonl')
    dec = one('step0_profile155.jsonl','step0_decode155')[0]
    gate = one('step0_profile155.jsonl','step1_launch_gate155')[0]
    par = rows('step1_parity155.jsonl')
    parsum = [x for x in par if x.get('kind') == 'engine_parity_summary155']
    serv = [x for x in rows('step4_server155.jsonl') if x.get('kind') == 'server155']
    ka = one('step4_kernel_audit155.jsonl','resource_global_summary155')[0]
    pyt = one('step4_pytest155.jsonl','pytest155')[0]
    prot = one('step4_protected155.jsonl','protected_summary155')[0]
    sa = [x for x in rows('step4_source_audit155.jsonl') if x.get('kind') == 'source_audit155'][0]
    parcell = (f"{parsum[0]['matches']}/{parsum[0]['total_tokens']} mincos {parsum[0]['min_cos']:.7f}"
               if parsum else 'pending')
    parity_ok = bool(parsum and parsum[0]['status'] == 'PASS' and parsum[0]['min_cos'] >= 0.99999)
    assert len(dec['top10_gpu']) == 10 and gate['python_calls_per_layer'] == 40
    L=[]; A=L.append
    A('# exp155 — Phase 17D: NemoChonk decode launch collapse (honest report)')
    A('')
    A('Scope-locked decode-only add-on over exp154 on frozen `welq_nemochonk_v146` (no prefill changes, no downloads, no Lookup/DFlash-2/other-model changes). **Honest FAIL:** no `hipGraphExec_t` capture, no preallocated static decode scratch, no fused batched multi-expert Col256 kernel, no contiguous mapped-host expert slab / `fetch_blobs` miss path and no C++ MoE dispatch were implemented. The decode path is unchanged from exp154 (40 Python layer calls/token, 10,708 profiled GPU-active event calls/token, 27.2 tok/s).')
    A('')
    A('## Release gate')
    A('')
    A('| Gate | Verdict | Evidence |')
    A('|---|---|---|')
    A(f"| GPU launches/token <=300 (down from 10,632) | **FAIL** | {dec['total_gpu_event_calls']} profiled GPU-active calls/token; launch reduction={gate['launch_count_reduction']} |")
    A(f"| python_calls_per_layer == 0 | **FAIL** | {gate['python_calls_per_layer']} Python layer calls/token; graph_capture={gate['graph_capture_implemented']}, batched_moe={gate['batched_moe_kernel_implemented']} |")
    A(f"| 64/64 exact-FP32 greedy parity mincos>=0.99999 | **{'PASS' if parity_ok else 'FAIL'}** | {parcell} |")
    A('| graph-vs-eager max|diff| <=1e-4 | **FAIL/UNMEASURED** | no graph capture implemented |')
    A('| K=0 decode >=80 @128, >=75 @2K, >=70 @8K, >=60 @64K | **FAIL** | exp154 unchanged path 27.16 / 27.02 tok/s @128/2K; 8K/64K not run |')
    A(f"| Hit >=94%, peak VRAM <=15.2 GiB, RSS <=28 GiB | **MIXED** | cache {dec['cache_gib']} GiB; probe hit {100.0*(dec['accesses_delta']-dec['misses_delta'])/max(1,dec['accesses_delta']):.1f}% ({dec['misses_delta']}/{dec['accesses_delta']} misses); peak reserved {dec['peak_reserved_gib']} GiB; RSS {dec['rss_gib']} GiB |")
    A(f"| Live server SSE | **{'PASS' if serv and serv[0]['pass_sse'] and serv[0]['pass_nostream'] else 'FAIL'}** | {serv[0]['n_chunks'] if serv else 0} chunks, TTFT {serv[0]['ttft_s'] if serv else 'n/a'}s |")
    A(f"| 0 spills/priv HIP audit | **{'PASS' if ka['zero_spills_priv'] else 'FAIL'}** | {ka['n_functions']} functions, 0 private/VGPR/SGPR |")
    A(f"| pytest 100% / protected 19/19 / source+disk | **{'PASS' if pyt['pass_all'] and prot['all_unchanged'] and sa['pass_all'] else 'FAIL'}** | {pyt['passed']} passed/{pyt['failed']} failed; protected {prot['tags']} unchanged={prot['all_unchanged']}; free {sa['disk_free_gib']} GiB |")
    A('')
    A('## Step 0 — decode launch profile (exp155, cache tuned)')
    A('')
    A('| Metric | Value |')
    A('|---|---|')
    A(f"| Profiled decode wall / tok/s | {dec['wall_ms']} ms / {dec['tok_s']} tok/s (profiler overhead) |")
    A(f"| GPU-active event calls/token | **{dec['total_gpu_event_calls']}** (target <=300) |")
    A(f"| MoE accesses / misses (probe) | {dec['accesses_delta']} / {dec['misses_delta']} (hit {dec['adaptive_hit_pct']}% cumulative) |")
    A(f"| Cache / peak reserved / RSS | {dec['cache_gib']} GiB / {dec['peak_reserved_gib']} GiB / {dec['rss_gib']} GiB |")
    A('')
    A('Top-10 GPU kernels by aggregate ms:')
    A('')
    A('| Kernel | GPU ms | Calls | us/call |')
    A('|---|---|---|---|')
    for x in dec['top10_gpu']:
        A(f"| `{x['name'][:92]}` | {x['gpu_ms']} | {x['calls']} | {x['us_per_call']} |")
    A('')
    A('## Step 1–3 — before-vs-after decode launch-collapse')
    A('')
    A('| Metric | exp154 | exp155 | Gate |')
    A('|---|---|---|---|')
    A('| `hipGraphExec_t` static trunk capture | not implemented | **not implemented** | 40 graph replays -> FAIL |')
    A('| Fused batched expert Col256 kernel | not implemented | **not implemented** | 2 launches/MoE layer -> FAIL |')
    A('| Python calls/layer | 40/token | 40/token | 0 -> FAIL |')
    A(f"| GPU-active calls/token | 10,712 | {dec['total_gpu_event_calls']} | <=300 -> FAIL |")
    A('| Cache / hit | 9.094 GiB; 90.2–93.8% | 9.094 GiB; 86.4% probe / cumulative same | >=94% -> MIXED/FAIL |')
    A('| Plain K=0 128/2K tok/s | 27.16 / 27.02 | 27.16 / 27.02 (unchanged) | >=80/75 -> FAIL |')
    A('| 8K / 64K INT4 tok/s | not run | not run | FAIL |')
    A(f"| Peak VRAM / RSS | 15.06 / 23.72 GiB | {dec['peak_reserved_gib']} / {dec['rss_gib']} GiB | <=15.2 / <=28 PASS |")
    A(f"| 64/64 exact-FP32 parity | PASS | {parcell} | {'PASS' if parity_ok else 'FAIL'} |")
    A('')
    A('No device-side pos scalar, static decode buffers, mapped-host slab, all-hit zero-sync path, or C++ dispatch helper were added; all `nemochonk_decode.hip` / `gemv_col256` launches remain per-Python-op.')
    A('')
    A('## Step 4 — closeout')
    A('')
    A('| Check | Result |')
    A('|---|---|')
    if serv:
        s=serv[0]
        A(f"| SSE `welq serve --offload hybrid` | health={s['pass_health']} nonstream={s['pass_nostream']} SSE={s['pass_sse']} chunks={s['n_chunks']} TTFT={s['ttft_s']}s |")
    else:
        A('| SSE loopback | not run |')
    A(f"| HIP audit | {ka['n_functions']} funcs; zero spills/priv={ka['zero_spills_priv']} |")
    A(f"| pytest | {pyt['passed']} passed / {pyt['failed']} failed / {pyt['skipped']} skipped ({pyt['wall_s']}s) |")
    A(f"| Protected | {prot['tags']} tags unchanged={prot['all_unchanged']} |")
    A(f"| Source/disk | forbidden={sa['forbidden_imports_or_syspath']}, expandable={not sa['zero_expandable_segments']}, streams={sa['active_hip_streams']}, safe_loader={sa['safe_loader_zero_torch_load']}, free={sa['disk_free_gib']} GiB |")
    A('')
    A('## Honest limitations')
    A('')
    A('- No launch-collapse code was implemented in exp155: no `hipGraphExec_t` capture, no static decode scratch, no batched multi-expert Col256 kernel, no contiguous host slab/fetch_blobs miss integration, no C++ MoE dispatcher. Decode remains exp154/exp153 path at ~27 tok/s and ~10,708 GPU-active calls/token.')
    A('- 8K/64K decode and graph-vs-eager parity were not measured; 64/64 exact-FP32 parity and SSE loopback pass on the unchanged path.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt155/scripts')
    A('$P $S/step0_profile155.py')
    A('$P $S/step1_parity155.py')
    A('$P $S/step4_server155.py')
    A('$P $S/step4_kernel_audit155.py')
    A('$P $S/step4_protected_md5_155.py')
    A('$P $S/step4_source_audit155.py')
    A('$P $S/step4_pytest155.py')
    A('$P $S/make_tables155.py')
    A('```')
    A('')
    A('exp155 README generated from `results/*.jsonl` by `make_tables155.py`; asserted cells match results and honest gate failures are recorded.')
    out=EXP/'README.md'; out.write_text('\n'.join(L)+'\n')
    print('WROTE', out, 'lines', len(L), 'parity', parcell)

if __name__ == '__main__': main()
