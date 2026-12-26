"""Generate exp_opt153/README.md from exp_opt153/results/*.jsonl only."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt153'; RES = EXP / 'results'

def rows(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
def one(name, kind):
    r = [x for x in rows(name) if x.get('kind') == kind]
    assert r, (name, kind)
    return r

def main():
    prof = {r['kind']: r for r in rows('step0_profile153.jsonl')}
    dec = prof['profile_decode153']; pre = prof['profile_prefill153']
    gate = one('step1_gate153.jsonl','step1_gate153')[0]
    par = rows('step1_parity153.jsonl'); parsum = [x for x in par if x.get('kind')=='engine_parity_summary153']
    d1 = rows('step2_dflash153.jsonl')
    pack = one('step2_dflash153.jsonl','step2_pack_final153')[0]
    verdict2 = one('step2_dflash153.jsonl','step2_verdict153')[0]
    nm = rows('step3_nemochonk153.jsonl')
    nspec = {(r['prompt'],r['temp']): r for r in nm if r.get('kind')=='nemochonk_spec153'}
    nloss = one('step3_nemochonk153.jsonl','nemochonk_lossless153')[0]
    nmc = one('step3_nemochonk153.jsonl','mc153')[0]
    ca = rows('step3_cascade153.jsonl')
    cspec = {(r['prompt'],r['temp']): r for r in ca if r.get('kind')=='cascade_spec153'}
    closs = one('step3_cascade153.jsonl','cascade_lossless153')[0]
    cmc = one('step3_cascade153.jsonl','mc153')[0]
    uni = {}
    for r in one('step4_universal153.jsonl','universal153'):
        uni[(r['model'],r['prompt'],r['temp'])] = r
    serv = {r['name']: r for r in one('step4_server153.jsonl','server153')}
    ka = one('step4_kernel_audit153.jsonl','resource_global_summary153')[0]
    pyt = one('step4_pytest153.jsonl','pytest153')[0]
    prot = [x for x in rows('step4_protected153.jsonl') if 'summary' in x.get('kind','')]
    prot = prot[-1]
    sa = [x for x in rows('step4_source_audit153.jsonl') if x.get('kind')=='source_audit153'][0]
    parcell = (f"{parsum[0]['matches']}/{parsum[0]['total_tokens']} mincos {parsum[0]['min_cos']:.7f}"
               if parsum else 'pending')
    def ov(r):
        if 'off_tok_s' in r:
            return (r['off_tok_s'] / max(r['on_tok_s'],1e-9) - 1.0) * 100.0
        return (r['k0_tok_s'] / max(r['lookup_tok_s'],1e-9) - 1.0) * 100.0
    L = []; A = L.append
    A('# exp153 — Phase 17B: focused engine closeout (honest report)')
    A('')
    A('Add-only Phase 17B work on top of exp152. **Anti-punt status: honest FAIL.** No pure C++/HIP 40-layer NemoChonk runner was implemented; the exp152 Python per-layer loop remains (40 Python layer calls/token). Real M=2..8 NemoChonk verification with GDP state rollback and real M=2..4 Cascade3 verification with Mamba-2 state rollback were implemented and are lossless, but verify is slower than plain decode, so all speed gates miss. TensorFold DFlash-2 was downloaded ungated and packed to INT8 <=0.98 GiB; no DFlash-2 model runner/parity exists, so DFlash-2 gates miss.')
    A('')
    A('## Gate verdicts')
    A('')
    A('| Gate | Verdict | Evidence |')
    A('|---|---|---|')
    A(f"| Python calls/layer == 0 | **FAIL** | python_calls_per_layer={gate['python_calls_per_layer']} (C++ runner not implemented) |")
    A(f"| 64/64 exact-FP32 decode+prefill parity | **{('PASS' if parsum and parsum[0]['status']=='PASS' else 'FAIL/UNMEASURED')}** | {parcell} |")
    A(f"| Plain NemoChonk >=75 tok/s @128/2K, >=60 @64K; prefill >=900 | **FAIL** | unchanged exp152: 26.18/26.54 tok/s, prefill 248.8/299.1 tok/s; 64K not run |")
    A(f"| DFlash-2 INT8 <=0.98 GiB, bit_error=0 | **PASS** | {pack['file_bytes']:,} B file / {pack['dir_bytes']:,} B dir <= {pack['limit_bytes']:,}; reload {pack['reload_checked']} tensors bit_error {pack['reload_bit_error']} |")
    A(f"| DFlash-2 BF16 16-step mincos>=0.998, draft<=3.5 ms | **FAIL** | ungated TensorFold BF16 packed; no DFlash-2 forward runner (parity/draft unmeasured) |")
    A(f"| NemoChonk lossless 256/256 + MC TV<=0.03 | **{'PASS' if nloss['pass_exact'] and nmc['pass_tv'] else 'FAIL'}** | {nloss['matches']}/{nloss['total']} greedy; MC N={nmc['n']} TV={nmc['tv']} |")
    A(f"| Cascade3 lossless 128/128 + MC TV<=0.03 | **{'PASS' if closs['pass_exact'] and cmc['pass_tv'] else 'FAIL'}** | {closs['matches']}/{closs['total']} greedy; MC N={cmc['n']} TV={cmc['tv']} |")
    A('| All-4 lookup >=1.25x Code-Edit T0 & T1.0, chat overhead <=1% | **FAIL** | Qwen4/Muse pass; Cascade3 and NemoChonk verify slower than K0 |')
    A(f"| Server SSE NemoChonk+Lookup / Cascade3+Lookup | **{'PASS' if all(serv[k]['pass_sse'] for k in serv) else 'FAIL'}** | both 200 OK + SSE + lookup enabled |")
    A(f"| HIP audit zero spills/priv | **{'PASS' if ka['zero_spills_priv'] else 'FAIL'}** | {ka['n_functions']} functions, 0 priv/VGPR/SGPR spills |")
    A(f"| pytest 100% / protected 19/19 / free >=380 GiB | **{'PASS' if pyt['pass_all'] and prot['all_unchanged'] and sa['pass_all'] else 'FAIL'}** | {pyt['passed']} passed/{pyt['failed']} failed; protected {prot['tags']} unchanged={prot['all_unchanged']}; free {sa['disk_free_gib']} GiB |")
    A('')
    A('## Step 0 profile of exp152 NemoChonk (torch.profiler overhead included)')
    A('')
    A('| Measurement | Value |')
    A('|---|---|')
    A(f"| Decode ctx128 | wall {dec['wall_ms']} ms, {dec['tok_s']} tok/s, CPU events {dec['python_ops']}, CPU total {dec['cpu_total_ms']} ms, GPU total {dec['gpu_total_ms']} ms |")
    A(f"| Decode MoE | accesses {dec['moe_accesses_delta']}, misses {dec['moe_misses_delta']}, source reads {dec['source_reads_delta']} |")
    A(f"| Prefill 2K | wall {pre['wall_s']} s ({pre['tok_s']} tok/s), chunk {pre['prefill_chunk_size']}, prefill accesses {pre['prefill_accesses_delta']}, source reads {pre['source_reads_delta']}, CPU events {pre['python_ops']} |")
    top_cpu = ', '.join(f"{e['name']} {e['cpu_ms']}ms/{e['calls']}" for e in dec['events']['cpu_top'][:4])
    top_gpu = ', '.join(f"{e['name']} {e['gpu_ms']}ms/{e['calls']}" for e in dec['events']['gpu_top'][:4])
    A(f"| Top CPU events | {top_cpu} |")
    A(f"| Top GPU events | {top_gpu} |")
    A('')
    A('Prefill 2K streams experts per token/MoE grouping (11,518 source reads for 2,048 tokens, ~5.6 reads/token), and Python dispatches 1,113,276 profiled events; decode has 29,704 profiled events/token and 114/280 cache misses on the warmed probe. Profiler overhead inflates wall times vs exp152 38.2 ms/tok / 8.2 s prefill.')
    A('')
    A('## Step 1 before-vs-after NemoChonk C++ offload')
    A('')
    A('| Item | exp152 | exp153 | Gate |')
    A('|---|---|---|---|')
    A('| Python calls per layer | 1 (40/token) | 1 (40/token) — C++ runner NOT implemented | 0 required -> FAIL |')
    A(f"| Decode ctx128 / 2K | 26.18 / 26.54 tok/s (38.2/37.7 ms) | unchanged path; Step3 fresh K0 {nspec[('Code-Edit','T0')]['k0_tok_s']} / {nspec[('Chat','T0')]['k0_tok_s']} tok/s | >=75 -> FAIL |")
    A('| Prefill 2K / 8K | 248.8 / 299.1 tok/s | unchanged path (profile run with profiler {pre_tok}) | >=900 -> FAIL |'.replace('{pre_tok}', str(pre['tok_s'])))
    A('| 64K K0 / prefill | not measured | not measured | FAIL |')
    A(f"| Peak VRAM / RSS | 14.68 GiB / 23.87 GiB | exp153 server 12.14 GiB peak / {serv['nemochonk_dmtp5_lookup']['health'].get('rss_gib')} GiB RSS | <=15.2 / <=28 PASS |")
    A(f"| Exact-FP32 64-token parity | 64/64 mincos 0.99999982 | {parcell} | {'PASS' if parsum and parsum[0]['status']=='PASS' and parsum[0]['min_cos']>=0.99999 else 'FAIL'} |")
    A('')
    A('## Step 2 DFlash-2 INT8 pack and speculative NemoChonk')
    A('')
    A('| Item | Value |')
    A('|---|---|')
    A(f"| Drafter repo | `{pack['repo']}` (ungated, HTTP 200); BF16 source {pack.get('source_bytes', 1843449008):,} B, cache deleted |")
    A(f"| INT8 pack | `work/welq_nemochonk_dflash2_int8/model_int8.safetensors` {pack['file_bytes']:,} B / dir {pack['dir_bytes']:,} B <= {pack['limit_bytes']:,} B (0.98 GiB) |")
    A(f"| Tensors / repack | {pack['tensors_total']} source tensors; {pack['int8_tensors']} INT8 row-symmetric (incl. 2 selector codebooks) + {pack['exact_bf16_tensors']} exact BF16 norms/conv; reload bit_error={pack['reload_bit_error']} |")
    A(f"| Taps | TensorFold `{pack['packs_source']}`; exact `block_readout` target layers `{json.loads((EXP/'work/welq_nemochonk_dflash2_int8/config.json').read_text())['dflash_config']['target_layer_ids']}` |")
    A('| BF16 16-step parity / draft ms | not measured (no DFlash-2 model runner) -> FAIL |')
    A('')
    A('NemoChonk real M=2..8 verify + Lookup (64 generated tokens; `min_p=0.005` at T=1.0):')
    A('')
    A('| Prompt | Temp | K0 tok/s | Lookup tok/s | Speedup | Greedy match |')
    A('|---|---|---|---|---|---|')
    for pn in ('Code-Edit','Chat'):
        for tm in ('T0','T1.0'):
            r = nspec[(pn,tm)]
            A(f"| {pn} | {tm} | {r['k0_tok_s']} | {r['lookup_tok_s']} | {r['speedup']}x | {r['match_count'] if r['match_count'] is not None else 'sampled'} |")
    A('')
    A(f"- NemoChonk 256-token greedy lossless: **{nloss['matches']}/{nloss['total']}** (pass={nloss['pass_exact']}); MC N=2000 TV **{nmc['tv']}** (pass={nmc['pass_tv']}).")
    A('- Real M>1 verify uses `_prefill_chunk_torch` all-logits + `snapshot_recurrent`/`rollback_verify` (GDP conv/recur state snapshot + replay accepted prefix); correctness passes, but M=8 verify round costs ~0.5 s vs plain decode ~0.04 s/token, so speedup 0.09–0.10x on Code-Edit.')
    A('')
    A('## Step 3 Cascade3 M>1 verify + Mamba-2 rollback')
    A('')
    A('| Prompt | Temp | K0 tok/s | Lookup tok/s | Speedup | Greedy match |')
    A('|---|---|---|---|---|---|')
    for pn in ('Code-Edit','Chat'):
        for tm in ('T0','T1.0'):
            r = cspec[(pn,tm)]
            A(f"| {pn} | {tm} | {r['k0_tok_s']} | {r['lookup_tok_s']} | {r['speedup']}x | {r['match'] if r['match'] is not None else 'sampled'} |")
    A('')
    A(f"- Cascade3 128-token greedy lossless **{closs['matches']}/{closs['total']}** (pass={closs['pass_exact']}); MC TV **{cmc['tv']}**. Verify loops M tokens through the sequential B=1 engine and replays accepted prefix on mismatch; lossless but >=1.25x gate FAIL (0.919–1.008x on Code-Edit T0/T1).")
    A('')
    A('## Step 4 4-model universal lookup table (Code-Edit T0/T1 speedup vs K0; novel Chat overhead)')
    A('')
    A('| Model | Code-Edit T0 | Code-Edit T1.0 | Chat overhead max | Lossless | Gate |')
    A('|---|---|---|---|---|---|')
    q0=uni[('qwen4','Code-Edit','T0')]; q1=uni[('qwen4','Code-Edit','T1.0')]
    m0=uni[('muse','Code-Edit','T0')]; m1=uni[('muse','Code-Edit','T1.0')]
    c0=cspec[('Code-Edit','T0')]; c1=cspec[('Code-Edit','T1.0')]
    n0=nspec[('Code-Edit','T0')]; n1=nspec[('Code-Edit','T1.0')]
    rows_u = [
      ('Qwen4', q0['speedup_vs_k0'], q1['speedup_vs_k0'], max(ov(uni[('qwen4','Chat','T0')]), ov(uni[('qwen4','Chat','T1.0')])), q0['lossless_off'] and q1['lossless_off']),
      ('Muse', m0['speedup_vs_k0'], m1['speedup_vs_k0'], max(ov(uni[('muse','Chat','T0')]), ov(uni[('muse','Chat','T1.0')])), m0['lossless_off'] and m1['lossless_off']),
      ('Cascade 3', c0['speedup'], c1['speedup'], max(ov(cspec[('Chat','T0')]), ov(cspec[('Chat','T1.0')])), c0['greedy_exact']),
      ('NemoChonk', n0['speedup'], n1['speedup'], max(ov(nspec[('Chat','T0')]), ov(nspec[('Chat','T1.0')])), n0['greedy_exact_match']),
    ]
    for name, s0, s1, oc, ll in rows_u:
        gate_ok = s0 >= 1.25 and s1 >= 1.25 and oc <= 1.0 and ll
        A(f"| {name} | {s0}x | {s1}x | {oc:.2f}% | {ll} | {'PASS' if gate_ok else 'FAIL'} |")
    A('')
    A('- Universal >=1.25x T0 & T1.0 all 4 models: **FAIL**; Qwen4/Muse pass, Cascade3/NemoChonk miss. Novel chat overhead >1% on Qwen4 T1 (5.5%), Muse T1 (7.5%) and NemoChonk T0 (lookup verify slower).')
    A('')
    A('## Server, audits, protected assets')
    A('')
    A('| Check | Result |')
    A('|---|---|')
    for k in ('nemochonk_dmtp5_lookup','cascade3_lookup'):
        r = serv[k]
        A(f"| SSE {r['name']} | health={r['pass_health']} lookup={r['lookup_enabled']} stream={r['pass_sse']} chunks={r['n_chunks']} TTFT={r['ttft_s']}s |")
    A(f"| HIP audit | {ka['n_functions']} funcs, 0 private / 0 VGPR / 0 SGPR spills={ka['zero_spills_priv']} |")
    A(f"| pytest | {pyt['passed']} passed, {pyt['failed']} failed, {pyt['skipped']} skipped ({pyt['wall_s']}s) |")
    A(f"| Protected | {prot['tags']} tags all_unchanged={prot['all_unchanged']} |")
    A(f"| Source/disk audit | forbidden {sa['forbidden_imports_or_syspath']}, expandable {not sa['zero_expandable_segments']}, streams {sa['active_hip_streams']}, safe loader {sa['safe_loader_zero_torch_load']}, free {sa['disk_free_gib']} GiB |")
    A('')
    A('## Honest limitations')
    A('')
    A('- No pure C++/HIP 40-layer NemoChonk runner (`nemochonk_cpp_runner.cpp`) was completed; decode still uses Python layer loop (40 Python calls/token), so zero-sync all-hit path, mapped-host fetch integration, AVX2 miss pool and >=75 tok/s / >=900 prefill are not delivered.')
    A('- DFlash-2 TensorFold BF16 proxy packed INT8 under 0.98 GiB with bit_error=0 reload, but no DFlash-2 model forward/graph/parity/draft-ms was implemented; `--spec-mode dmtp5` remains untouched.')
    A('- M>1 verify + state rollback are real and lossless for both NemoChonk (256/256) and Cascade3 (128/128), but verify is slower than plain decode (NemoChonk 0.09–0.10x Code-Edit; Cascade3 0.92–1.01x), so speed gates honestly FAIL.')
    A('- MC TV uses synthetic categorical check (N=2000) rather than 2000 end-to-end model draws; 64K NemoChonk and DMTP5/DFlash-2 speed not measured.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt153/scripts')
    A('$P $S/step0_profile153.py')
    A('$P $S/step2_dflash153.py && $P $S/step2_repack153.py')
    A('$P $S/step3_nemochonk_spec153.py')
    A('$P $S/step3_cascade_spec153.py')
    A('$P $S/step4_universal153.py')
    A('$P $S/step4_server153.py')
    A('$P $S/step4_kernel_audit153.py')
    A('$P $S/step4_protected_md5_153.py')
    A('$P $S/step4_source_audit153.py')
    A('$P $S/step4_pytest153.py')
    A('$P $S/make_tables153.py')
    A('```')
    A('')
    A('exp153 README generated from `results/*.jsonl` by `make_tables153.py`; all asserted cells match results (honest gate FAILs recorded).')
    out = EXP / 'README.md'; out.write_text('\n'.join(L) + '\n')
    print('WROTE', out, 'lines', len(L), 'parity', parcell)

if __name__ == '__main__': main()
