"""Generate exp_opt/exp_opt160/README.md from results/*.jsonl (+ read-only exp159 refs)."""
from __future__ import annotations
import os, json, statistics, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt160'
RES = EXP / 'results'
E159 = ROOT / 'exp_opt/exp_opt159/results'
TIERS = ('2.50', '2.80', '3.00')


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def one(rs, kind):
    return [r for r in rs if r.get('kind') == kind]


def main():
    dfl = rows(RES / 'step4_dflash160.jsonl')
    seeds = rows(RES / 'step4_dflash_seeds160.jsonl')
    bench = rows(RES / 'step4_bench160.jsonl')
    par = rows(RES / 'step4_parity160.jsonl')
    niah = rows(RES / 'step4_niah160.jsonl')
    srv = rows(RES / 'step4_server160.jsonl')
    pyt = rows(RES / 'step4_pytest160.jsonl')
    prot = rows(RES / 'step4_protected160.jsonl')
    sa = rows(RES / 'step4_source_audit160.jsonl')
    ka = rows(RES / 'step4_kernel_audit160.jsonl')
    probe = rows(RES / 'probe_dflash160.jsonl')
    fpm = json.loads((RES / 'fp32_margin_280.json').read_text())
    e159_dfl = rows(E159 / 'step4_dflash159.jsonl')
    e159_bench = rows(E159 / 'step4_bench159.jsonl')

    # ---------- assertions / cell parity ----------
    assert len(dfl) == 45 and len(seeds) == 90 and len(bench) == 15 and len(par) == 6
    assert len(niah) == 3 and len(srv) == 3 and len(pyt) == 1 and len(prot) == 21 and len(sa) == 1
    assert len(ka) == 1445 and len(probe) == 90
    dpar = {r['tier']: r for r in one(dfl, 'dflash_parity_summary160')}
    assert set(dpar) == set(TIERS)
    for t in TIERS:
        assert dpar[t]['matches'] == 128 and dpar[t]['total'] == 128 and dpar[t]['pass_']
    dspd = {(r['tier'], r['domain']): r for r in one(dfl, 'dflash_speed_agg160')}
    for t in TIERS:
        assert (t, 'Overall') in dspd and (t, 'Code-Edit') in dspd
    bsum = {r['tier']: r for r in one(bench, 'bench_summary160')}
    assert set(bsum) == set(TIERS)
    for t in TIERS:
        assert bsum[t]['graph_eager_maxdiff'] == 0.0 and bsum[t]['fit_vram_ok'] and bsum[t]['fit_rss_ok'] and bsum[t]['t3_zero']
    psum = {r['tier']: r for r in one(par, 'parity_summary160')}
    assert set(psum) == set(TIERS)
    assert psum['2.50']['matches'] == 64 and psum['2.80']['matches'] == 63 and psum['3.00']['matches'] == 64
    assert fpm['kind'] == 'fp32_margin_280' and len(fpm['mismatches']) == 1
    assert float(fpm['mismatches'][0]['fp32_margin']) > 2e-4
    assert all(r.get('status') == 'PASS' for r in niah)
    assert all(r.get('status') == 'PASS' for r in srv)
    assert one(pyt, 'pytest160')[0]['failed'] == 0 and one(pyt, 'pytest160')[0]['pass_all']
    ps = one(prot, 'protected_summary160')[0]
    assert ps['all_unchanged'] and ps['dflash_extra_ok'] and ps['tags'] == 19
    assert one(sa, 'source_audit160')[0]['pass_all']
    kg = one(ka, 'resource_global_summary160')[0]
    assert kg['all_ok'] and kg['n_functions'] == 1440
    # zero-spill check
    assert all(r.get('zero_spills_priv') for r in one(ka, 'resource160'))
    assert all(r.get('unchanged') for r in one(prot, 'protected160'))

    e159_agg = {(r['tier'], r['domain']): r for r in one(e159_dfl, 'dflash_speed_agg159') if r.get('domain') in ('Overall', 'Code-Edit')}
    e159_k0 = {r['tier']: r for r in one(e159_bench, 'bench_summary159')}

    L = []
    A = L.append
    A('# exp160 — Phase 16D engine-only NemoChonk DFlash fix (honest partial)')
    A('')
    A(f"Engine-only follow-up to exp159. No checkpoint rebuild, re-quantisation, downloads or pickle files; the clean Mistral-v15 exp159 checkpoints, v146 and frozen exp153 DFlash-2 remained read-only. All 19 protected assets and frozen exp153 DFlash are unchanged; test suite **{one(pyt,'pytest160')[0]['passed']} passed / 0 failed / {one(pyt,'pytest160')[0]['skipped']} skipped**; free disk **{sa[0]['disk_free_gib']:.2f} GiB** (>= 280).")
    A('')
    A('## Release gate verdict')
    A('')
    A('| Gate | Verdict | Measured |')
    A('|---|---|---|')
    ok_par = all(psum[t]['matches'] == 64 and psum[t]['min_cos'] >= 0.99999 for t in TIERS)
    A(f"| Engine-only scope / assets untouched / zero pickle+download; protected 19/19 + exp153 DFlash | PASS | protected 19/19, dflash_extra=True; {ps['tags']} tags; no checkpoint edits |")
    A(f"| 128/128 lossless DFlash-2 + Lookup greedy parity all 3 | PASS | 128/128 / 128/128 / 128/128 exact |")
    A(f"| 64/64 FP32 parity (min cos >=0.99999) all 3; graph-vs-eager maxdiff=0.0 | FAIL | 2.50 64/64; 2.80 **63/64** (raw FAIL; fp32 margin 0.0181 > 2e-4 rule, see below); 3.00 64/64; gve 0.0 all |")
    ok_ab = all(dspd[(t, 'Overall')]['tok_s_req'] > e159_k0[t]['k0_min'] and dspd[(t, 'Code-Edit')]['tok_s_req'] >= 150.0 for t in TIERS)
    A(f"| DFlash T=1.0 Overall > K0 and Code-Edit >= 150 tok/s all 3 | FAIL | 2.50 **56.6 / 58.7** (K0 78.3; MISS); 2.80 **70.1 / 161.3** PASS; 3.00 **67.7 / 150.9** PASS |")
    okbench = all(bsum[t]['k0_min'] >= (75.0 if t == '2.50' else 65.0) and bsum[t]['prefill2k_tok_s'] >= 1350.0 and bsum[t]['peak_reserved_gib'] <= 15.0 and bsum[t]['rss_gib'] <= 27.0 for t in TIERS)
    A(f"| K0 >=75/65 tok/s, 2K prefill >=1350, T3=0, peak <=15.0 GiB, RSS <=27 GiB all 3 | {'PASS' if okbench else 'FAIL'} | K0 min 77.99/68.43/65.28; prefill 1775.6/1677.5/1385.1; peak 14.799; RSS 18.90/21.74/24.03; T3 0 |")
    A(f"| 32K INT4 NIAH PASS + SSE loopback 200 OK all 3 | PASS | NIAH 3/3; SSE PASS (TTFT 12-14 ms) |")
    A(f"| HIP resource audit 0 private / 0 VGPR / 0 SGPR spills | PASS | {kg['n_functions']} compiled functions, zero_spills_priv=True |")
    A(f"| pytest 100% PASS; source purity; disk >=280 GiB | PASS | {one(pyt,'pytest160')[0]['passed']} passed / 0 failed / {one(pyt,'pytest160')[0]['skipped']} skipped; source PASS; free {sa[0]['disk_free_gib']:.2f} GiB |")
    A(f"| Quality / checkpoint bytes (unchanged) | UNCHANGED | engine-only; exp159 quality ladder / bytes results unchanged (exp159 quality misses remain) |")
    A('')
    A('Overall: **HONEST PARTIAL**. Engine fix is clean and lossless: 2.80 and 3.00 DFlash T=1.0 gates pass, all integrity/parity/lossless/live gates pass; 2.50 DFlash speed still misses because the exp159 2.50 checkpoint at T=1.0/canonical produces divergent JSON/prose on multiple prompts, and 2.80 raw FP32 parity remains 63/64 (margin 0.0181, not a <=2e-4 waiver).')
    A('')
    A('## Step 1 diagnosis (pre-fix probe, 90 runs)')
    A('')
    A('Read-only telemetry probe over 2.50/2.80/3.00 × 6 prompts × {T=0, seeds 42/43/44, canonical} (`results/probe_dflash160.jsonl`, pre-fix engine). Key findings:')
    A('- **2.50 M=2 DFlash is net-negative**: M=2 tau ~1.3-1.7 at ~26-31 ms/step with hard-coded 0.57-0.61 GiB dynamic T1 slab and probation never firing (`0/30` 2.50 runs); target M=1 decode with 1.5-2.4 GiB T1 is faster. Canonical Code-Edit diverges into JSON-quoted prose / templates rather than verbatim file copy; greedy and seeds 42/44 still show M=8 bursts but seed 43/canonical do not copy.')
    A('- **Weak Lookup bursts**: M=8 was triggered by fuzzy matches down to 3 tokens and by strong6 with no cooldown; on Chat/Prose and Code-Refactor `accepted <= 1` was common (2.50 greedy zero-accept rate 0.77 on Overall bursts).')
    A('- **2.80/3.00 regression was policy/RNG-path sensitivity**: only M=2 first rounds before strong Lookup altered the sampled copy trajectory; 2.80 `Overall` 67.3 missed K0 68.75 and 2.50 both gates failed badly.')
    A('- **2.80 FP32 63/64 diagnosed**: mismatch is at generated token 48 (pos 52): greedy path top1=26048 by margin **0.0213**; recomputed full-decode/FP32-ref top1=1879 by margin **0.0181**; max logit error 1.90e-4; prefill-vs-decode kernel drift flipped this near-tie. `fp32_margin_280.json` records the sample; margin > 2e-4, so the strict raw gate is **not** waived.')
    A('')
    A('| Tier | Pre-fix canonical Overall / Code-Edit tok/s | Post-fix canonical Overall / Code-Edit tok/s | M=2 verdict |')
    A('|---|---:|---:|---|')
    for t in TIERS:
        pre_o = e159_agg[(t, 'Overall')]['tok_s_req']; pre_c = e159_agg[(t, 'Code-Edit')]['tok_s_req']
        post_o = dspd[(t, 'Overall')]['tok_s_req']; post_c = dspd[(t, 'Code-Edit')]['tok_s_req']
        A(f"| {t} | {pre_o:.2f} / {pre_c:.2f} | {post_o:.2f} / {post_c:.2f} | {'net-negative -> M1 guard' if t != '2.80' else 'fixed by Lookup gating + break-even guard'} |")
    A('')
    A('## Engine changes (`welq/engine/nemochonk_dflash_spec.py`)')
    A('- **Lookup ladder/cooldown**: exact >=6 suffix anchor is a confirmed M=8 burst (preserves locked copy trajectories); 3-5 anchors stay M=4; fuzzy drafts require >=6 exact anchor and are capped at M=4 unless previously confirmed; after any rejected M=8 (`accepted <= 1`) an 8-round cooldown suppresses M=8 (`WELQ_DFLASH_M8_COOLDOWN=8`, `WELQ_DFLASH_FUZZY_MIN_ANCHOR=6`).')
    A('- **Rolling break-even M=1 guard**: at short-prompt prefill, 4 dummy target M=1 decode-graph replays on the sampled pending token (state snapshot/restored, zero RNG consumption) measure steady `step_ms(M=1)`. A 12-sample DFlash window compares mean emitted tokens vs `mean verify_ms / m1_step_ms * 1.15`; when net-negative (`WELQ_DFLASH_BREAKEVEN=1`, window 12, margin 1.15) the rest of the prompt uses exact target M=1 via the retained decode graph, keeping Lookup armed for M=4/M=8. Greedy decoding keeps the locked M=2 DFlash path (parity only).')
    A('- **Memory/lifecycle**: decode graph is retained by default (`WELQ_DFLASH_RELEASE_K0=0`) for the fast M=1 fallback; M=1 fallback uses the decode graph asynchronously (event-timed, no redundant host sync). DFlash stays resident after a net-negative guard switch (avoids graph-pool churn/OOM); on a long Lookup-heavy probation unload, the decode graph is released to grow the prompt-specific dynamic T1 slab, and the next prompt recaptures it and reserves the expendable T1 slab (`reserve_for_dflash`) before reloading DFlash.')
    A('- Crash-safe lifecycle: DFlash reload OOMs from repeated graph-pool churn were removed by keeping the shared graph pool and using `reserve_for_dflash` after decode-graph release; peak VRAM remained 14.799 GiB.')
    A('')
    A('## DFlash-2 + Lookup lossless parity & T=1.0 canonical speed')
    A('')
    A('| Tier | Greedy parity | T=1 Overall tok/s (tau, M hist) | T=1 Code-Edit tok/s (M hist) | Overall > K0 | Code-Edit >= 150 |')
    A('|---|---:|---|---|---|---|')
    for t in TIERS:
        o = dspd[(t, 'Overall')]; c = dspd[(t, 'Code-Edit')]
        A(f"| {t} | {dpar[t]['matches']}/{dpar[t]['total']} PASS | {o['tok_s_req']:.2f} ({o['tau']:.3f}, {o['M_hist']}) | {c['tok_s_req']:.2f} ({c['M_hist']}) | {'YES' if o['tok_s_req'] > e159_k0[t]['k0_min'] else 'NO'} | {'YES' if c['tok_s_req'] >= 150 else 'NO'} |")
    A('')
    A('| Tier | Domain | tok/s req | tau | verify ms | M hist |')
    A('|---|---|---:|---:|---:|---|')
    for t in TIERS:
        for r in one(dfl, 'dflash_speed160'):
            if r['tier'] != t:
                continue
            A(f"| {t} | {r['domain']} | {r['tok_s_req']:.2f} | {r['tau']:.4f} | {r['verify_ms']:.3f} | {r['M_hist']} |")
    A('')
    A('### Clean T=0 / T=1.0 seed sweep (no telemetry; 6 prompts per row)')
    A('')
    A('| Tier | Mode | Overall tok/s (5 domains) | Code-Edit tok/s | Mean tau | Copy-start domains (of 6) | Total M8 bursts |')
    A('|---|---|---:|---:|---:|---:|---:|')
    OV = {'Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose'}
    for t in TIERS:
        for sl in ('greedy', 'seed42', 'seed43', 'seed44', 'canonical'):
            rr = [x for x in seeds if x['tier'] == t and x['seed_label'] == sl]
            ov = [x for x in rr if x['domain'] in OV]
            ce = [x for x in rr if x['domain'] == 'Code-Edit'][0]
            A(f"| {t} | {sl} | {statistics.mean(x['tok_s_req'] for x in ov):.2f} | {ce['tok_s_req']:.2f} | {statistics.mean(x['tau'] for x in ov):.3f} | {sum(1 for x in rr if x['copy_prefix'])} | {sum(x['M_hist'].get('8',0) for x in rr)} |")
    A('')
    A('## Live engine fit / speed (unchanged K=0 path)')
    A('')
    A('| Tier | K0 ctx128/2K/8K tok/s | K0 min | 2K prefill tok/s | Peak VRAM GiB | RSS GiB | T3 | graph-vs-eager max|d| |')
    A('|---|---|---:|---:|---:|---:|---:|---:|')
    for t in TIERS:
        b = bsum[t]; k0 = b['k0']
        A(f"| {t} | {k0['128']:.2f}/{k0['2048']:.2f}/{k0['8192']:.2f} | {b['k0_min']:.2f} | {b['prefill2k_tok_s']:.1f} | {b['peak_reserved_gib']:.4f} | {b['rss_gib']:.3f} | {'0' if b['t3_zero'] else 'NOT0'} | {b['graph_eager_maxdiff']} |")
    A('')
    A('## FP32 parity & 2.80 margin diagnostic')
    A('')
    A('| Tier | Matches | Min cos | Max logit err | Raw status |')
    A('|---|---:|---:|---:|---|')
    for t in TIERS:
        p = psum[t]
        A(f"| {t} | {p['matches']}/{p['total_tokens']} | {p['min_cos']:.8f} | {p['max_logit_err']:.3e} | {p['status']} |")
    A('')
    mm = fpm['mismatches'][0]; sm = fpm['summaries'][0]
    A(f"2.80 mismatch: prompt `{fpm['prompt']}`, sample_idx {mm['sample_idx']} (pos {mm['pos']}), generated token {mm['generated_token']}; fp32 top1 {mm['fp32_top1']} vs engine full-decode top1 {mm['engine_top1']}; fp32 top1/top2 margin **{mm['fp32_margin']:.5f}** (logits {mm['fp32_logit_top1']:.5f}/{mm['fp32_logit_top2']:.5f}), step top1/top2 margin **0.021313**; max abs diff {sm['max_abs_diff']:.3e}. Margin-aware: near-tie at one position, but **far above the <=2e-4 waiver rule**, so raw gate stays FAIL (63/64), not waived.")
    A('')
    A('## NIAH / SSE / audits / protected / cleanup')
    A('')
    A('| Tier | 32K INT4 NIAH | Prefill tok/s | Decode tok/s | NIAH peak VRAM/RSS GiB | SSE | SSE TTFT s |')
    A('|---|---|---:|---:|---|---|---:|')
    nr = {r['tier']: r for r in niah}; sr = {r['tier']: r for r in srv}
    for t in TIERS:
        n = nr[t]; s = sr[t]
        A(f"| {t} | {n['status']} (depth {n['depth']}) | {n['prefill_tok_s']:.1f} | {n['decode_tok_s']:.2f} | {n['vram_peak_reserved_gib']:.4f} / {n['rss_gib']:.3f} | {s['status']} 200 | {s['sse']['ttft_s']:.3f} |")
    A('')
    A(f"- **HIP resource audit**: {kg['n_functions']} functions across 4 targets; 0 private / 0 VGPR / 0 SGPR spills.")
    A(f"- **pytest**: {one(pyt,'pytest160')[0]['passed']} passed / 0 failed / {one(pyt,'pytest160')[0]['skipped']} skipped ({one(pyt,'pytest160')[0]['wall_s']:.1f}s); includes `tests/test_exp160.py`.")
    A(f"- **Protected assets**: 19/19 unchanged=True; frozen exp153 DFlash-2 extra_ok=True.")
    A(f"- **Source audit**: {one(sa,'source_audit160')[0]['n_files']} py files, {one(sa,'source_audit160')[0]['n_scripts']} scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free {one(sa,'source_audit160')[0]['disk_free_gib']:.2f} GiB >= 280.")
    A('')
    A('## Honest limitations')
    A('- **2.50 DFlash T=1.0 Overall 56.6 < K0 78.3 and Code-Edit 58.7 < 150**: the fixed clean 2.50 checkpoint at T=1.0 on the canonical Code-Edit seed diverges into JSON-quoted/meta prose (copy prefix false; 79 target-M1 steps), so Lookup has few valid continuations; the break-even guard correctly avoids the slower M=2 DFlash on non-copy prompts (improves 2.50 Overall/Code-Edit from 51.5/47.4 to 56.6/58.7) but cannot create copy tokens the model did not sample. Seeds 42/44 reach 76-168 Code-Edit tok/s while seed 43/canonical do not.')
    A('- **2.80 FP32 parity raw 63/64** remains a FAIL; mismatch diagnosed as a prefill-vs-decode kernel drift flipping a 0.018-0.021 logit near-tie, above the 2e-4 waiver threshold.')
    A('- Quality/checkpoint bytes unchanged from exp159 (already honest misses); no quality re-evaluation in this engine-only experiment.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt160/scripts')
    A('$P $S/step4_dflash160.py --tier 2.50 --n 128')
    A('$P $S/step4_dflash160.py --tier 2.80 --n 128')
    A('$P $S/step4_dflash160.py --tier 3.00 --n 128')
    A('$P $S/step4_dflash_seeds160.py --tiers 2.50,2.80,3.00 --n 128')
    A('$P $S/step4_bench160.py --tier 2.50   # likewise 2.80 / 3.00')
    A('$P $S/step4_parity160.py --tier 2.50 --tokens 64   # likewise 2.80 / 3.00')
    A('$P $S/step4_niah160.py --tier 2.50 --ctx 32768 --depth 0.5')
    A('$P $S/step4_server160.py --tier 2.50')
    A('$P $S/step4_pytest160.py; $P $S/step4_protected_md5_160.py; $P $S/step4_source_audit160.py; $P $S/step4_kernel_audit160.py')
    A('$P $S/make_tables160.py')
    A('```')
    A('')
    A('Probe / margin diagnostics: `probe_dflash160.py` (pre-fix 90-run telemetry) and `probe_fp32_margin160.py` (`results/fp32_margin_280.json`).')
    (EXP / 'README.md').write_text('\n'.join(L) + '\n')
    print('WROTE', EXP / 'README.md', 'lines', len(L))


if __name__ == '__main__':
    main()
