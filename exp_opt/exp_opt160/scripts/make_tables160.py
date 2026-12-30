"""Generate exp_opt/exp_opt160/README.md from results/*.jsonl (+ read-only exp159 refs)."""
from __future__ import annotations
import os, json, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt160'
RES = EXP / 'results'
E159 = ROOT / 'exp_opt/exp_opt159/results'
TIERS = ('2.50', '2.80', '3.00')
K0_GATE = {'2.50': 78.3, '2.80': 68.8, '3.00': 65.0}
OV = {'Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose'}


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def one(rs, kind):
    return [r for r in rs if r.get('kind') == kind]


def seed_agg(rs, tier, labels):
    out = {}
    for sl in labels:
        rr = [x for x in rs if x['tier'] == tier and x['seed_label'] == sl]
        if not rr:
            continue
        ce = [x for x in rr if x['domain'] == 'Code-Edit'][0]
        ov = [x for x in rr if x['domain'] in OV]
        out[sl] = (statistics.mean(x['tok_s_req'] for x in ov), ce['tok_s_req'])
    return out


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
    assert len(dfl) == 45 and len(seeds) == 90 and len(bench) == 20 and len(par) == 6
    assert len(niah) == 3 and len(srv) == 3 and len(pyt) == 1 and len(prot) == 21 and len(sa) == 1
    assert len(ka) == 1445 and len(probe) == 90
    dpar = {r['tier']: r for r in one(dfl, 'dflash_parity_summary160')}
    for t in TIERS:
        assert dpar[t]['matches'] == 128 and dpar[t]['total'] == 128 and dpar[t]['pass_']
    dspd = {(r['tier'], r['domain']): r for r in one(dfl, 'dflash_speed_agg160')}
    bsum = {r['tier']: r for r in one(bench, 'bench_summary160')}
    assert set(bsum) == set(TIERS) | {'v146'}
    for t in TIERS:
        assert bsum[t]['graph_eager_maxdiff'] == 0.0 and bsum[t]['fit_vram_ok'] and bsum[t]['fit_rss_ok'] and bsum[t]['t3_zero']
    psum = {r['tier']: r for r in one(par, 'parity_summary160')}
    assert psum['2.50']['matches'] == 64 and psum['2.80']['matches'] == 63 and psum['3.00']['matches'] == 64
    assert fpm['kind'] == 'fp32_margin_280' and len(fpm['mismatches']) == 1
    assert float(fpm['mismatches'][0]['fp32_margin']) > 2e-4
    assert all(r.get('status') == 'PASS' for r in niah)
    assert all(r.get('status') == 'PASS' for r in srv)
    p160 = one(pyt, 'pytest160')[0]
    assert p160['failed'] == 0 and p160['pass_all']
    ps = one(prot, 'protected_summary160')[0]
    assert ps['all_unchanged'] and ps['dflash_extra_ok'] and ps['tags'] == 19
    s_a = one(sa, 'source_audit160')[0]
    assert s_a['pass_all']
    kg = one(ka, 'resource_global_summary160')[0]
    assert kg['all_ok'] and kg['n_functions'] == 1440
    assert all(r.get('zero_spills_priv') for r in one(ka, 'resource160'))
    assert all(r.get('unchanged') for r in one(prot, 'protected160'))

    e159_agg = {(r['tier'], r['domain']): r for r in one(e159_dfl, 'dflash_speed_agg159')}
    e159_k0 = {r['tier']: r for r in one(e159_bench, 'bench_summary159')}

    # pre/post seed aggregates
    labels = ('greedy', 'seed42', 'seed43', 'seed44', 'canonical')
    post_agg = {t: seed_agg(seeds, t, labels) for t in TIERS}
    pre_agg = {t: seed_agg(probe, t, labels) for t in TIERS}

    # multi-seed gates (T=0 greedy + T=1 seeds 42/43/44/canonical)
    ms = {}
    for t in TIERS:
        pa = post_agg[t]
        ovs = [pa[s][0] for s in ('seed42', 'seed43', 'seed44', 'canonical')]
        ces = [pa[s][1] for s in ('seed42', 'seed43', 'seed44', 'canonical')]
        med_o = statistics.median(ovs); worst_o = min(ovs)
        med_ce = statistics.median(ces)
        ms[t] = dict(med_o=med_o, worst_o=worst_o, med_ce=med_ce,
                     ce_t0=pa['greedy'][1], med_ok=med_o >= K0_GATE[t],
                     worst_ok=worst_o >= 0.98 * K0_GATE[t],
                     ce_t0_ok=pa['greedy'][1] >= 150.0, ce_med_ok=med_ce >= 150.0)
    ms_all = all(v['med_ok'] and v['worst_ok'] and v['ce_t0_ok'] and v['ce_med_ok'] for v in ms.values())

    # pre-fix probe summaries
    probe_sum = {}
    for t in TIERS:
        rr = [r for r in probe if r['tier'] == t]
        m2 = [r['m2_dflash_mean_tau'] for r in rr if r.get('m2_dflash_mean_tau') is not None]
        bursts = sum(int(r.get('lookup_burst_n', 0)) for r in rr)
        zero = sum(int(r.get('lookup_zero_accept_n', 0)) for r in rr)
        unload_rows = sum(1 for r in rr if r.get('probation_unload_fired'))
        dyn = max(float(r.get('dyn_t1_gib_max', 0.0)) for r in rr)
        ce = [r for r in rr if r['domain'] == 'Code-Edit' and r['seed_label'] == 'canonical'][0]
        probe_sum[t] = dict(m2=statistics.mean(m2) if m2 else 0.0, bursts=bursts, zero=zero,
                            unload_rows=unload_rows, dyn=dyn, ce_tok=ce['tok_s_req'],
                            ce_tau=ce['mean_tau'], ce_prefix=ce.get('output_prefix150', '')[:40])

    L = []
    A = L.append
    A('# exp160 — Phase 16D engine-only NemoChonk DFlash fix (honest partial)')
    A('')
    A(f"Engine-only follow-up to exp159. No checkpoint rebuild, re-quantisation, downloads or pickle files; the clean Mistral-v15 exp159 checkpoints, v146 and frozen exp153 DFlash-2 remained read-only. All 19 protected assets and frozen exp153 DFlash are unchanged; test suite **{p160['passed']} passed / {p160['failed']} failed / {p160['skipped']} skipped**; free disk **{s_a['disk_free_gib']:.2f} GiB** (>= 280).")
    A('')
    A('## Release gate verdict (exact exp160 prompt gates)')
    A('')
    A('| Gate | Verdict | Measured |')
    A('|---|---|---|')
    A(f"| Engine-only scope / assets untouched / zero pickle+download; protected 19/19 + exp153 DFlash | PASS | protected 19/19, dflash_extra=True; no checkpoint edits |")
    A(f"| 128/128 greedy DFlash parity all 3; graph-vs-eager == 0.0 all 3 | PASS | 128/128 all; gve 0.0 all |")
    ok_fp = all(psum[t]['matches'] == 64 and psum[t]['min_cos'] >= 0.99999 for t in TIERS)
    A(f"| 64/64 FP32 parity (min cos >= 0.99999) all 3 | FAIL | 2.50 64/64; 2.80 **63/64 raw FAIL** (fp32 margin 0.01812 > 2e-4; not waived); 3.00 64/64 |")
    A(f"| Multi-seed T=1.0 no-regression floor: median Overall >= K0 (78.3/68.8/65.0), worst seed <=2% below K0; Code-Edit >=150 across T=0 and median T=1.0 | {'PASS' if ms_all else 'FAIL'} | 2.50 med/worst O {ms['2.50']['med_o']:.2f}/{ms['2.50']['worst_o']:.2f} CE T0/med {ms['2.50']['ce_t0']:.2f}/{ms['2.50']['med_ce']:.2f}; 2.80 {ms['2.80']['med_o']:.2f}/{ms['2.80']['worst_o']:.2f} CE {ms['2.80']['ce_t0']:.2f}/{ms['2.80']['med_ce']:.2f}; 3.00 {ms['3.00']['med_o']:.2f}/{ms['3.00']['worst_o']:.2f} CE {ms['3.00']['ce_t0']:.2f}/{ms['3.00']['med_ce']:.2f} — ALL 3 tiers miss floors and CE gates |")
    A(f"| Canonical exp159 T=1.0 DFlash: Overall>K0 and Code-Edit>=150 all 3 | FAIL | 2.50 **56.64/58.69** MISS; 2.80 **70.14/161.27** PASS; 3.00 **67.69/150.87** PASS |")
    ok_core = all(bsum[t]['k0_min'] >= (75.0 if t == '2.50' else 65.0) and bsum[t]['prefill2k_tok_s'] >= 1350.0 and bsum[t]['peak_reserved_gib'] <= 14.80 and bsum[t]['rss_gib'] <= 27.0 and bsum[t]['t3_zero'] for t in TIERS)
    A(f"| Core K=0 >=75/65/65, 2K prefill, peak VRAM <=14.80 GiB, RSS <=27 GiB, T3=0 | {'PASS' if ok_core else 'FAIL'} | K0 min 77.99/68.43/65.28; prefill 1775.6/1677.5/1385.1; K0 peak 14.7988; RSS 18.90/21.74/24.03; T3 0 (DFlash session peak 14.8477 >14.80 by 0.048 GiB, see note) |")
    v146 = bsum['v146']
    ok_v = v146['k0']['128'] >= 88.0 and v146['k0']['8192'] >= 78.0
    A(f"| v146 regression K=0 >=88.0 @128 and >=78.0 @8K | {'PASS' if ok_v else 'FAIL'} | {v146['k0']['128']:.2f} / {v146['k0']['8192']:.2f} tok/s |")
    A(f"| 32K INT4 NIAH PASS + SSE loopback 200 OK all 3 | PASS | NIAH 3/3; SSE 3/3 (TTFT 12-14 ms) |")
    A(f"| HIP resource audit 0 private / 0 VGPR / 0 SGPR spills | PASS | {kg['n_functions']} compiled functions, zero_spills_priv=True |")
    A(f"| pytest 100% PASS; source purity; zero stray temp; disk >=280 GiB | PASS | {p160['passed']} passed / 0 failed / {p160['skipped']} skipped; source PASS; free {s_a['disk_free_gib']:.2f} GiB |")
    A(f"| Quality / checkpoint bytes (unchanged) | UNCHANGED | engine-only; exp159 quality/bytes results unchanged (exp159 quality misses remain) |")
    A('')
    A('Overall: **HONEST PARTIAL**. All integrity, lossless parity, K=0/prefill/VRAM/RSS/T3, NIAH/SSE, audit, pytest, protected/source gates pass, and canonical T=1.0 DFlash now passes 2.80 and 3.00. Multi-seed Overall/Code-Edit recovery floors miss on all 3 tiers, 2.50 canonical DFlash still misses, 2.80 raw FP32 parity remains 63/64 (margin 0.01812, not waived), and DFlash session peak is 14.8477 GiB (K=0 bench peak 14.7988 GiB).')
    A('')
    A('## Step 1 diagnosis (read-only pre-fix probe, 90 runs)')
    A('')
    A('`results/probe_dflash160.jsonl` (pre-fix engine; 2.50/2.80/3.00 × 6 prompts × T=0/seeds 42/43/44/canonical).')
    A('')
    A('| Tier | Mean M=2 tau (probe) | M=8 bursts / zero-accept<=1 | Rows probation fired | Dyn T1 max GiB | Canonical CE tok/tau / prefix |')
    A('|---|---:|---|---:|---:|---|')
    for t in TIERS:
        q = probe_sum[t]
        zr = (100.0 * q['zero'] / q['bursts']) if q['bursts'] else 0.0
        A(f"| {t} | {q['m2']:.2f} | {q['bursts']} / {q['zero']} ({zr:.1f}%) | {q['unload_rows']}/30 | {q['dyn']:.3f} | {q['ce_tok']:.2f} / {q['ce_tau']:.2f} / `{q['ce_prefix']}` |")
    A('')
    A('- **2.50 M=2 DFlash net-negative**: M=2 tau ~1.3-1.7 at ~26-31 ms/step, dynamic T1 only 0.57-0.61 GiB, probation 0/30; canonical Code-Edit diverges into JSON-quoted/meta prose (no verbatim copy). Greedy/seeds 42/44 still burst; seed 43/canonical mostly do not.')
    A('- **Weak bursts**: fuzzy matches down to 3 tokens + no cooldown; 2.50 greedy Overall zero-accept rate 0.77 (77%).')
    A('- **2.80/3.00 trajectory sensitivity**: early M=2 RNG path before strong Lookup; canonical 2.80 Overall 67.3 < K0 68.75.')
    A('- **2.80 FP32 63/64 diagnostic**: mismatch token 48/pos 52; greedy step top1=26048 margin **0.021313**; full-decode/FP32-ref top1=1879 margin **0.01812**; max logit err 1.90e-4. Margin >2e-4 => strict raw gate stays **FAIL**, not waived.')
    A('')
    A('## Engine changes (`welq/engine/nemochonk_dflash_spec.py`)')
    A('- **Lookup ladder/cooldown**: exact >=6 anchor is a confirmed M=8 hit; 3-5 stays M=4; fuzzy requires >=6 exact anchor, capped M=4 unless previously confirmed; rejected M=8 (`accepted<=1`) arms 8-round cooldown. Greedy keeps locked M=2 DFlash path.')
    A('- **Rolling break-even M=1 guard**: 4 dummy decode-graph replays on pending at prefill (snapshot/restored, zero RNG) measure steady `step_ms(M=1)`; 12-sample DFlash window compares mean emitted vs `mean verify_ms / m1_step_ms * 1.15`. Net-negative prompts switch to exact target M=1 via retained decode graph while zero-VRAM Lookup M=4/M=8 remains armed.')
    A('- **Memory/lifecycle**: decode graph retained (`WELQ_DFLASH_RELEASE_K0=0`); DFlash stays resident on guard fallback (no mid-prompt graph-pool churn/OOM); on long Lookup-heavy probation unload, decode graph is released to grow prompt-specific dynamic T1, next prefill recaptures it and reserves T1 before DFlash reload. Async event-timed verify removes redundant host syncs.')
    A('')
    A('### Before -> after: T=0 and multi-seed T=1.0 (Overall / Code-Edit tok/s)')
    A('')
    A('| Tier | Mode | Overall pre -> post | Code-Edit pre -> post |')
    A('|---|---|---:|---:|')
    for t in TIERS:
        for sl in labels:
            pre = pre_agg[t].get(sl, (0.0, 0.0)); post = post_agg[t][sl]
            label = 'greedy (T=0)' if sl == 'greedy' else f'{sl} (T=1.0)'
            A(f"| {t} | {label} | {pre[0]:.2f} -> {post[0]:.2f} | {pre[1]:.2f} -> {post[1]:.2f} |")
    A('')
    A('### Multi-seed gate summary (T=0 + T=1.0 seeds 42/43/44/canonical)')
    A('')
    A('| Tier | T=0 Overall / CE | T=1 median Overall (flush floor) | T=1 worst Overall (2% floor) | T=1 median CE | Gates |')
    A('|---|---:|---|---:|---:|---|')
    for t in TIERS:
        v = ms[t]
        A(f"| {t} | {post_agg[t]['greedy'][0]:.2f} / {post_agg[t]['greedy'][1]:.2f} | {v['med_o']:.2f} (>= {K0_GATE[t]:.1f}) | {v['worst_o']:.2f} (>= {0.98*K0_GATE[t]:.2f}) | {v['med_ce']:.2f} (>=150) | {'PASS' if (v['med_ok'] and v['worst_ok'] and v['ce_t0_ok'] and v['ce_med_ok']) else 'FAIL'} |")
    A('')
    A('Per-mode 4-seed detail is in `results/step4_dflash_seeds160.jsonl`; e.g. 2.50 CE seeds 42/43/44/canonical = 138.2/63.3/167.6/56.4; 2.80 = 44.8/128.7/125.9/161.8; 3.00 = 52.7/124.5/46.3/151.9. Seed-dependent copy divergence is the dominant cause.')
    A('')
    A('## Canonical exp159 T=1.0 DFlash speed and seed sweep')
    A('')
    A('| Tier | Greedy parity | Canonical Overall tok/s (tau, M hist) | Canonical Code-Edit tok/s (M hist) | Overall > K0 | CE >= 150 |')
    A('|---|---:|---|---|---|---|')
    for t in TIERS:
        o = dspd[(t, 'Overall')]; c = dspd[(t, 'Code-Edit')]
        A(f"| {t} | {dpar[t]['matches']}/{dpar[t]['total']} PASS | {o['tok_s_req']:.2f} ({o['tau']:.3f}, {o['M_hist']}) | {c['tok_s_req']:.2f} ({c['M_hist']}) | {'YES' if o['tok_s_req'] > K0_GATE[t] else 'NO'} | {'YES' if c['tok_s_req'] >= 150 else 'NO'} |")
    A('')
    A('| Tier | Domain | tok/s req | tau | verify ms | M hist |')
    A('|---|---|---:|---:|---:|---|')
    for t in TIERS:
        for r in one(dfl, 'dflash_speed160'):
            if r['tier'] == t:
                A(f"| {t} | {r['domain']} | {r['tok_s_req']:.2f} | {r['tau']:.4f} | {r['verify_ms']:.3f} | {r['M_hist']} |")
    A('')
    A('## Live engine fit / speed and v146 regression')
    A('')
    A('| Tier | K0 ctx128/2K/8K tok/s | K0 min | 2K prefill tok/s | Peak VRAM GiB | RSS GiB | T3 | graph-eager max|d| |')
    A('|---|---|---:|---:|---:|---:|---:|---:|')
    for t in TIERS + ('v146',):
        b = bsum[t]; k0 = b['k0']
        gve = '—' if t == 'v146' else str(b['graph_eager_maxdiff'])
        A(f"| {t} | {k0['128']:.2f}/{k0['2048']:.2f}/{k0['8192']:.2f} | {b['k0_min']:.2f} | {b['prefill2k_tok_s']:.1f} | {b['peak_reserved_gib']:.4f} | {b['rss_gib']:.3f} | {'0' if b['t3_zero'] else '—'} | {gve} |")
    A('')
    A('DFlash session peak reserved VRAM was 14.8477 GiB across all three tiers (DFlash weights + retained graphs + dynamic T1), 0.0477 GiB above the 14.80 gate if the gate is applied to the session rather than K=0 bench (14.7988 GiB); RSS 18.64/21.19/23.47 GiB <=27.')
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
    A(f"2.80 mismatch: `{fpm['prompt']}`, sample_idx {mm['sample_idx']} (pos {mm['pos']}), generated token {mm['generated_token']}; fp32 top1 {mm['fp32_top1']} vs engine full-decode top1 {mm['engine_top1']}; fp32 top1/top2 margin **{mm['fp32_margin']:.5f}**, step top1/top2 margin **0.021313**, max abs diff {sm['max_abs_diff']:.3e}. Margin-aware: near-tie at one position but far above <=2e-4 waiver rule -> raw gate FAIL (63/64), not waived.")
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
    A(f"- **pytest**: {p160['passed']} passed / 0 failed / {p160['skipped']} skipped ({p160['wall_s']:.1f}s); includes `tests/test_exp160.py`.")
    A('- **Protected assets**: 19/19 unchanged=True; frozen exp153 DFlash-2 extra_ok=True; exp159/v146 read-only.')
    A(f"- **Source audit**: {s_a['n_files']} py files, {s_a['n_scripts']} scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free {s_a['disk_free_gib']:.2f} GiB >= 280; exp160/work logs removed.")
    A('')
    A('## Honest limitations')
    A('- **Multi-seed gate FAIL all tiers**: median/worst Overall 64.73/55.35 (2.50), 63.47/47.40 (2.80), 53.32/43.69 (3.00) vs K0 floors 78.3/68.8/65.0; T=0 Code-Edit 105.6/126.28/47.92 and median T=1.0 CE 100.74/127.33/88.59 vs >=150. Copy-dependent Code-Edit trajectories swing by seed; non-copy prompts remain structurally capped by the tiny dynamic T1 slab while DFlash stays resident (0.57-0.61 GiB) plus the prefill replay probes and 12-round guard calibration.')
    A('- **2.50 canonical T=1.0** Overall 56.64 / Code-Edit 58.69 MISS: canonical seed samples JSON-quoted/meta prose (copy_prefix false), so lossless Lookup cannot reach >=150; improved from 51.51/47.41.')
    A('- **2.80 raw FP32 parity 63/64 FAIL**: documented prefill-vs-decode near-tie, margin 0.01812 > 2e-4 waiver rule.')
    A('- **DFlash session peak VRAM 14.8477 GiB** exceeds 14.80 by 0.048 GiB (K=0 bench peak 14.7988 passes); documented rather than hidden.')
    A('- Quality/checkpoint bytes unchanged from exp159 (already honest misses); no quality re-evaluation in this engine-only experiment.')
    A('- v146 regression K0 92.76@128/88.14@8K PASS; no v146 checkpoint changes.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt160/scripts')
    A('$P $S/step4_dflash160.py --tier 2.50 --n 128   # likewise 2.80 / 3.00')
    A('$P $S/step4_dflash_seeds160.py --tiers 2.50,2.80,3.00 --n 128')
    A('$P $S/step4_bench160.py --tier 2.50           # likewise 2.80 / 3.00 / v146')
    A('$P $S/step4_parity160.py --tier 2.50 --tokens 64   # likewise 2.80 / 3.00')
    A('$P $S/step4_niah160.py --tier 2.50 --ctx 32768 --depth 0.5   # likewise 2.80 / 3.00')
    A('$P $S/step4_server160.py --tier 2.50   # likewise 2.80 / 3.00')
    A('$P $S/step4_pytest160.py; $P $S/step4_protected_md5_160.py; $P $S/step4_source_audit160.py; $P $S/step4_kernel_audit160.py')
    A('$P $S/make_tables160.py')
    A('```')
    A('')
    A('Diagnostics: `probe_dflash160.py` (pre-fix 90-run telemetry), `probe_fp32_margin160.py` (`results/fp32_margin_280.json`).')
    (EXP / 'README.md').write_text('\n'.join(L) + '\n')
    print('WROTE', EXP / 'README.md', 'lines', len(L))


if __name__ == '__main__':
    main()
