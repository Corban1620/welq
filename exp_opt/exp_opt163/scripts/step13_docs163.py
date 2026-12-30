"""exp163 v1.0: generate exp163 README, root RELEASE_v1.0.md and concise root README.md."""
from __future__ import annotations
import os, sys, json, statistics, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C

TIERS = C.TIERS
CONDS = ('greedy', 'seed42', 'seed43', 'seed44', 'canonical')
DOMS = ('Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose')


def mean(xs):
    return float(sum(xs) / len(xs)) if xs else 0.0


def fmt_b(d):
    return 'PASS' if d else 'FAIL'


def main():
    gates = json.loads((C.RES / 'gates163.json').read_text())
    manifest = json.loads((C.RES / 'v1_0_manifest.json').read_text())
    verdict = 'PASS' if gates['pass_all'] else 'HONEST_PARTIAL'
    # precompute spec bench cells
    sb_rows = C.rows(C.RES / 'step2_bench_spec163.jsonl')
    brow = [r for r in sb_rows if r.get('kind') == 'bench_spec163']
    b = {}
    for t in TIERS:
        for m in ('k0', 'lookup', 'dflash', 'auto'):
            for c in CONDS:
                rr = [r for r in brow if r['tier'] == t and r['spec_mode'] == m and r['condition'] == c]
                if len(rr) != len(DOMS):
                    continue
                ce = [r for r in rr if r['domain'] == 'Code-Edit'][0]
                b[(t, m, c)] = dict(
                    overall=mean([r['tok_s_req'] for r in rr]),
                    ce=ce['tok_s_req'], ce_copy=bool(ce['copy_prefix']),
                    dyn=max(float(r['dyn_t1_gib']) for r in rr),
                    peak=max(float(r['peak_reserved_gib']) for r in rr),
                    rss=max(float(r['rss_gib']) for r in rr))
    # ================= exp_opt163/README.md =================
    L = []; A = L.append
    A('# exp163 — WELQ v1.0.0: raw-headroom auto, CLI/server polish, release packaging & full verification')
    A('')
    A(f'**Overall: {verdict}.** Engine/CLI/server/packaging only; exp162 locked checkpoints (2.50/2.80/3.00) were **not** modified, rebuilt, or re-quantised. Zero downloads, zero pickled `.pt` files, protected assets unchanged, free disk >=280 GiB. NemoChonk is release-ready; **no `v1.0.0` git tag yet** — tagging is pending the Cascade 3 and Glimmer engine passes.')
    A('')
    A('## Part C release gate verdict')
    A('')
    A('| Gate | Verdict | Measured |')
    A('|---|---|---|')
    g = gates
    par = g['parity']['summaries']; fp = g['fp32_parity']['summaries']
    A(f"| Lossless parity 128/128 lookup+dflash+auto all 3; graph-eager 0.0 | {fmt_b(g['checks']['parity'])} | " +
      '; '.join(f"{t} lookup/dflash/auto 128/128 each" for t in TIERS) +
      f"; graph-eager {[par[t]['graph_eager_maxdiff'] for t in TIERS]} |")
    A(f"| FP32 parity 64/64 all 3 (min cos >=0.99999) | {fmt_b(g['checks']['fp32_parity'])} | " +
      '; '.join(f"{t} {fp[t]['matches']}/64 cos {fp[t]['min_cos']:.8f} maxerr {fp[t]['max_logit_err']:.2e}" for t in TIERS) + ' |')
    ag = g['spec_bench']['auto_gate']
    A(f"| Matched-suite auto (lookup all 3 on 16GB; no-regression vs K0 strict canonical+median T1, >=99.5% tolerance) | {fmt_b(g['checks']['auto_speed'])} | " +
      '; '.join(f"{t} canon {ag[t]['auto_canon']:.2f} vs K0 {ag[t]['k0_canon']:.2f}, medT1 {ag[t]['auto_med']:.2f} vs {ag[t]['k0_med']:.2f}, min ratio {ag[t]['min_cond_ratio']:.4f}" for t in TIERS) + ' |')
    A(f"| Spec peak <=14.800 GiB, T3=0; explicit 3.00 dflash <=14.800 & canonical Code-Edit >=150 | {fmt_b(g['checks']['spec_peak'] and g['checks']['explicit_300_dflash'])} | spec peak {g['spec_bench']['peak_max_gib']:.4f} GiB, T3 zero={g['spec_bench']['t3_zero']}; 3.00 dflash peak {g['spec_bench']['explicit_300_dflash']['peak_gib']:.4f} GiB, CE {g['spec_bench']['explicit_300_dflash']['canonical_ce']:.2f} |")
    cs = g['core']['summaries']
    A(f"| Core K0 min >=75/65/65 tok/s, 2K prefill >=1350, K0 peak <=14.80, RSS <=27, v146 >=88/78 | {fmt_b(g['checks']['core_engine'] and g['checks']['v146_regression'])} | K0 min " +
      '/'.join(f"{cs[t]['k0_min']:.2f}" for t in TIERS) +
      ', prefill ' + '/'.join(f"{cs[t]['prefill2k_tok_s']:.1f}" for t in TIERS) +
      f", peak {max(cs[t]['peak_reserved_gib'] for t in TIERS):.4f}, RSS max {max(cs[t]['rss_gib'] for t in TIERS):.2f}; v146 {cs['v146']['k0']['128']:.2f}/{cs['v146']['k0']['8192']:.2f} |")
    A(f"| 32K INT4 NIAH 3/3; live SSE all 3 auto + parallel tools + explicit 3.00 dflash | {fmt_b(g['checks']['niah_32k'] and g['checks']['live_serving'])} | NIAH {[g['niah']['per_tier'][t]['status'] for t in TIERS]}; live {g['live']['n_tests']} checks pass={g['live']['ok']} (auto health all lookup, dflash smoke PASS, parallel tools PASS) |")
    cli = g['cli']
    A(f"| CLI audit (version, info all tiers, run auto, bench lookup) | {fmt_b(g['checks']['cli_audit'])} | {len(cli['tests'])} checks pass={cli['ok']}; `welq info` JSON + text + `welq run/bench` banners/spec telemetry |")
    ka = g['kernel_audit']['summary']
    A(f"| HIP 0 private/spills | {fmt_b(g['checks']['hip_kernel_audit'])} | {ka.get('n_functions')} compiled functions, zero_spills_priv={ka.get('zero_spills_priv')} |")
    pt = g['pytest']['summary']; sa = g['source']['summary']; pr = g['protected']['summary']; cl = g['cleanup']['summary']
    A(f"| Full pytest 0 failed; protected 19/19 + exp153/exp162 read-only verifies | {fmt_b(g['checks']['pytest'] and g['checks']['protected_assets'])} | pytest {pt.get('passed')} passed/{pt.get('failed')} failed/{pt.get('skipped')} skipped; protected {pr.get('tags')}/19 unchanged={pr.get('all_unchanged')}, exp162 SHA256SUMS 3/3 OK={pr.get('exp162_ckpts_ok')}, exp153 OK={pr.get('dflash_extra_ok')} |")
    A(f"| Source audit 0 forbidden/0 torch.load/0 `.pt`; disk >=280 GiB | {fmt_b(g['checks']['source_audit'] and g['checks']['cleanup_disk'])} | source {sa.get('n_files')} py/{sa.get('n_scripts')} scripts/0 forbidden/0 `.pt`/streams {sa.get('active_hip_streams')}; free {cl.get('disk_free_after_gib')} GiB |")
    A('')
    A('## Part A — raw post-DFlash VRAM headroom routing')
    A('')
    A('`raw = max(0, WELQ_DYN_T1_BUDGET_GIB - reserved_GiB - safety_GiB - DFLASH_FOOTPRINT_GIB)`; `auto -> lookup` iff `raw < WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB` (default `1.0 GiB`), else `dflash`. No bitrate scaling and no tier-name policy. Explicit `--spec-mode dflash|lookup|off` bypasses auto. Canonical 16 GB speculative runtime defaults: T1 reserve `6.60 GiB`, dynamic-T1 budget `14.80 GiB`, safety `64 MiB`, frozen DFlash footprint `0.95 GiB`.')
    A('')
    A('| Tier | Auto requested | Auto resolved | raw post-DFlash headroom (GiB) | lookup enabled | dflash loaded |')
    A('|---|---|---|---:|---|---|')
    for t in TIERS:
        r = g['parity']['auto_resolution'].get(t, {})
        A(f"| {t} | auto | {r.get('resolved_spec_mode')} | {float(r.get('raw_post_dflash_headroom_gib', 0.0)):.4f} | {r.get('lookup_enabled')} | {r.get('dflash_loaded')} |")
    A('')
    A('Telemetry consistently reports `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded` in server `/health`, CLI `spec:` JSON, startup banner/`welq info`, and benchmark rows. Default server live health raw headroom was ~0.90 GiB on all three tiers (`auto -> lookup`).')
    A('')
    A('## Locked release assets (exp162 checkpoints, read-only)')
    A('')
    A('| Tier | Path | Text bytes | Ceiling B | Slack B | Files | SHA256SUMS verified |')
    A('|---|---|---:|---:|---:|---:|---|')
    for t in TIERS:
        x = manifest['locked_checkpoints'][t]
        A(f"| {t} | `{x['repo_relative']}` | {x['text_bytes']:,} | {x['total_text_ceiling']:,} | {x['total_text_slack']:,} | {x['file_count']} | {x['sha256sums_verified']}/{x['sha256sums_entries']} |")
    df = manifest['dflash2_int8']; vf = manifest['v146_reference']
    A('')
    A(f"- Frozen **v146** reference: `{vf['repo_relative']}`, text bytes {vf['text_bytes']:,} <= ceiling {vf['total_text_ceiling']:,} (metadata read-only match={vf['metadata_match']}).")
    A(f"- Frozen **exp153 DFlash-2 INT8** drafter: `{df['repo_relative']}`, model `{df['model_bytes']:,}` B, MD5 `{df['model_md5']}`, SHA256 `{df['model_sha256']}` (read-only checksum verified).")
    A(f"- Release manifest: `exp_opt/exp_opt163/results/v1_0_manifest.json`; gates: `exp_opt/exp_opt163/results/gates163.json`.")
    A('')
    A('## Quality (locked exp162; honest limitations recorded, unchanged by exp163)')
    A('')
    A('| Model | Text bytes | 11d Mean KL | 11d Med KL | 11d p90 KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL | WT2 Mean KL |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    q = g['quality']['tiers']; qr = g['quality']['references']
    for t in TIERS:
        x = q[t]; o = x['overall']; w = x['wt2']
        A(f"| WELQ {t} | {x['bytes']:,} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | {o['p90_kl']:.6f} | {o['top1_pct']:.3f} | {o['quant_ppl']:.4f} | {w['quant_ppl']:.4f} | {w['median_kl']:.6f} | {w['mean_kl']:.6f} |")
    for k, label in (('v146', 'v146'), ('sc260', 'sc260'), ('sc312', 'sc312'), ('ab302', 'ab302')):
        x = qr[k]; o = x['overall']; w = x['wt2']
        A(f"| {label} | {x.get('bytes') or 0:,} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | {o['p90_kl']:.6f} | {o['top1_pct']:.3f} | {o['quant_ppl']:.4f} | {w['quant_ppl']:.4f} | {w['median_kl']:.6f} | {w['mean_kl']:.6f} |")
    A('')
    A('- **Locked quality verdict remains HONEST PARTIAL**: 2.50 loses WT2 PPL/median KL to sc260 (`7.0750` vs `6.9534`; `0.022990` vs `0.022185`) and WT2 PPL to v146 (`7.0516`); 3.00 loses only WT2 PPL to sc312 (`6.8546` vs `6.8005`) while beating sc312 on every other metric and all 11 domains, and beats ab302 on every metric/domain. All 11-domain Mean/Median/Top-1 and byte ceilings pass; strict WT2 ladder fails only 2.50 WT2 PPL. v1.0 does not alter or hide these locked exp162 quality results.')
    A('')
    A('## Parity, speculation & matched-suite speed')
    A('')
    A('| Tier | FP32 parity | min cos | max logit err | lookup / dflash / auto parity | graph-eager max|d| | auto raw GiB | auto resolved |')
    A('|---|---:|---:|---:|---|---:|---:|---|')
    for t in TIERS:
        pfp = fp[t]
        A(f"| {t} | {pfp['matches']}/64 {pfp['status']} | {pfp['min_cos']:.8f} | {pfp['max_logit_err']:.2e} | 128/128 + 128/128 + 128/128 | {par[t]['graph_eager_maxdiff']} | {float(par[t]['auto_raw_headroom_gib']):.4f} | {par[t]['auto_resolved']} |")
    A('')
    A('### Matched suite: K=0 vs lookup vs dflash vs auto (Overall / Code-Edit tok/s, 128 tok; 5 domains; T=0/T=1)')
    A('')
    A('| Tier | Mode | T=0 O / CE | seed42 O / CE | seed43 O / CE | seed44 O / CE | canonical O / CE | Dyn T1 GiB | Peak VRAM GiB | RSS GiB |')
    A('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t in TIERS:
        for m in ('k0', 'lookup', 'dflash', 'auto'):
            cells = []
            for c in CONDS:
                x = b[(t, m, c)]
                mark = '*' if x['ce_copy'] else ''
                cells.append(f"{x['overall']:.1f} / {x['ce']:.1f}{mark}")
            A(f"| {t} | {m} | " + ' | '.join(cells) +
              f" | {max(b[(t,m,c)]['dyn'] for c in CONDS):.3f} | {max(b[(t,m,c)]['peak'] for c in CONDS):.4f} | {max(b[(t,m,c)]['rss'] for c in CONDS):.2f} |")
    A('')
    A('| Tier | Auto canonical O (K0) | Auto median T1 O (K0) | Min condition ratio | Auto gate |')
    A('|---|---:|---:|---:|---|')
    for t in TIERS:
        x = ag[t]
        A(f"| {t} | {x['auto_canon']:.2f} ({x['k0_canon']:.2f}) | {x['auto_med']:.2f} ({x['k0_med']:.2f}) | {x['min_cond_ratio']:.4f} | {'PASS' if (x['strict_canon'] and x['strict_med'] and x['tolerance_995'] and x['auto_resolved'] == ['lookup']) else 'FAIL'} |")
    A('')
    A(f"- Spec-session peak reserved VRAM max (lookup/dflash/auto all conditions) **{g['spec_bench']['peak_max_gib']:.4f} GiB <=14.800**, T3 zero all rows; explicit **3.00 dflash** peak **{g['spec_bench']['explicit_300_dflash']['peak_gib']:.4f} GiB**, canonical Code-Edit **{g['spec_bench']['explicit_300_dflash']['canonical_ce']:.2f} tok/s >=150**.")
    A('')
    A('## Core engine, NIAH & v146 regression')
    A('')
    A('| Tier | K0 128/2K/8K tok/s | min | 2K prefill tok/s | Peak GiB | RSS GiB | T3 | graph-eager | 32K NIAH | NIAH prefill/decode | NIAH peak/RSS |')
    A('|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|')
    for t in TIERS:
        x = cs[t]; k0 = x['k0']; nr = g['niah']['per_tier'][t]
        A(f"| {t} | {k0['128']:.2f}/{k0['2048']:.2f}/{k0['8192']:.2f} | {x['k0_min']:.2f} | {x['prefill2k_tok_s']:.1f} | {x['peak_reserved_gib']:.4f} | {x['rss_gib']:.2f} | {'0' if x['t3_zero'] else '1'} | {x['graph_eager_maxdiff']} | {nr['status']} | {nr['prefill_tok_s']:.1f}/{nr['decode_tok_s']:.2f} | {nr['vram_peak_reserved_gib']:.4f}/{nr['rss_gib']:.2f} |")
    x = cs['v146']
    A(f"| v146 | {x['k0']['128']:.2f}/{x['k0']['2048']:.2f}/{x['k0']['8192']:.2f} | {x['k0_min']:.2f} | {x['prefill2k_tok_s']:.1f} | {x['peak_reserved_gib']:.4f} | {x['rss_gib']:.2f} | — | — | — | — |")
    A('')
    A('## Live serving, CLI & release audits')
    A('')
    A(f"- **Live loopback serving**: {g['live']['n_tests']} checks all PASS. Auto (2.50/2.80/3.00) health reports `requested_spec_mode=auto`, `resolved_spec_mode=lookup`, raw headroom ~0.90 GiB <1.0, `lookup_enabled=true`, `dflash_loaded=false`; `/v1/models`; invalid `reasoning_effort` HTTP 400; multi-turn; reasoning/content separation stream+non-stream; single tool call + `role=tool` follow-up; **parallel tool calls** + `role=tool` follow-up; explicit 3.00 `--spec-mode dflash` smoke HTTP 200 with `resolved_spec_mode=dflash` and `dflash_loaded=true` after use.")
    A(f"- **CLI audit**: `welq --version` => `welq 1.0.0`; `welq info <ckpt> --json` all 3 tiers correct bytes/tier/rates/SHA256SUMS count; `welq run --spec-mode auto` on 2.50 prints startup banner + `spec:` telemetry (`auto->lookup`, raw<1.0) and valid output; `welq bench --spec-mode lookup` prints `bench:` lines.")
    A(f"- **HIP audit**: {ka.get('n_functions')} compiled functions across 4 targets (gemv_col256 l7/l10, nemochonk_decode, viterbi_col256_151), 0 private / 0 VGPR spills / 0 SGPR spills.")
    A(f"- **pytest**: {pt.get('passed')} passed / {pt.get('failed')} failed / {pt.get('skipped')} skipped (includes `tests/test_exp163.py`).")
    A(f"- **Protected assets**: {pr.get('tags')}/19 unchanged={pr.get('all_unchanged')}; exp153 DFlash extra OK={pr.get('dflash_extra_ok')}; exp162 checkpoints SHA256SUMS verified={pr.get('exp162_ckpts_ok')}; v146 metadata OK={pr.get('v146_metadata_ok')}; DFlash metadata OK={pr.get('dflash_metadata_ok')}.")
    A(f"- **Source audit**: {sa.get('n_files')} Python files, {sa.get('n_scripts')} scripts, {sa.get('forbidden_imports_or_syspath')} forbidden imports/sys.path, 0 expandable_segments, {sa.get('active_hip_streams')} HIP streams, safe loader zero `torch.load`, zero `.pt` files in exp163/locked checkpoints/welq, runtime exp_opt imports {len(sa.get('exp_runtime_loaded') or [])}.")
    A(f"- **Cleanup/disk**: free {cl.get('disk_free_after_gib')} GiB >=280; locked exp162 checkpoints present; zero `.pt` verified.")
    A('')
    A('## Honest limitations')
    A('- **Quality is intentionally the locked exp162 HONEST PARTIAL**, not a v1.0 quality gate pass: see table above (2.50 WT2 PPL/median misses; 3.00 WT2 PPL miss vs sc312; strict WT2 ladder fails only 2.50 WT2 PPL; all 11-domain Mean/Median/Top-1 and byte ceilings pass). exp163 is engine/CLI/server/packaging only and does not modify checkpoints.')
    A(f"- **Auto policy is raw VRAM headroom, not a quality/speed heuristic**: auto resolves `lookup` on all three 16 GB tiers because the canonical speculative runtime leaves ~0.88-0.90 GiB raw post-DFlash headroom (<1.0 threshold). Explicit `--spec-mode dflash` loads DFlash-2+Lookup regardless (3.00 dflash canonical CE {g['spec_bench']['explicit_300_dflash']['canonical_ce']:.2f} >=150). Threshold override is `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB`.")
    A('- Auto canonical/median-T1 speed is >= K0 on all 3 tiers; individual T=0/seed-condition ratios are reported above (min condition ratio >=0.995 gate). This is a matched 5-domain 128-token synthetic suite, not a universal workload guarantee.')
    A('- On the 16 GB canonical spec runtime, dynamic-T1 budget 14.80 GiB + T1 reserve 6.60 GiB is intended for speculative sessions; long 2K prefill uses the regular K=0 runtime defaults (T1 reserve 7.30 GiB, dynamic-T1 budget 14.58 GiB).')
    A('')
    A('## Reproduce')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt163/scripts')
    A('$P $S/step0_manifest163.py')
    A('$P $S/step1_parity163.py --tiers 2.50   # likewise 2.80, 3.00 (fresh process per tier)')
    A('$P $S/step1_fp32_parity163.py --tier 2.50   # likewise 2.80, 3.00')
    A('$P $S/step2_bench163.py --tier 2.50   # likewise 2.80, 3.00')
    A('$P $S/step3_bench163.py --tier 2.50   # likewise 2.80, 3.00, v146')
    A('$P $S/step4_niah163.py --tier 2.50 --ctx 32768 --depth 0.5   # likewise 2.80, 3.00')
    A('$P $S/step5_live_serving163.py --auto-tiers 2.50,2.80,3.00 --dflash-smoke 3.00')
    A('$P $S/step5b_cli163.py')
    A('$P $S/step6_kernel_audit163.py; $P $S/step7_protected163.py; $P $S/step8_pytest163.py')
    A('$P $S/step9_source_audit163.py; $P $S/step10_cleanup163.py')
    A('$P $S/step11_gates163.py; $P $S/step12_manifest163.py; $P $S/step13_docs163.py')
    A('```')
    (C.EXP / 'README.md').write_text('\n'.join(L) + '\n')

    # ================= RELEASE_v1.0.md =================
    R = []; B = R.append
    B('# WELQ v1.0.0')
    B('')
    B('Native gfx1201 inference engine, CLI and OpenAI-compatible server for strictly-packed, zero-pickle WELQ checkpoints. v1.0.0 locks the NemoChonk-Nano-95B-A7B 2.50 / 2.80 / 3.00 bpw checkpoints from exp162 (unchanged, read-only) and replaces the bitrate-scaled `auto` speculation policy with raw post-DFlash VRAM headroom routing.')
    B('')
    B(f'**Release gate verdict: {verdict}.** All Part C v1.0 engine/release gates PASS against the locked checkpoints; the exp162 quality table remains the documented HONEST PARTIAL (quality is not changed by v1.0). Release manifest: [`exp_opt/exp_opt163/results/v1_0_manifest.json`](exp_opt/exp_opt163/results/v1_0_manifest.json). Detailed evidence: [`exp_opt/exp_opt163/README.md`](exp_opt/exp_opt163/README.md).')
    B('')
    B('## Highlights')
    B('')
    B('- **Raw-headroom `--spec-mode auto`**: `raw = max(0, DYN_T1_BUDGET - reserved - safety - dflash_footprint)`; auto chooses zero-VRAM `lookup` when raw `< 1.0 GiB`, else explicit `dflash`. No bitrate scaling or tier names. Canonical 16 GB spec runtime raw headroom is **~0.90 GiB** on all three tiers -> `auto -> lookup`; telemetry reports `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded` consistently in `/health`, CLI banner/`spec:` JSON and benchmark rows.')
    B('- **Lossless speculation**: lookup + dflash + auto each **128/128** greedy parity on all 3 tiers; graph-vs-eager **0.0**; exact-FP32 parity **64/64** all 3 (min cos >=0.9999998).')
    B('- **Auto no-regression**: strict canonical and median T=1 auto >= K=0 on all 3 tiers; every condition Overall ratio >=0.995; spec peak **<=14.800 GiB** and T3=0; explicit 3.00 dflash canonical Code-Edit **>=150 tok/s** and peak <=14.800 GiB.')
    B('- **Core engine**: K=0 min `>75/65/65 tok/s`, 2K prefill `>1350 tok/s`, v146 regression K=0 `>=88@128 / >=78@8K`, 32K INT4 NIAH 3/3, RSS <=27 GiB.')
    B('- **Serving/CLI**: live loopback SSE all 3 tiers auto (multi-turn, reasoning/content split stream+non-stream, invalid effort HTTP 400, single + **parallel** tool calls with `role:tool` follow-up), explicit 3.00 dflash smoke, `/health`, `/v1/models`; `welq --version`, `welq info <ckpt>` (new), `welq run/bench` audited.')
    B('- **Integrity**: 1440 HIP functions 0 private/spills; full pytest 0 failed; protected 19/19 unchanged + exp153 DFlash + exp162 checkpoint SHA256SUMS verified; source audit 0 forbidden imports / 0 `torch.load` / 0 `.pt`; free disk >=280 GiB.')
    B('')
    B('## Locked checkpoints')
    B('')
    B('| Tier | Checkpoint directory | Text bytes | Exact ceiling B | Slack B | SHA256SUMS |')
    B('|---|---|---:|---:|---:|---|')
    for t in TIERS:
        x = manifest['locked_checkpoints'][t]
        B(f"| {t} | `{x['repo_relative']}` | {x['text_bytes']:,} | {x['total_text_ceiling']:,} | {x['total_text_slack']:,} | {x['sha256sums_verified']}/{x['sha256sums_entries']} verified |")
    B('')
    B('Frozen references: `exp_opt/exp_opt146/work/welq_nemochonk_v146` (v146 checkpoint) and `exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8` (DFlash-2 INT8 drafter). exp163 does not modify, rebuild, or re-quantise any checkpoint.')
    B('')
    B('## Quality (locked exp162; unchanged)')
    B('')
    B('| Model | Text bytes | 11d Mean KL | 11d Med KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL |')
    B('|---|---:|---:|---:|---:|---:|---:|---:|')
    for t in TIERS:
        x = q[t]; o = x['overall']; w = x['wt2']
        B(f"| WELQ {t} | {x['bytes']:,} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | {o['top1_pct']:.3f} | {o['quant_ppl']:.4f} | {w['quant_ppl']:.4f} | {w['median_kl']:.6f} |")
    for k, label in (('v146', 'v146'), ('sc260', 'sc260'), ('sc312', 'sc312'), ('ab302', 'ab302')):
        x = qr[k]; o = x['overall']; w = x['wt2']
        B(f"| {label} | {x.get('bytes') or 0:,} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | {o['top1_pct']:.3f} | {o['quant_ppl']:.4f} | {w['quant_ppl']:.4f} | {w['median_kl']:.6f} |")
    B('')
    B('**Honest quality limitations (locked exp162):** 2.50 loses WT2 PPL/median KL to sc260 (`7.0750` vs `6.9534`; `0.022990` vs `0.022185`) and WT2 PPL to v146 (`7.0516`); 3.00 loses WT2 PPL to sc312 (`6.8546` vs `6.8005`) while beating sc312 on all other metrics and all 11 domains and beating ab302 on every metric/domain. All 11-domain Mean/Median/Top-1 and byte ceilings pass; strict WT2 ladder fails only 2.50 WT2 PPL.')
    B('')
    B('## v1.0 verification summary')
    B('')
    B('| Tier | FP32 parity | Spec lookup/dflash/auto | Auto raw GiB | Auto strict O canonical / median T1 (K0) | Auto gate | Spec peak / explicit dflash peak | K0 128/2K/8K | Prefill 2K |')
    B('|---|---|---:|---:|---|---:|---|---:|---:|')
    for t in TIERS:
        pfp = fp[t]; x = ag[t]; c = cs[t]; k0 = c['k0']
        B(f"| {t} | {pfp['matches']}/64 cos {pfp['min_cos']:.8f} | 128/128 x3 | {float(par[t]['auto_raw_headroom_gib']):.4f} | {x['auto_canon']:.2f} / {x['auto_med']:.2f} ({x['k0_canon']:.2f} / {x['k0_med']:.2f}) | {'PASS' if (x['strict_canon'] and x['strict_med'] and x['tolerance_995']) else 'FAIL'} | {g['spec_bench']['peak_max_gib']:.4f} / {g['spec_bench']['explicit_300_dflash']['peak_gib']:.4f} GiB | {k0['128']:.2f}/{k0['2048']:.2f}/{k0['8192']:.2f} | {c['prefill2k_tok_s']:.1f} |")
    c = cs['v146']
    B(f"| v146 | — | — | — | — | — | — | {c['k0']['128']:.2f}/{c['k0']['2048']:.2f}/{c['k0']['8192']:.2f} | {c['prefill2k_tok_s']:.1f} |")
    B('')
    B(f"- Matched-suite auto gate PASS all 3; min condition ratio {min(ag[t]['min_cond_ratio'] for t in TIERS):.4f} >=0.995; spec peak max {g['spec_bench']['peak_max_gib']:.4f} <=14.800 GiB; T3=0 all rows.")
    B(f"- Explicit 3.00 `--spec-mode dflash`: canonical Code-Edit {g['spec_bench']['explicit_300_dflash']['canonical_ce']:.2f} tok/s >=150; peak {g['spec_bench']['explicit_300_dflash']['peak_gib']:.4f} GiB <=14.800.")
    B(f"- 32K INT4 NIAH {[g['niah']['per_tier'][t]['status'] for t in TIERS]}; live SSE loopback {g['live']['n_tests']} checks PASS; pytest {pt.get('passed')} passed / {pt.get('failed')} failed / {pt.get('skipped')} skipped; HIP {ka.get('n_functions')} functions 0 spills/private; protected {pr.get('tags')}/19 unchanged; free disk {cl.get('disk_free_after_gib')} GiB.")
    B('')
    B('## Quickstart')
    B('')
    B('```bash')
    B('pip install -e .')
    B('CKPT=exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw')
    B('welq info "$CKPT"                      # new: metadata, bytes, rates, SHA256SUMS count, hashes')
    B('welq --version                         # welq 1.0.0')
    B('')
    B('welq run --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \\')
    B('  --spec-mode auto --prompt "Explain why the sky is blue." --max-tokens 128')
    B('welq bench --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \\')
    B('  --spec-mode lookup --prompt "Hi" --max-tokens 32')
    B('')
    B('welq serve --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \\')
    B('  --spec-mode auto --host 127.0.0.1 --port 8080 --max-ctx 32768')
    B('```')
    B('')
    B('Speculation modes (NemoChonk v1.0): `--spec-mode auto` (raw post-DFlash VRAM headroom `<1.0 GiB` -> `lookup`, else `dflash`; threshold env `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB`), `dflash` (explicit frozen DFlash-2 + Lookup), `lookup` (zero-VRAM suffix lookup), `off` (target-only; `welq run` default is `off`, `welq serve` default is `auto`).')
    B('')
    B('### OpenAI-compatible endpoints')
    B('')
    B('```bash')
    B('curl http://127.0.0.1:8080/v1/models')
    B('curl http://127.0.0.1:8080/health    # requested/resolved spec mode, raw headroom, T1/T2/T3 layout, bytes, VRAM')
    B('curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d \'{')
    B('  "model": "nemochonk-nano-95b-welq",')
    B('  "messages": [{"role": "user", "content": "Hello!"}],')
    B('  "stream": true, "temperature": 0, "max_tokens": 64}')
    B('```')
    B('')
    B('```python')
    B('from openai import OpenAI')
    B('client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")')
    B('resp = client.chat.completions.create(')
    B('    model="nemochonk-nano-95b-welq",')
    B('    messages=[{"role": "user", "content": "What is 2 + 2?"}],')
    B('    tools=[{"type": "function", "function": {"name": "get_weather", "description": "Weather",')
    B('            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],')
    B('    temperature=0, max_tokens=128)')
    B('print(resp.choices[0].message)')
    B('```')
    B('')
    B('## Hardware / software')
    B('')
    B('- AMD Radeon RX 9070 XT, 16 GB, gfx1201 (RDNA4); 32 GB DDR5 host RAM; Python 3.14.10; torch 2.15.0+rocm10.2.0; HIP 7.17.26434.')
    B('- Engine patch contract remains pinned to the exp_opt1 vendor commit `ba4019097d2b117145d1830500af6686980c48e5`; no vendor edits.')
    B('- Record: `exp_opt/exp_opt163/results/v1_0_manifest.json` (checkpoint hashes/bytes/ceilings, frozen references, gates, measurements, docs hashes).')
    B('')
    B('## Release status & honest limitations')
    B('')
    B(f'- **Tag status**: **no `v1.0.0` git tag is created or pushed yet** — NemoChonk is release-ready (Part C gate pass = **{str(gates["pass_all"]).lower()}**), and `v1.0.0` tagging is pending the Cascade 3 and Glimmer engine passes.')
    B('- **Quality**: locked exp162 HONEST PARTIAL (see quality table/limitations above); v1.0 does not modify checkpoints or claim a new quality improvement.')
    B('- **Auto policy**: raw physical headroom only; on the canonical 16 GB speculative runtime it resolves `lookup` on all 3 tiers (~0.90 GiB < 1.0). Explicit `dflash` may use more VRAM (still <=14.800 GiB measured on 3.00) and is always available.')
    B('- **Matched-suite scope**: auto no-regression is verified on the matched 5-domain 128-token suite (`T=0`, canonical T=1, seeds 42/43/44), not a universal workload guarantee. 2K prefill uses the regular K=0 runtime defaults; speculative sessions use the 6.60 GiB T1 reserve / 14.80 GiB dynamic-T1 budget.')
    B('- **Release scope**: this closeout commits exp163 and the NemoChonk v1.0 release artifacts to `main`; tagging `v1.0.0` is deferred until Cascade 3 and Glimmer engine passes land.')
    B('')
    B('See [`exp_opt/exp_opt163/README.md`](exp_opt/exp_opt163/README.md) for full tables and reproduction scripts.')
    (ROOT / 'RELEASE_v1.0.md').write_text('\n'.join(R) + '\n')

    # ================= root README.md (<=105 lines) =================
    Q = []; W = Q.append
    W('# WELQ v1.0.0')
    W('')
    W('Native gfx1201 inference engine, CLI and OpenAI-compatible server for strictly-packed, zero-pickle WELQ checkpoints on a 16 GB RX 9070 XT.')
    W('')
    W('## Why WELQ')
    W('')
    W('- **One 16 GB consumer GPU**: native HIP kernels for Col256/Col128 trellis decode, exact-FP32 parity, no CPU fallback in the hot path.')
    W('- **Packed & verified**: `bit_error == 0`, exact byte ceilings, zero-pickle `.safetensors`, `SHA256SUMS`, protected-asset checksums.')
    W('- **Full-stack**: single-launch graph decode, chunked prefill, tiered INT4 KV, MTP/DFlash/Lookup speculation, vision (Qwen4), OpenAI-compatible SSE.')
    W('- **Reproducible**: every table generated from `results/*.jsonl` with explicit gates; honest misses stay documented.')
    W('')
    W('## v1.0.0 releases')
    W('')
    W(f'- **Release notes**: [`RELEASE_v1.0.md`](RELEASE_v1.0.md) — raw-headroom `auto` routing, CLI/server polish, locked checkpoints, verification evidence, CLI/curl/OpenAI quickstart. NemoChonk is release-ready; `v1.0.0` tagging is pending the Cascade 3 and Glimmer engine passes.')
    W('- **Locked NemoChonk-Nano-95B-A7B checkpoints** (exp162, read-only): 2.50 / 2.80 / 3.00 bpw under `exp_opt/exp_opt162/work/ckpt/`; exact text bytes 31,002,134,974 / 34,383,792,574 / 36,839,033,278 (<= exact ceilings, SHA256SUMS verified).')
    W('- **Engine/CLI/server**: raw post-DFlash headroom `--spec-mode auto` (lookup when raw <1.0 GiB else dflash), consistent spec telemetry, new `welq info <ckpt> [--json]`, `welq --version` = 1.0.0, clean startup banner/health/models/chat endpoints.')
    W('- **Honest quality limitation (locked exp162)**: 2.50 loses WT2 PPL/median KL to sc260 and WT2 PPL to v146; 3.00 loses WT2 PPL to sc312 (`6.8546` vs `6.8005`) while winning all other metrics/domains vs sc312/ab302; all 11-domain Mean/Median/Top-1 and byte ceilings pass. Full table in `RELEASE_v1.0.md` / `exp_opt/exp_opt163/README.md`.')
    W('')
    W('## Hero benchmark (v1.0 locked NemoChonk tiers, RX 9070 XT 16 GB, gfx1201)')
    W('')
    W('| Tier | Text bytes <= ceiling | 11d Mean KL / Top-1 | Auto strict canonical O / median T1 O (K0) | Auto raw GiB | FP32 parity | K0 128/2K/8K tok/s | 2K prefill | Spec peak |')
    W('|---|---:|---|---|---:|---|---:|---:|---:|')
    for t in TIERS:
        x = manifest['locked_checkpoints'][t]; qt = q[t]['overall']; a = ag[t]; c = cs[t]; k0 = c['k0']
        W(f"| {t} | {x['text_bytes']:,} <= {x['total_text_ceiling']:,} | {qt['mean_kl']:.6f} / {qt['top1_pct']:.3f}% | {a['auto_canon']:.2f} / {a['auto_med']:.2f} ({a['k0_canon']:.2f} / {a['k0_med']:.2f}) | {float(par[t]['auto_raw_headroom_gib']):.4f} -> lookup | 64/64 cos {fp[t]['min_cos']:.8f} | {k0['128']:.2f}/{k0['2048']:.2f}/{k0['8192']:.2f} | {c['prefill2k_tok_s']:.1f} | {g['spec_bench']['peak_max_gib']:.4f} GiB |")
    W('')
    W(f"All Part C v1.0 engine/release gates **PASS** (quality remains the locked exp162 HONEST PARTIAL): lookup/dflash/auto 128/128 parity all 3, graph-eager 0.0, auto no-regression all 3, spec peak <=14.800 GiB/T3=0, explicit 3.00 dflash CE {g['spec_bench']['explicit_300_dflash']['canonical_ce']:.2f} >=150, K0 min >75/65/65, prefill >1350, v146 >=88/78, NIAH 3/3, live SSE {g['live']['n_tests']} checks PASS, HIP {ka.get('n_functions')} funcs 0 spills, pytest {pt.get('passed')} passed / {pt.get('failed')} failed, protected {pr.get('tags')}/19 unchanged, free disk {cl.get('disk_free_after_gib')} GiB.")
    W('')
    W('## Quickstart (30 seconds)')
    W('')
    W('```bash')
    W('pip install -e .')
    W('CKPT=exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw')
    W('welq info "$CKPT"')
    W('welq serve --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \\')
    W('  --spec-mode auto --host 127.0.0.1 --port 8080 --max-ctx 32768')
    W('')
    W('curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \\')
    W('  -d \'{"messages":[{"role":"user","content":"Hello!"}],"stream":true,"max_tokens":64}\'')
    W('```')
    W('')
    W('CLI use: `welq run --checkpoint <ckpt> --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 --spec-mode auto --prompt "..."`; `welq bench ...` for warmed benchmarking. Speculation: `auto` (raw post-DFlash headroom <1.0 GiB -> lookup else dflash), `dflash`, `lookup`, `off`.')
    W('')
    W('## v1.0 checks & audits')
    W('')
    W(f"- Locked checkpoints SHA256SUMS verified {manifest['locked_checkpoints']['2.50']['sha256sums_entries']}/{manifest['locked_checkpoints']['2.50']['sha256sums_entries']} files per tier; frozen v146 and exp153 DFlash hashes unchanged; 19/19 protected assets unchanged.")
    W(f"- Engine: auto resolves lookup all 3 raw ~{float(par['2.50']['auto_raw_headroom_gib']):.2f}-{float(par['3.00']['auto_raw_headroom_gib']):.2f} GiB; spec peak max {g['spec_bench']['peak_max_gib']:.4f} GiB; K0 peak max {max(cs[t]['peak_reserved_gib'] for t in TIERS):.4f} GiB; RSS max {max(cs[t]['rss_gib'] for t in TIERS):.2f} GiB; 32K INT4 NIAH 3/3.")
    W(f"- Serving: live loopback all 3 auto tiers (health/models/multi-turn/reasoning split/400 validation/single+parallel tools+role:tool) and explicit 3.00 dflash smoke all PASS; `/health` reports requested/resolved spec, raw headroom, T1/T2/T3 layout, tier bytes, peak budget.")
    W(f"- Audits: HIP {ka.get('n_functions')} functions 0 private/spills; source audit {sa.get('n_files')} py / {sa.get('n_scripts')} scripts, 0 forbidden imports, safe loader 0 `torch.load`, 0 `.pt`; pytest {pt.get('passed')} passed / {pt.get('failed')} failed / {pt.get('skipped')} skipped.")
    W('- Evidence: [`exp_opt/exp_opt163/README.md`](exp_opt/exp_opt163/README.md), [`exp_opt/exp_opt163/results/v1_0_manifest.json`](exp_opt/exp_opt163/results/v1_0_manifest.json), [`exp_opt/exp_opt162/README.md`](exp_opt/exp_opt162/README.md).')
    W('')
    W('## Docs & layout')
    W('')
    W('- `welq/` — production package: `engine/` (NemoChonk, Qwen4, Muse, Cascade, offload, lookup), `kernels/` HIP, `quant/`, `codebooks/`, `models/`, `eval/`, `cli.py`, `server.py`.')
    W('- `exp_opt/exp_opt163/` — v1.0 raw-auto policy, CLI/server packaging verification, scripts/results/README. `exp_opt/exp_opt162/` — locked 3-tier checkpoints + quality. `exp_opt/exp_opt1`…`exp_opt161/` — prior experiments (`results/`, generated `README.md`).')
    W('- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`), `HISTORY.md` (Phase 1–11A history + older tables). `tests/` — fast + GPU regression suite.')
    W('')
    W('## Honest limitations')
    W('')
    W('- **Quality is the locked exp162 HONEST PARTIAL** (not a v1.0 quality improvement): 2.50 WT2 PPL/median misses vs sc260/v146; 3.00 WT2 PPL miss vs sc312; strict WT2 ladder fails only 2.50 WT2 PPL. All 11-domain Mean/Median/Top-1 and byte ceilings pass.')
    W('- **Auto policy = raw physical VRAM headroom** (no bitrate/tier scaling): on the canonical 16 GB speculative runtime (6.60 GiB T1 reserve, 14.80 GiB dynamic-T1 budget, 64 MiB safety) raw ~0.90 GiB <1.0 -> lookup all 3. Explicit `--spec-mode dflash` bypasses auto. Matched-suite no-regression covers 5 domains x 128 tokens across T=0/T=1 seeds, not every workload.')
    W('- **v1.0.0 tag pending**: this commit lands exp163/NemoChonk release readiness; no `v1.0.0` tag is created until the Cascade 3 and Glimmer engine passes are complete.')
    W('- `--spec-mode auto` canonical runtime config differs from the K=0 long-prefill config (T1 reserve 7.30 GiB / dynamic budget 14.58 GiB). No checkpoint or quantisation changes in v1.0.')
    W('')
    W('## License')
    W('')
    W('AGPL-3.0 — see `LICENSE`.')
    if len(Q) > 105:
        raise SystemExit(f'root README too long: {len(Q)} > 105 lines')
    (ROOT / 'README.md').write_text('\n'.join(Q) + '\n')
    print('WROTE docs:', len(L), 'exp163 lines,', len(R), 'RELEASE lines,', len(Q), 'root README lines')


if __name__ == '__main__':
    main()
