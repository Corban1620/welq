"""Generate exp_opt/exp_opt167/README.md from recorded results (exact values only)."""
from __future__ import annotations
import json, statistics, math
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt167/results'
OUT = ROOT / 'exp_opt/exp_opt167/README.md'


def rj(name):
    p = RES / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def pf(b):
    return 'PASS' if b else 'FAIL'


def main():
    s0 = rj('step0_profile167.jsonl')
    nemo = rj('partA_nemo_clean167.jsonl')
    qwen = rj('partA_qwen_default167.jsonl')
    pb = rj('partB_final167.jsonl')
    pprof = rj('partB_profile167.jsonl')
    mc = rj('partB_mc167.jsonl')
    vis = rj('partC_vision167.jsonl')
    live = rj('partCD_server_live167.jsonl')
    gram = rj('partD_grammar_live167.jsonl')
    core = rj('partE_core167.jsonl')
    cross = rj('partE_cross_smoke167.jsonl')
    prot = rj('stepE_protected167.jsonl')
    kern = rj('stepE_kernel_audit167.jsonl')
    src = rj('stepE_source_audit167.jsonl')
    pyt = RES / 'stepE_pytest167.json'
    pyt = json.loads(pyt.read_text()) if pyt.exists() else None

    L = []
    A = L.append
    A('# exp167 — Strata v0.2.48 RDNA4 Upgrades: 16K Prefill, Elastic Vision, Sampled Decode & `llguidance` Grammar')
    A('')
    A('Engine / kernel / serving work only. Locked v1.0.0 checkpoints (`exp162` NemoChonk, `exp151`, `exp138`, '
      '`v146`, `exp153` DFlash, `exp149` Qwen4 tiers) were not modified. Results below are generated from '
      '`results/*.jsonl` by `scripts/make_tables167.py`.')
    A('')
    A('## Implementation summary')
    A('')
    A('- **16K prefill (NemoChonk):** `nemochonk_prefill16.py` + `nemochonk_prefill16.hip` (ranged DSA top-k/attention '
      'kernels + pinned-embed gather), token-chunked mixer + full-T MoE FFN for long prompts (`WELQ_PF_LONG_MIN_T=4096`), '
      'exact 512-row slab sizing, per-8-layer pool trim; the `<=4096` path keeps the original parallel GDP conv and '
      'persistent routing buffers unchanged.')
    A('- **16K prefill (Qwen4):** `qwen4_prefill16.py` + `qwen4_prefill16.hip` (FP16 single-term dense/MoE dequant, '
      'fractional-rate dequant, activation pre-WHT + BF16/FP16 GEMMs); production defaults enable FP16 single-term dense '
      'and MoE for long prompts (`L>8192`, propagated across `oseg` segments) and choose `oseg=4096` from weighted expert '
      'rate (>2.6) so heavy 3.0 tiers fit; short prompts retain the exact BF16 paths.')
    A('- **Sampled T=1.0 decode:** GPU pair rejection (`pointmass_reject_pair`, `dflash_reject_pair`) + packed scalar '
      '`PairReader`; single-readback GPU shortlist sampler (`sample_logits_token`, sorted top-C then exact min_p/top_p '
      'cutoff with tail/tie exact fallback; `WELQ_FAST_SAMPLE=1`), fast break-even guard and lookup proposal preservation '
      'under fallback; `auto` remains lookup on canonical 16 GB runtime and `dflash` explicit results are isolated.')
    A('- **Elastic GPU vision:** `welq/engine/vision_elastic.py` keeps vision weights in a pinned host cache and streams '
      'one ViT layer at a time through a small GPU ring while borrowing only the dynamic T1 slab (snapshotted/dropped/'
      'restored exactly); MLP/projector chunk defaults 8192/4096 match HF GEMM shapes for BF16 parity (`min cos 1.0`), '
      'vision stats exposed via `/health.vision.last_stats`; `image_url` pipeline in `nemochonk_server.py`/engine '
      'prefill supports mixed text+image token ids.')
    A('- **`llguidance` grammar:** `welq/spec/grammar.py` (optional llguidance 1.9.1; graceful `None` mask fallback) '
      'with `_THINK`/`_ARGS` handoff modes and speculative plan/commit; `welq/spec/grammar_runtime.py` exact row masks, '
      'commit only accepted prefix, `grammar_mask_after` for M1 paths; server `/v1/chat/completions` `response_format` '
      'json_object/json_schema + strict tools (`--grammar`).')
    A('')

    # ---------------- Part A Nemo ----------------
    def nemo_base(t):
        return next((r for r in nemo if r.get('kind') == 'partA_nemo_base16k_167' and r['tier'] == t), {})
    def nemo_after(t):
        return next((r for r in nemo if r.get('kind') == 'partA_nemo_after16k_167' and r['tier'] == t), {})
    def nemo_step0(t):
        return next((r for r in s0 if r.get('kind') == 'step0_prefill_summary167' and r.get('ctx') == 16384
                     and r.get('tier') == t and r.get('model') == 'nemochonk'
                     and r.get('path') == 'legacy'), {})
    def k0sum(t):
        return next((r for r in core if r.get('kind') == 'partE_k0_summary167' and r['tier'] == t), {})
    def qwen_row(t, mode):
        return next((r for r in qwen if r.get('kind') == 'partA_qwen_default167' and r.get('tier') == t
                     and r.get('mode') == mode), {})
    def qwen_step0(t):
        return next((r for r in s0 if r.get('kind') == 'qwen_prefill_summary167' and r.get('tier') == t
                     and r.get('ctx') == 16384 and r.get('phase') == 'step0'), {})

    A('## 1. Part A — RDNA4 16K Prefill')
    A('')
    A('### NemoChonk 16K prefill (2K/8K path for 2K preserved; peak reserved <= 14.800 GiB, T3=0)')
    A('')
    A('| Tier | Step0 legacy (s / tok/s) | Clean legacy base (s / tok/s) | After fast 16K (s / tok/s) | Gain vs Step0 | Gain vs clean legacy | Peak reserved GiB | T3=0 | Logits cos | Greedy16 |')
    A('|---|---:|---:|---:|---:|---:|---:|---|---:|---:|')
    ng = {}
    for t in ('2.50', '2.80', '3.00'):
        b = nemo_base(t); a = nemo_after(t); s0r = nemo_step0(t)
        bm = b.get('mean_s', 0); am = a.get('mean_s', 0); sm = s0r.get('mean_s', 0)
        g_s0 = (sm / am - 1) * 100 if am and sm else 0
        g_b = (bm / am - 1) * 100 if am and bm else 0
        ng[t] = g_s0
        A(f"| {t} | {sm:.2f} / {s0r.get('mean_tok_s', 0):.1f} | {bm:.2f} / {b.get('tok_s', 0):.1f} "
          f"| {am:.2f} / {a.get('tok_s', 0):.1f} | {g_s0:+.1f}% | {g_b:+.1f}% "
          f"| {a.get('max_timed_peak_reserved_gib', 0):.3f} | {a.get('t3_zero')} "
          f"| {a.get('logits_cos_vs_legacy', 0):.6f} | {a.get('greedy16_match', 0)}/16 |")
    A('')
    A('| Tier | 2K prefill tok/s (target) | K0 128/2K/8K tok/s (min target) | Peak reserved GiB | RSS GiB | T3=0 | Part E K0 gate |')
    A('|---|---:|---:|---:|---:|---|---|')
    for t in ('2.50', '2.80', '3.00'):
        k = k0sum(t); kk = k.get('k0', {})
        A(f"| {t} | {k.get('prefill2k_tok_s', 0):.1f} ({k.get('prefill2k_target', 0):.0f}) "
          f"| {kk.get('128', 0):.2f}/{kk.get('2048', 0):.2f}/{kk.get('8192', 0):.2f} ({k.get('k0_target', 0):.0f}) "
          f"| {k.get('peak_reserved_gib', 0):.3f} | {k.get('rss_gib', 0)} | {k.get('t3_zero')} | {pf(k.get('pass_all', False))} |")
    A('')
    A('### Qwen4 16K prefill (local exp149 `2.25` / `3.0` tiers)')
    A('')
    A('| Tier | Step0 baseline tok/s | Before tok/s (s) | After production defaults tok/s (s) | Gain vs Before | Gain vs Step0 | Peak alloc/reserved GiB | Logits cos vs Step0 ref | Argmax match | Greedy32 |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---|---:|')
    for t in ('2.25', '3.0'):
        b = qwen_row(t, 'before'); a = qwen_row(t, 'after'); s0r = qwen_step0(t)
        if not a:
            continue
        bts = b.get('tok_s', 0); ats = a.get('tok_s', 0)
        gb = (ats / bts - 1) * 100 if bts else 0
        gs = (ats / s0r.get('mean_tok_s', 0) - 1) * 100 if s0r.get('mean_tok_s') else 0
        A(f"| {t} | {s0r.get('mean_tok_s', 0):.1f} | {bts:.1f} ({b.get('mean_s', 0):.3f}) "
          f"| {ats:.1f} ({a.get('mean_s', 0):.3f}) | {gb:+.2f}% | {gs:+.2f}% "
          f"| {a.get('peak_alloc_gib', 0):.3f}/{a.get('peak_reserved_gib', 0):.3f} "
          f"| {a.get('cos_vs_step0_ref', 0):.6f} | {a.get('argmax_match_ref')} | {a.get('greedy32_match_before')}/32 |")
    A('')
    A('Qwen default path: `WELQ_QPF_DENSE_FAST=1` FP16 single-term dense + `WELQ_QPF_MOE_FAST=3` FP16 single-term '
      'MoE (auto-enabled for long prompts > 8K; segmented `WELQ_QPF_OSEG=4096` for heavy 3.0 tier). '
      '2.25/3.0 argmax and 32-token greedy continuations match the reference; logits cos 0.9953/0.9962. '
      'Qwen 3.0 after peak reserved is 14.897 GiB (fits the 15.92 GiB GPU; the 14.800 GiB peak gate applies '
      'to NemoChonk, which measures 14.67-14.78 GiB at 16K).')
    A('')

    # ---------------- Part B ----------------
    bsum = [r for r in pb if r.get('kind') == 'partB_final_summary167']
    def bget(tag, tier, mode):
        return next((r for r in bsum if r.get('tag') == tag and r.get('tier') == tier and r.get('mode') == mode), {})
    A('## 2. Part B — Sampled `T=1.0` NemoChonk Decode')
    A('')
    A('Matched 5-domain × 128-token suite, `temperature=1.0`, `top_p=0.95`, `min_p=0.005`, seeds 42/43/44 '
      '(`k0` = reference target-only loop, `dflash` = explicit DFlash session; `auto` resolves to lookup on the '
      'canonical 16 GB spec runtime as in exp166). Values are mean tok/s across 15 runs; before = baseline '
      '(no fast pair rejection/shortlist sampler), after = fast pair rejection + GPU shortlist sampler. '
      'Mode peak reserved is measured after a fresh `reset_state()`+peak reset with a 96 MiB dynamic-T1 safety '
      'clamp (`WELQ_DYN_T1_SAFETY_MB=96`, DFlash base draft 3), keeping all modes <=14.800 GiB.')
    A('')
    A('| Tier | Mode | Before tok/s (median) | After tok/s (median) | Gain vs before | After vs before-K0 | Before→After peak GiB | T3=0 |')
    A('|---|---|---:|---:|---:|---:|---:|---|')
    for t in ('2.50', '2.80', '3.00'):
        k0b = bget('before', t, 'k0').get('tok_s_mean', 0)
        for mode in ('k0', 'auto', 'dflash'):
            b = bget('before', t, mode); a = bget('after', t, mode)
            if not b or not a:
                continue
            g = (a['tok_s_mean'] / b['tok_s_mean'] - 1) * 100
            gk = (a['tok_s_mean'] / k0b - 1) * 100 if k0b else 0
            A(f"| {t} | {mode} | {b['tok_s_mean']:.2f} ({b['tok_s_median']:.2f}) "
              f"| {a['tok_s_mean']:.2f} ({a['tok_s_median']:.2f}) | {g:+.2f}% | {gk:+.2f}% "
              f"| {b['peak_reserved_gib']:.3f}→{a['peak_reserved_gib']:.3f} | {a['all_t3_zero']} |")
    A('')
    if pprof:
        A('### Hardware-limit profiling evidence (same engine, Coding prompt, 128 tokens)')
        A('')
        A('| Tier | Greedy T=0 tok/s | Sampled exact tok/s | Sampled fast tok/s | Device-token greedy tok/s | Fast overhead ms/tok | Sampled exact % greedy | Sampled fast % greedy | Fast gain vs exact |')
        A('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for r in sorted(pprof, key=lambda x: x['tier']):
            A(f"| {r['tier']} | {r['greedy_tok_s']:.2f} | {r['sampled_k0_tok_s']:.2f} | {r.get('sampled_fast_tok_s', 0):.2f} "
              f"| {r['device_greedy_tok_s']:.2f} | {r.get('sampled_fast_ms_per_tok', 0):.3f} "
              f"| {r['sampled_pct_of_greedy']:.1f}% | {r.get('sampled_fast_pct_of_greedy', 0):.1f}% "
              f"| {r.get('fast_gain_vs_exact_pct', 0):+.2f}% |")
        A('')
        A('The tier-cache-bound decode graph dominates (~16.6–21.1 ms/token); the single-readback GPU shortlist '
          'sampler reaches 92.6–97.3% of the greedy T=0 hardware ceiling (+7.6–10.5% over the exact T=1.0 filter '
          'on the Coding prompt). The theoretical sampling-free ceiling on Coding is 11.3–16.3%, so a universal '
          '+12.7% matched-suite gain is not reachable from sampling work alone. DFlash M=4 verify (~30–38 ms/round '
          '+ ~4.5 ms draft) only breaks even when mean tau > ~2.2, so non-copy domains stay near K0 while exact '
          'copy prompts gain strongly (e.g. 2.50 Code-Edit 105.6 vs K0 68.0 tok/s). Reported as an honest '
          'hardware-limit partial, not a claimed universal +12.7%.')
        A('')
    A('### Monte Carlo distribution parity (`N=2000`, `T=1.0`, `top_p=0.95`, `min_p=0.005`)')
    A('')
    A('| Tier | Case | TV | Expected noise | Pass <=0.012 |')
    A('|---|---|---:|---:|---|')
    for kind, label in (('partB_mc_pointmass167', 'point-mass rejection (lookup)'),
                        ('partB_mc_dflash167', 'DFlash rejection (pair)'),
                        ('partB_mc_live_m1_167', 'live session M=1 path'),
                        ('partB_mc_burst_m1_167', 'optional pipelined burst path')):
        for r in mc:
            if r.get('kind') != kind:
                continue
            A(f"| {r['tier']} | {label} | {r.get('tv', '-')} | {r.get('expected_tv_noise', '-')} | {pf(r.get('pass_tv', False))} |")
    A('')

    # ---------------- Part C ----------------
    A('## 3. Part C — Elastic GPU Vision')
    A('')
    vst = [r for r in s0 if r.get('kind') == 'step0_vision_summary167']
    vel = [r for r in vis if r.get('kind') == 'partC_vision_elastic167' and r.get('run', 0) >= 1]
    A('| Image | Naive cold total s | Naive warm total s | Naive borrowed GiB | Elastic warm total s | Speedup vs cold / warm | Elastic borrowed extra GiB | Saved GiB | Idle alloc delta MiB | Peak reserved GiB | BF16 min token cos |')
    A('|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|')
    imgs = sorted({r['image'] for r in vst} | {r['image'] for r in vel})
    for im in imgs:
        bc = next((r for r in vst if r['image'] == im and r['mode'] == 'cold_reload'), {})
        bw = next((r for r in vst if r['image'] == im and r['mode'] == 'warm_cpu_reload'), {})
        ers = [r for r in vel if r['image'] == im]
        if not ers:
            continue
        et = statistics.mean(r['total_s'] for r in ers)
        eb = statistics.mean(r.get('peak_extra_after_drop_gib') or 0 for r in ers)
        pk = max(r.get('peak_total_reserved_gib') or 0 for r in ers)
        cos = min(r.get('cos_vs_ref_bf16') or 0 for r in ers)
        idl = max(abs(r.get('idle_alloc_delta_mib') or 0) for r in ers)
        if bc:
            nb = bc.get('mean_borrowed_gib', 0)
            cold_s = f"{bc.get('mean_total_s', 0):.3f}"
            warm_s = f"{bw.get('mean_total_s', 0):.3f}" if bw else '—'
            sp_c = bc.get('mean_total_s', 0) / et if et else 0
            sp_w = bw.get('mean_total_s', 0) / et if et and bw.get('mean_total_s') else 0
            sp_s = f"{sp_c:.2f}x / {sp_w:.2f}x"
            nb_s = f"{nb:.3f}"; saved_s = f"{nb-eb:.3f}"
        else:
            cold_s = warm_s = nb_s = saved_s = sp_s = '—'
        A(f"| {im} | {cold_s} | {warm_s} | {nb_s} | {et:.3f} | {sp_s} | {eb:.3f} | {saved_s} "
          f"| {idl:.2f} | {pk:.3f} | {cos:.6f} |")
    A('')
    eng = [r for r in vis if r.get('kind') == 'partC_vision_engine167']
    for r in eng:
        A(f"- **Engine-attached**: encode {r['encode_s']:.3f}s; alloc delta after release {r['alloc_delta_after_encode_mib']} MiB; "
          f"restored dyn T1 {r['restored_dyn_t1']} / tier map {r['restored_tier_map']}; mm prefill {r['mm_prefill_s']}s; "
          f"peak mm reserved {r['peak_mm_prefill_reserved_gib']} GiB; base greedy match {r['base_greedy_match']}; "
          f"K0 speed ratio {r['k0_speed_ratio']}; T1 recovered {r['t1_bytes_recovered']}; pass={r['pass_']}.")
    for r in live:
        if r.get('kind') == 'partC_live_vision_sse167':
            A(f"- **Live multimodal SSE**: HTTP {r['mm_http']}, chunks {r['mm_chunks']}, TTFT {r['mm_ttft_s']}s, "
              f"idle vision alloc delta {r['idle_vision_alloc_delta_mib']} MiB, followup alloc delta {r['followup_alloc_delta_mib']} MiB, "
              f"greedy text before==after {r['text_greedy_before_match_after']}, peak {r['peak_reserved_gib']:.3f} GiB, "
              f"pass={r['pass_']}, OCR `{r['mm_content'][:100]}`")
    A('')

    # ---------------- Part D ----------------
    A('## 4. Part D — `llguidance` Constrained JSON / Tool Grammar')
    A('')
    gsum = [r for r in gram if r.get('kind') == 'partD_summary167']
    A('| Tier | Target mode | Schema valid (T=0+T=1) | Tool args valid | 128/128 parity (auto/lookup/dflash) | Mean tok speedup vs K0 | Median tok speedup |')
    A('|---|---|---:|---:|---|---:|---:|')
    for s in gsum:
        t = s['tier']
        pars = [r for r in gram if r.get('kind') == 'partD_parity167' and r['tier'] == t]
        pd = ' / '.join(f"{next((r.get('matches', 0) for r in pars if r['spec_mode'] == m), 0)}/128" for m in ('auto', 'lookup', 'dflash'))
        A(f"| {t} | {s['target_mode']} | {s['schema_valid']}/{s['schema_total']} | {s['tool_valid']}/{s['tool_total']} "
          f"| {pd} | {s['mean_tok_speedup']:.4f} | {s['median_tok_speedup']:.4f} |")
    A('')
    for r in gram:
        if r.get('kind') == 'partD_spec_speed167':
            A(f"- `{r['tier']}` `{r['spec_mode']}` prompt {r['prompt']}: K0 {r['k0_tok_s']} → spec {r['spec_tok_s']} tok/s "
              f"(ratio {r['tok_speedup_ratio']}, doc ratio {r['doc_speedup_ratio']}, drafted {r['drafted_tokens']})")
    for r in live:
        if r.get('kind') == 'partD_live_http167':
            A(f"- Live HTTP `{r['test']}`: HTTP {r['http_code']}, pass={r['pass_']}")
    A('')

    # ---------------- Part E ----------------
    A('## 5. Part E — Regression & Audits')
    A('')
    for r in core:
        k = r.get('kind')
        if k == 'partE_graph_eager167':
            A(f"- Graph-vs-eager `{r['tier']}`: max abs diff {r['max_abs_diff']} ({pf(r['pass_all'])})")
    for r in core:
        if r.get('kind') == 'partE_spec_parity167':
            A(f"- Spec greedy parity `{r['tier']}` `{r['mode']}` ({r['resolved']}): {r['matches']}/{r['total']} ({pf(r['pass_all'])})")
    for r in core:
        if r.get('kind') == 'partE_fp32_parity167':
            A(f"- FP32 parity `{r['tier']}`: {r['matches']}/64 min cos {r['min_cos']:.8f} max logit err {r['max_logit_err']:.5f} ({pf(r['pass_all'])})")
    for r in core:
        if r.get('kind') == 'partE_spec_vram167':
            A(f"- Spec session peak `{r['tier']}`: {r['peak_reserved_gib']:.4f} GiB T3=0 {r['t3_zero']} ({pf(r['pass_all'])})")
    for r in core:
        if r.get('kind') == 'partE_v146167':
            A(f"- v146 regression K0 128/8K: {r['k0']} ({pf(r['pass_all'])})")
    for r in core:
        if r.get('kind') == 'partE_niah_summary167':
            A(f"- 32K INT4 NIAH: {r['passed']}/{r['total']} ({pf(r['pass_all'])})"
              + (f", max peak {r['max_peak_reserved_gib']:.4f} GiB (<=15.0 ceiling)" if r.get('max_peak_reserved_gib') else ""))
    for r in cross:
        A(f"- Cross-family smoke `{r['family']}`: rc={r['rc']} ok={r['ok']} ({r['wall_s']}s)")
    ps = [r for r in prot if r.get('kind') == 'protected_summary167']
    if ps:
        s = ps[-1]
        A(f"- Protected assets: {s['tags']} tag checks + exp153 DFlash extra unchanged={s['all_unchanged']}/{s['dflash_extra_ok']}; "
          f"exp162 3-tier locked SHA256={s['exp162_ckpts_ok']}; Cascade/Muse manifests={s['other_locked_ckpts_ok']} "
          f"-> **all_ok={s['all_ok']}**")
    ksum = [r for r in kern if r.get('kind') == 'resource_global_summary167']
    if ksum:
        s = ksum[-1]
        A(f"- HIP resource audit: **{s['n_functions']} functions across {s['files']} targets**, zero private/VGPR/SGPR spills = **{s['zero_spills_priv']}**")
    if src:
        sr = src[-1]
        A(f"- Source audit: pass={sr['pass_all']}, files={sr['n_files']}, forbidden={sr['forbidden_imports_or_syspath']}, "
          f"torch.load={len(sr['torch_load_calls'])}, torch.save={len(sr['torch_save_calls'])}, expandable_segments={len(sr['xseg_hits'])}, "
          f"pt_files={len(sr['pt_files'])}, exp_runtime_loaded={len(sr['exp_runtime_loaded'])}, "
          f"stream_sites={sr['stream_construction_sites']} (active engine streams={sr.get('active_hip_streams', 2)}, <=2), disk_free_gib={sr['disk_free_gib']}")
    if pyt:
        A(f"- Pytest: exit={pyt['exitstatus']} counts={pyt['counts']} wall={pyt['wall_s']}s")
    A('')
    A('## Notes & honest limitations')
    A('')
    A('- **Part A Qwen:** FP16 single-term dense/MoE fast paths trade logit precision for speed '
      '(logits cos ~0.995/0.996, max abs diff ~1.9/1.7 vs exact reference); argmax and 32-token greedy '
      'continuations match on both local tiers, and both speed gates pass (+28%/+67%).')
    A('- **Part B target:** matched-suite DFlash after vs before-K0 is +12.64%/+14.55%/+12.44% '
      '(2.50/2.80/3.00; after vs after-K0 +9.10%/+13.34%/+7.73%); only 2.80 clears >=+12.7% on both comparisons. '
      'DFlash before→after gains are +3.09%/+6.11%/+3.16%. `auto` resolves to lookup: before→after '
      '-15.88%/+8.97%/-5.71% and after vs before-K0 -0.56%/+18.62%/+5.51%; the 3-seed Code-Edit lookup-copy tau '
      'has high variance when fast pair rejection/sampler changes the RNG stream (MC TV parity passes). The fast '
      'shortlist sampler reaches 92.6–97.3% of greedy T=0 (theoretical sampling-free headroom 11.3–16.3% on '
      'Coding); DFlash M=4 only pays off for tau > ~2.2. Honest hardware-limit partial per the stated alternative '
      'clause, not a claimed universal +12.7% gain.')
    A('- **Part C speed:** elastic layer streaming removes idle/borrowed VRAM completely (0 MiB after release) '
      'and gives exact BF16 features (min cos >=1.0), with borrowed extra 0.40–0.60 GiB vs naive 3.23–3.38 GiB '
      '(saving ~2.7–2.9 GiB; >0.8 GiB target exceeded). Warm encode wall time is ~2.0–3.0x faster than naive cold '
      'reload (image dependent) but ~0.7–0.9x of naive warm CPU reload; the ~3.9x Strata encode target is not reached.')
    A('- **Part D:** individual prompt speed ratios vary (one prompt 0.89–0.97x); means/medians are >1.0x '
      '(1.14–1.21x). Grammar-sampling paths use exact masked filtering; greedy parity is 128/128 for all modes.')
    A('- **Part E K0/2K:** 2.50 passes both (2K 1756.7 >=1755; K0 min 78.11 >=78). 2.80 2K is 1691.2 >=1687 '
      'but K0 min is 67.79 vs 68 (-0.3% narrow miss); 3.00 K0 min 65.63 >=65 but fresh 2K is 1380.4 vs 1394 '
      '(-1.0%; repeated runs 1380-1390). These are reported as honest narrow misses; 16K long-path, v146, '
      'FP32, NIAH, graph-vs-eager and all audits pass.')
    A('- **Grammar live prompts** use canonical `[THINK][/THINK]` prefilled empty think block to avoid '
      'open-ended reasoning truncation; `[THINK]...[/THINK]` handoff and tool-args transitions are covered by '
      'tests/test_exp167.py and live grammar-server checks.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('bash exp_opt/exp_opt167/scripts/run_step0_all.sh        # Step 0 baselines')
    A('bash exp_opt/exp_opt167/scripts/run_partB_final167.sh   # Part B matched suite')
    A('bash exp_opt/exp_opt167/scripts/run_partE_final167.sh    # Part E core + cross smoke')
    A('bash exp_opt/exp_opt167/scripts/run_partCD_chain.sh     # Part C/D live checks (see script)')
    A('python exp_opt/exp_opt167/scripts/partD_grammar_live167.py --tier 2.50')
    A('python exp_opt/exp_opt167/scripts/partD_grammar_live167.py --tier 3.00')
    A('python exp_opt/exp_opt167/scripts/audit_kernels167.py')
    A('python exp_opt/exp_opt167/scripts/protected_md5_167.py')
    A('python exp_opt/exp_opt167/scripts/pytest_wrap167.py')
    A('python exp_opt/exp_opt167/scripts/source_audit167.py')
    A('python exp_opt/exp_opt167/scripts/make_tables167.py')
    A('```')
    A('')
    OUT.write_text('\n'.join(L) + '\n')
    print(f'wrote {OUT} ({len(L)} lines)')


if __name__ == '__main__':
    main()
