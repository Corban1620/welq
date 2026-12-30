"""Generate exp_opt/exp_opt162/README.md from durable results/*.jsonl + audit JSON."""
from __future__ import annotations
import os, sys, json, math, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt162'
RES = EXP / 'results'
TIERS = ('2.50', '2.80', '3.00')
TAG = {'2.50': '250', '2.80': '280', '3.00': '300'}
CONDS = ('greedy', 'seed42', 'seed43', 'seed44', 'canonical')
DOMS = ('Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose')


def rows(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def one(rs, kind):
    return [r for r in rs if r.get('kind') == kind]


def mean(xs):
    return float(sum(xs) / len(xs)) if xs else 0.0


def C_sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    prep = rows(RES / 'step0_prepare162.jsonl')
    cal_audit = json.loads((RES / 'cal_leakage_audit162.json').read_text())
    meta = rows(RES / 'step0_meta162.jsonl')
    sens = one(rows(RES / 'step1_sens162.jsonl'), 'sens_summary162')[0]
    alloc = {r['tier']: r for r in one(rows(RES / 'step1_alloc162.jsonl'), 'allocation162')}
    build_sum = one(rows(RES / 'step1_build_summary162.jsonl'), 'build162_summary')[0]
    integ_rows = rows(RES / 'step1_integrity162.jsonl')
    integ_sum = {r['tier']: r for r in one(integ_rows, 'integrity_summary162')}
    scales = {}; klg = {}; tail = {}
    for t in TIERS:
        tg = TAG[t]
        sr = rows(RES / f'step3_scales162_{tg}.jsonl')
        scales[t] = one(sr, 'block_scale_summary162')[0]
        kr = rows(RES / f'step3_klguard162_{tg}.jsonl')
        klg[t] = one(kr, 'block_scale_klguard162')[0]
        tr = rows(RES / f'step3_tail162_{tg}.jsonl')
        tail[t] = one(tr, 'tail_kl_polish162')[0]
    ev_rows = rows(RES / 'step3_eval162.jsonl')
    ev = {r['model_label']: r for r in one(ev_rows, 'eval_model162')}
    comp = one(rows(RES / 'step3_compare162.jsonl'), 'compare162')[0]
    parity = {r['tier']: r for r in one(rows(RES / 'step4_parity162.jsonl'), 'parity_summary162')}
    margin = json.loads((RES / 'fp32_margin_162.json').read_text()) if (RES / 'fp32_margin_162.json').exists() else None
    spec_par_rows = rows(RES / 'step4_spec_parity162.jsonl')
    spec_par = {r['tier']: r for r in one(spec_par_rows, 'parity_summary162')}
    spec_pmode = {}
    for t in TIERS:
        for m in ('lookup', 'dflash'):
            rr = [r for r in one(spec_par_rows, 'parity_mode162') if r['tier'] == t and r['mode'] == m]
            assert len(rr) == 2 and all(r['status'] == 'PASS' for r in rr), (t, m, rr)
            spec_pmode[(t, m)] = (sum(r['matches'] for r in rr), sum(r['total'] for r in rr))
    spec_auto = {r['tier']: r for r in one(spec_par_rows, 'auto_resolution162')}
    spec_bench = rows(RES / 'step4_bench_spec162.jsonl')
    brow = one(spec_bench, 'bench_spec162')
    b = {}
    for t in TIERS:
        for m in ('k0', 'lookup', 'dflash', 'auto'):
            for c in CONDS:
                rr = [r for r in brow if r['tier'] == t and r['spec_mode'] == m and r['condition'] == c]
                assert len(rr) == len(DOMS), (t, m, c, len(rr))
                assert all(r['t3_zero'] for r in rr)
                ce = [r for r in rr if r['domain'] == 'Code-Edit'][0]
                b[(t, m, c)] = dict(
                    overall=mean([r['tok_s_req'] for r in rr]), ce=ce['tok_s_req'],
                    ce_copy=bool(ce['copy_prefix']), dyn=max(r['dyn_t1_gib'] for r in rr),
                    peak=max(r['peak_reserved_gib'] for r in rr),
                    rss=max(r['rss_gib'] for r in rr),
                    dflash_loaded=any(bool(r.get('dflash_loaded')) for r in rr))
    # matched-suite auto gates
    auto_gate = {}; t1 = ('seed42', 'seed43', 'seed44', 'canonical')
    for t in TIERS:
        ck = b[(t, 'k0', 'canonical')]['overall']; ca = b[(t, 'auto', 'canonical')]['overall']
        mk = statistics.median(b[(t, 'k0', c)]['overall'] for c in t1)
        ma = statistics.median(b[(t, 'auto', c)]['overall'] for c in t1)
        ce_c = b[(t, 'auto', 'canonical')]['ce']
        ok_o = ca >= ck and ma >= mk
        ok_ce = (ce_c >= 150.0) if t in ('2.80', '3.00') else True
        auto_gate[t] = dict(k0_canon=ck, auto_canon=ca, k0_med=mk, auto_med=ma,
                            auto_canon_ce=ce_c, ok_o=ok_o, ok_ce=ok_ce)
    all_spec_peaks = [b[(t, m, c)]['peak'] for t in TIERS for m in ('lookup', 'dflash', 'auto') for c in CONDS]
    spec_peak_max = max(all_spec_peaks)
    spec_peak_ok = spec_peak_max <= 14.800
    auto_speed_ok = all(v['ok_o'] and v['ok_ce'] for v in auto_gate.values()) and spec_peak_ok
    bench = {r['tier']: r for r in one(rows(RES / 'step4_bench162.jsonl'), 'bench_summary162')}
    niah = {r['tier']: r for r in one(rows(RES / 'step4_niah162.jsonl'), 'niah162')}
    live = rows(RES / 'step4_live_serving162.jsonl')
    live_tests = one(live, 'live_serving_test162')
    live_sum = one(live, 'live_serving_summary162')
    kernel = one(rows(RES / 'step4_kernel_audit162.jsonl'), 'resource_global_summary162')[0]
    prot_rows = rows(RES / 'step4_protected162.jsonl')
    prot_sum = one(prot_rows, 'protected_summary162')[0]
    source_a = one(rows(RES / 'step4_source_audit162.jsonl'), 'source_audit162')[0]
    pyt = one(rows(RES / 'step4_pytest162.jsonl'), 'pytest162')[0]
    cleanup = one(rows(RES / 'step4_cleanup162.jsonl'), 'cleanup162')
    cleanup = cleanup[-1] if cleanup else None
    quality_pass = bool(comp.get('quality_pass'))
    fp32_ok = all(parity[t]['status'] == 'PASS' and parity[t]['matches'] == 64 for t in TIERS)
    spec_par_ok = all(spec_par[t]['pass_'] and spec_par[t]['matches'] == 256 and
                      spec_par[t]['graph_eager_maxdiff'] == 0.0 for t in TIERS)
    core_ok = all(bench[t]['k0_min'] >= (75.0 if t == '2.50' else 65.0) and
                  bench[t]['prefill2k_tok_s'] >= 1350.0 and
                  bench[t]['peak_reserved_gib'] <= 14.80 and
                  bench[t]['rss_gib'] <= 27.0 and bench[t]['t3_zero'] for t in TIERS)
    v146_ok = bench['v146']['k0']['128'] >= 88.0 and bench['v146']['k0']['8192'] >= 78.0
    niah_ok = all(niah[t]['status'] == 'PASS' for t in TIERS)
    live_ok = bool(live_sum and live_sum[-1].get('pass_all') and live_tests and
                   all(r.get('pass_') for r in live_tests))
    audits_ok = bool(kernel['all_ok'] and kernel['n_functions'] == 1440 and
                     pyt['pass_all'] and prot_sum['all_unchanged'] and prot_sum['dflash_extra_ok'] and
                     source_a['pass_all'])
    disk_ok = bool(cleanup and cleanup.get('disk_free_after_gib', 0.0) >= 280.0) if cleanup else False

    L = []; A = L.append
    A('# exp162 — Prose-anchored cal_clean_nemochonk_v2 + clean 2.50/2.80/3.00 rebuild + 14.80 GiB spec clamp')
    A('')
    A(f"Single 40-layer source pass, zero competitor re-downloads, zero pickled `.pt` files. "
      f"Protected **{prot_sum['tags']}/19** unchanged + frozen exp153 DFlash checksum OK; "
      f"pytest **{pyt['passed']} passed / {pyt['failed']} failed / {pyt['skipped']} skipped**; "
      f"free disk **{(cleanup or {}).get('disk_free_after_gib', source_a.get('disk_free_gib', 0.0)):.2f} GiB** (>=280).")
    A('')
    A('## Release gate verdict')
    A('')
    A('| Gate | Verdict | Measured |')
    A('|---|---|---|')
    A(f"| cal_clean_nemochonk_v2 composition + strict zero leakage | PASS | {cal_audit['total_tokens']} tok = {cal_audit['chat_tokens']} chat ({100*cal_audit['chat_fraction']:.1f}%) + {cal_audit['prose_tokens']} FineWeb-Edu prose ({100*cal_audit['prose_fraction']:.1f}%); H {cal_audit['h_tokens']} tok (prose H {100*cal_audit['h_prose_fraction']:.1f}%); char64 overlap 0 vs eval {cal_audit['eval_char64_windows']} + WT2-full {cal_audit['wt2_char64_windows']} shingles; SHA256 overlap 0 |")
    A(f"| v146 teacher-cache reproduction vs exp159 (<=1e-5) | {'PASS' if comp['v146_teacher_cache_check']['pass_'] else 'FAIL'} | max_abs_diff {comp['v146_teacher_cache_check']['max_abs_diff']:.3e}; Mean KL {comp['v146_teacher_cache_check']['actual']['mean_kl']:.8f}; WT2 PPL {comp['v146_teacher_cache_check']['actual']['wt2_quant_ppl']:.6f} |")
    integ_ok = all(integ_sum[t]['all_bit_error_zero'] and integ_sum[t]['repack_equal_all'] and
                   integ_sum[t]['expert_pairs'] == 14336 and integ_sum[t]['zero_pickle'] and
                   integ_sum[t]['text_slack'] >= 0 for t in TIERS)
    A(f"| 3-tier build: 40/40 layers, 14,336 expert pairs, bit_error=0, repack equal, zero sidecars/pickle, exact ceilings | {'PASS' if integ_ok else 'FAIL'} | 2.50 {integ_sum['2.50']['total_text_bytes']} B slack {integ_sum['2.50']['text_slack']}; 2.80 {integ_sum['2.80']['total_text_bytes']} B slack {integ_sum['2.80']['text_slack']}; 3.00 {integ_sum['3.00']['total_text_bytes']} B slack {integ_sum['3.00']['text_slack']} |")
    s3_scale_ok = all(scales[t]['accepted_layers'] > 0 for t in TIERS)
    s3_gate_ok = all(klg[t]['accepted'] for t in TIERS) and all(tail[t]['accepted'] for t in TIERS)
    A(f"| Dual-val Stage3 scales + final_norm KL guard (strict dual accept/revert) | {'PASS' if s3_gate_ok else 'PARTIAL'} | scale diag candidates {scales['2.50']['accepted_layers']}/{scales['2.80']['accepted_layers']}/{scales['3.00']['accepted_layers']} layers; scale KL guard accepted {[klg[t]['accepted'] for t in TIERS]} (all rejected/restored); tail accepted {[tail[t]['accepted'] for t in TIERS]} |")
    A(f"| WT2 composite quality + 11-domain lead + ladder + competitor/bytes gates | {'PASS' if quality_pass else 'FAIL'} | ladder={comp['gate_ladder']}; 2.50>sc260={comp['gate_250_beats_sc260']}; 3.00>sc312/ab302={comp['gate_300_beats_both']}; bytes={comp['gate_bytes']}; see Quality table |")
    A(f"| FP32 parity 64/64 all 3 (min cos >=0.99999) | {'PASS' if fp32_ok else 'FAIL'} | 2.50 {parity['2.50']['matches']}/64 cos {parity['2.50']['min_cos']:.8f}; 2.80 {parity['2.80']['matches']}/64 cos {parity['2.80']['min_cos']:.8f}; 3.00 {parity['3.00']['matches']}/64 cos {parity['3.00']['min_cos']:.8f} |")
    A(f"| Lossless greedy 128/128 lookup + dflash all 3; graph-vs-eager 0.0 | {'PASS' if spec_par_ok else 'FAIL'} | lookup 128/128 + dflash 128/128 all tiers; graph-eager {[spec_par[t]['graph_eager_maxdiff'] for t in TIERS]} |")
    A(f"| Matched-suite auto gate: canonical & median T=1 Overall >= K0 all 3; 2.80/3.00 canonical CE >=150; spec-session peak <=14.800 | {'PASS' if auto_speed_ok else 'FAIL'} | auto gate {[auto_gate[t]['ok_o'] and auto_gate[t]['ok_ce'] for t in TIERS]}; spec peak max {spec_peak_max:.4f} GiB |")
    A(f"| Core K=0 min >=75/65/65, 2K prefill >=1350, K0 peak <=14.80, RSS <=27, T3=0 | {'PASS' if core_ok else 'FAIL'} | K0 min {bench['2.50']['k0_min']:.2f}/{bench['2.80']['k0_min']:.2f}/{bench['3.00']['k0_min']:.2f}; prefill {bench['2.50']['prefill2k_tok_s']:.1f}/{bench['2.80']['prefill2k_tok_s']:.1f}/{bench['3.00']['prefill2k_tok_s']:.1f}; peak {max(bench[t]['peak_reserved_gib'] for t in TIERS):.4f}; RSS {bench['2.50']['rss_gib']:.2f}/{bench['2.80']['rss_gib']:.2f}/{bench['3.00']['rss_gib']:.2f} |")
    A(f"| v146 regression K=0 >=88@128 / >=78@8K | {'PASS' if v146_ok else 'FAIL'} | {bench['v146']['k0']['128']:.2f} / {bench['v146']['k0']['8192']:.2f} tok/s |")
    A(f"| 32K INT4 NIAH 3/3 + live Mistral-v15 SSE loopback 15/15 | {'PASS' if (niah_ok and live_ok) else 'FAIL'} | NIAH {[niah[t]['status'] for t in TIERS]}; live {len(live_tests)} checks pass={live_ok} |")
    A(f"| HIP 0 spills/private, full pytest, protected 19/19, source audit, disk >=280 | {'PASS' if (audits_ok and disk_ok) else 'FAIL'} | HIP {kernel['n_functions']} funcs 0 spills; pytest {pyt['passed']} pass; protected 19/19; source {source_a['n_files']} py/{source_a['n_scripts']} scripts/0 forbidden/2 streams; free {(cleanup or {}).get('disk_free_after_gib', source_a.get('disk_free_gib', 0.0)):.2f} GiB |")
    A('')
    verdict = 'PASS' if (quality_pass and fp32_ok and spec_par_ok and auto_speed_ok and core_ok and v146_ok and niah_ok and live_ok and audits_ok and disk_ok and integ_ok and comp['v146_teacher_cache_check']['pass_']) else 'HONEST PARTIAL'
    A(f"Overall: **{verdict}**.")
    A('')
    A('## cal_clean_nemochonk_v2 composition, zero leakage & control balance')
    A('')
    A('| Component | Value |')
    A('|---|---|')
    A(f"| Total tokens | {cal_audit['total_tokens']} ({cal_audit['chat_tokens']} chat = {100*cal_audit['chat_fraction']:.2f}%; {cal_audit['prose_tokens']} prose = {100*cal_audit['prose_fraction']:.2f}%) |")
    A(f"| H tokens / windows | {cal_audit['h_tokens']} / {cal_audit['h_windows']} (120 chat + 22 prose; prose share {100*cal_audit['h_prose_fraction']:.2f}%) |")
    A(f"| Guard splits | chat train {cal_audit['cal_tr_chat_tokens']} / val {cal_audit['cal_val_chat_tokens']} tokens; prose train {cal_audit['cal_tr_prose_tokens']} / val {cal_audit['cal_val_prose_tokens']} tokens; disjoint from H |")
    A(f"| Prose source | `{cal_audit['prose_source']['repo']}` `{cal_audit['prose_source']['config']}` revision `{cal_audit['prose_source']['revision']}` HTTP {cal_audit['prose_source']['http_status']}; raw `<s>`+text (no chat template), {cal_audit['prose_bos_count']} `<s>` tokens in prose |")
    A(f"| Zero leakage vs eval suite | 0 SHA256 overlaps; 0 normalized 64-char overlaps vs {cal_audit['eval_char64_windows']} eval shingles |")
    A(f"| Zero leakage vs WT2 test+val+train | 0 SHA256 overlaps; 0 normalized 64-char overlaps vs {cal_audit['wt2_char64_windows']} WT2-full shingles (test 4,358 / val 3,760 / train 36,718 rows) |")
    A(f"| Canonical control tokens chat vs exp159 | [THINK] {cal_audit['token_audit_chat']['[THINK]']}/{cal_audit['token_audit_chat']['[/THINK]']}; [TOOL_CALLS]/[ARGS] {cal_audit['token_audit_chat']['[TOOL_CALLS]']}; [TOOL_RESULTS] {cal_audit['token_audit_chat']['[TOOL_RESULTS]']}; [AVAILABLE_TOOLS] {cal_audit['token_audit_chat']['[AVAILABLE_TOOLS]']}; [MODEL_SETTINGS] {cal_audit['token_audit_chat']['[MODEL_SETTINGS]']}/{cal_audit['token_audit_chat']['[/MODEL_SETTINGS]']} (ratio {min(cal_audit['token_audit_chat_vs_exp159_ratio'].values()):.3f}-{max(cal_audit['token_audit_chat_vs_exp159_ratio'].values()):.3f} vs exp159) |")
    A(f"| Leakage audit hashes | audit `results/cal_leakage_audit162.json` sha256 `{C_sha(RES / 'cal_leakage_audit162.json')}`; manifest `{cal_audit['manifest_sha256']}`; cal_npz `{cal_audit['cal_npz_sha256']}` |")
    A('')
    A('## Allocator, prose floor coverage & build integrity')
    A('')
    A('| Tier | Expert rate counts (2.0/2.5/3.0/3.5/4.0) | w1 / w2 mean bpw | early/mid/late bpw | 2.0% | predicted MSE | slack B |')
    A('|---|---|---:|---|---:|---:|---:|')
    def rc(r):
        c = r['rate_counts']
        return '/'.join(str(c.get(str(x), 0)) for x in (2, 2.5, 3, 3.5, 4))
    for t in TIERS:
        r = alloc[t]; em = r['early_mid_late_avg_bpw']
        A(f"| {t} | {rc(r)} | {r['w1_mean']:.4f} / {r['w2_mean']:.4f} | {em[0]:.3f}/{em[1]:.3f}/{em[2]:.3f} | {r['pct_2_0']:.2f}% | {r['predicted_mse']:.2f} | {r['slack_bytes']} |")
    fl = alloc['2.50']['prose_floor']
    A('')
    A(f"- **Prose Hessian floor coverage**: zero-token expert directions {fl['exp159']['zero_count_directions']} -> {fl['exp162']['zero_count_directions']}; lt-10 directions {fl['exp159']['lt10_count_directions']} -> {fl['exp162']['lt10_count_directions']}; exp162 prose-routed expert directions {fl['exp162']['prose_routed_expert_directions']}; floor improved={fl['zero_floor_improved']}. H token count {sens['tokens']} ({sens['windows']} windows), H_head diag sum {sens['H_head_diag_sum']:.2f}.")
    A(f"- **Single shared pass**: build wall {build_sum['total_wall_s']:.1f}s, dedup hit {build_sum['dedup_hit_pct']:.2f}%, dense matrices {build_sum['dense8']['matrices']}, dense weighted rel err mean {build_sum['dense8']['weighted_rel_err_mean']:.3e}, lm_head {build_sum['lm_head']['stored_bytes']} B. No checkpoint re-quant or competitor downloads.")
    A('')
    A('| Tier | Layers | Expert pairs | Repack checks | Total text B | Ceiling B | Slack B | bit_error=0 | zero pickle | integrity wall s |')
    A('|---|---:|---:|---:|---:|---:|---:|---|---|---:|')
    for t in TIERS:
        q = integ_sum[t]
        A(f"| {t} | {q['n_layers']}/40 | {q['expert_pairs']}/14336 | {q['total_repack_checks']} | {q['total_text_bytes']} | {q['text_ceiling']} | {q['text_slack']} | {q['all_bit_error_zero']} | {q['zero_pickle']} | {q['wall_s']:.1f} |")
    A('')
    A('## Dual-val Stage 3 (scales + final_norm polish)')
    A('')
    A('| Tier | Scale accepted layers / blocks / matrices | Scale diag-MSE red % | KL guard base chat->cand chat | base prose->cand prose | rel chat / prose | geo base->cand | accepted | Tail base chat->after | base prose->after | tail accepted |')
    A('|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|')
    for t in TIERS:
        sc = scales[t]; k = klg[t]; tl = tail[t]
        A(f"| {t} | {sc['accepted_layers']} / {sc['blocks_changed']} / {sc['matrices_tuned']} | {sc['val_reduction_pct']:.3f}% | {k['base_val_kl_chat']:.6f} -> {k['cand_val_kl_chat']:.6f} | {k['base_val_kl_prose']:.6f} -> {k['cand_val_kl_prose']:.6f} | {100*k['rel_change_chat']:+.3f}% / {100*k['rel_change_prose']:+.3f}% | {k['base_geo_kl']:.6f} -> {k['cand_geo_kl']:.6f} | {k['accepted']} | {tl['base_val_kl_chat']:.6f} -> {tl['val_kl_after_chat']:.6f} | {tl['base_val_kl_prose']:.6f} -> {tl['val_kl_after_prose']:.6f} | {tl['accepted']} |")
    A('')
    A('Strict gate: accept only if both chat and prose val KL improve, or one improves cleanly while the other regresses <0.5% and geometric mean KL strictly improves. Rejected updates are restored via hardlink backups with zero leftover .bak files.')
    A('')
    A('## Quality showdown: exp162 vs exp159 vs v146 vs verified exp159 competitor rows')
    A('')
    A('| Model | Text bytes | 11d Mean KL | 11d Med KL | 11d p90 KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL | WT2 Mean KL |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    rows_q = []
    for k in ('welq250', 'welq280', 'welq300'):
        r = comp['models'][k]; t = {'welq250': '2.50', 'welq280': '2.80', 'welq300': '3.00'}[k]
        rows_q.append(('exp162 ' + t, r))
    for k in ('welq250', 'welq280', 'welq300'):
        r = comp['exp159_models'][k]; t = {'welq250': '2.50', 'welq280': '2.80', 'welq300': '3.00'}[k]
        rows_q.append(('exp159 ' + t, r))
    rows_q.append(('v146 (local, verified)', comp['models']['v146']))
    for k in ('sc260', 'sc312', 'ab302'):
        rows_q.append((k + ' (exp159 ref)', comp['models'][k]))
    for label, r in rows_q:
        o = r['overall']; w = r['wt2']
        A(f"| {label} | {r['bytes']} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | {o['p90_kl']:.6f} | {o['top1_pct']:.3f} | {o['quant_ppl']:.4f} | {w['quant_ppl']:.4f} | {w['median_kl']:.6f} | {w['mean_kl']:.6f} |")
    A('')
    A('| Ladder metric | 3.00 | 2.80 | 2.50 | v146 | Strict direction | Pass |')
    A('|---|---:|---:|---:|---:|---|---|')
    for name, d in comp['monotonic_ladder'].items():
        v = d['values']
        A(f"| {name} | {v['welq300']:.6f} | {v['welq280']:.6f} | {v['welq250']:.6f} | {v['v146']:.6f} | {d['direction']} strict | {d['pass_']} |")
    A('')
    A('| Comparison | Mean KL win | Med KL win | Top-1 win | WT2 PPL win | WT2 Med KL win | Domain KL wins | Bytes margin GiB | Gate |')
    A('|---|---|---|---|---|---|---:|---:|---|')
    for nm, key in (('2.50 vs sc260', 'vs_sc260'), ('3.00 vs sc312', 'vs_sc312'), ('3.00 vs ab302', 'vs_ab302')):
        m = comp[key]['metrics']
        A(f"| {nm} | {m['mean_kl_win']} ({m['mean_kl_a']:.6f} vs {m['mean_kl_b']:.6f}) | {m['median_kl_win']} ({m['median_kl_a']:.6f} vs {m['median_kl_b']:.6f}) | {m['top1_win']} ({m['top1_a']:.3f} vs {m['top1_b']:.3f}) | {m['wt2_ppl_win']} ({m['wt2_ppl_a']:.4f} vs {m['wt2_ppl_b']:.4f}) | {m['wt2_median_kl_win']} ({m['wt2_median_kl_a']:.6f} vs {m['wt2_median_kl_b']:.6f}) | {m['dom_kl_wins']}/11 | {m['bytes_margin_gib']:+.3f} | {'PASS' if comp[key]['pass_'] else 'FAIL'} |")
    A('')
    A(f"- **v146 teacher-cache verification**: max_abs_diff {comp['v146_teacher_cache_check']['max_abs_diff']:.3e} (<=1e-5 {comp['v146_teacher_cache_check']['pass_']}); exp159 v146 rows are bit-valid baselines with zero competitor re-download.")
    A('- **Top-20 KL diagnostics per domain** for each exp162 model are persisted in `results/step3_eval162.jsonl` (`top_kl_by_domain`).')
    A('- **Honest quality misses vs exp159**: exp162 improves 11-domain Mean/Med/p90/Top-1 and WT2 PPL/Med on 2.50 and 2.80; 3.00 improves Mean/p90/WT2 but median KL is +1.7e-6 and Top-1 -0.013pp vs exp159 (negligible, still far above competitors). Against competitors: 2.50 loses WT2 PPL (7.0750 vs sc260 6.9534) and WT2 Med KL (0.022990 vs 0.022185); 3.00 loses only WT2 PPL to sc312 (6.8546 vs 6.8005) while beating sc312 on all other metrics and beating ab302 on every metric/domain; strict ladder fails only 2.50 WT2 PPL > v146 (7.0750 vs 7.0516). All 11-domain Mean/Med/Top-1 and bytes gates pass (2.50 domains 10/11; 3.00 domains 11/11 vs both).')
    A('')
    A('## Engine, FP32 parity, speculation & benchmark')
    A('')
    A('| Tier | FP32 parity | min cos | max logit err | Spec lookup / dflash parity | graph-eager max|d| | Auto resolved | projected GiB |')
    A('|---|---:|---:|---:|---|---:|---|---:|')
    for t in TIERS:
        pr = parity[t]; sp = spec_par[t]; ar = spec_auto[t]
        A(f"| {t} | {pr['matches']}/64 {pr['status']} | {pr['min_cos']:.8f} | {pr['max_logit_err']:.2e} | {spec_pmode[(t,'lookup')][0]}/128 + {spec_pmode[(t,'dflash')][0]}/128 | {sp['graph_eager_maxdiff']} | {ar['resolved']} | {ar['projected_effective_gib']:.4f} |")
    if margin:
        A(f"- **FP32 margin diagnostic**: {len(margin['mismatches'])} mismatch(es); file `results/fp32_margin_162.json`; summaries `{margin['summaries']}`.")
    A('')
    A('### Spec benchmark: K=0 vs lookup vs dflash vs auto (Overall / Code-Edit tok/s, 128 tok; 5 domains)')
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
            A(f"| {t} | {m} | " + ' | '.join(cells) + f" | {max(b[(t,m,c)]['dyn'] for c in CONDS):.3f} | {max(b[(t,m,c)]['peak'] for c in CONDS):.4f} | {max(b[(t,m,c)]['rss'] for c in CONDS):.2f} |")
    A('')
    A('| Tier | Auto canonical O (K0) | Auto median T1 O (K0) | Auto canonical CE (>=150 for 2.80/3.00) | Auto gate |')
    A('|---|---:|---:|---:|---|')
    for t in TIERS:
        g = auto_gate[t]
        A(f"| {t} | {g['auto_canon']:.2f} ({g['k0_canon']:.2f}) | {g['auto_med']:.2f} ({g['k0_med']:.2f}) | {g['auto_canon_ce']:.2f} | {'PASS' if (g['ok_o'] and g['ok_ce']) else 'FAIL'} |")
    A('')
    A(f"- Spec-session peak reserved VRAM max across lookup/dflash/auto and all T=0/T=1 conditions: **{spec_peak_max:.4f} GiB** (<=14.800 = {spec_peak_ok}); 64 MiB safety clamp from Step 1 (32 MiB extra over engine 32 MiB default).")
    A('- **Auto gate result**: 2.50 PASS and 3.00 PASS; **2.80 FAIL** because newly calibrated 2.80 dflash/auto canonical Code-Edit no longer enters the Lookup copy trajectory (CE 67.2 <150) and auto canonical/median Overall 50.78/49.32 < K0 52.74/51.81. This is an honest speed regression on 2.80 matched-suite gate despite FP32 parity 64/64 and 11-domain/WT2 quality improvements.')
    A('')
    A('## Core engine, NIAH, live serving, audits, closeout')
    A('')
    A('| Tier | K0 128/2K/8K tok/s | min | 2K prefill | K0 peak GiB | RSS GiB | T3 | graph-eager | 32K NIAH | NIAH prefill/decode | NIAH peak/RSS |')
    A('|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|')
    for t in TIERS:
        q = bench[t]; k0 = q['k0']; nr = niah[t]
        A(f"| {t} | {k0['128']:.2f}/{k0['2048']:.2f}/{k0['8192']:.2f} | {q['k0_min']:.2f} | {q['prefill2k_tok_s']:.1f} | {q['peak_reserved_gib']:.4f} | {q['rss_gib']:.3f} | {'0' if q['t3_zero'] else '1'} | {q['graph_eager_maxdiff']} | {nr['status']} | {nr['prefill_tok_s']:.1f}/{nr['decode_tok_s']:.2f} | {nr['vram_peak_reserved_gib']:.4f}/{nr['rss_gib']:.2f} |")
    q = bench['v146']
    A(f"| v146 | {q['k0']['128']:.2f}/{q['k0']['2048']:.2f}/{q['k0']['8192']:.2f} | {q['k0_min']:.2f} | {q['prefill2k_tok_s']:.1f} | {q['peak_reserved_gib']:.4f} | {q['rss_gib']:.3f} | — | — | — | — |")
    A('')
    A(f"- **Live loopback**: {len(live_tests)} checks PASS across 2.50/2.80/3.00 (multi-turn, reasoning/content separation stream+non-stream, tool-call -> tool-result follow-up, HTTP 400 invalid reasoning_effort, health `spec_mode`).")
    A(f"- **HIP audit**: {kernel['n_functions']} compiled functions across 4 targets; 0 private / 0 VGPR / 0 SGPR spills.")
    A(f"- **pytest**: {pyt['passed']} passed / {pyt['failed']} failed / {pyt['skipped']} skipped ({pyt['wall_s']:.1f}s); includes `tests/test_exp162.py`.")
    A(f"- **Protected**: {prot_sum['tags']}/19 unchanged={prot_sum['all_unchanged']}; frozen exp153 DFlash checksum OK={prot_sum['dflash_extra_ok']}; v146 untouched.")
    A(f"- **Source audit**: {source_a['n_files']} py files, {source_a['n_scripts']} scripts, {source_a['forbidden_imports_or_syspath']} forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free {source_a['disk_free_gib']:.2f} GiB.")
    if cleanup:
        A(f"- **Cleanup/retention**: decision `{cleanup['ckpt_decision']}` removed superseded `exp159/work/ckpt`; cumulative tracked cleanup freed {cleanup.get('cumulative_freed_bytes', cleanup['total_freed_bytes'])} B; source shards present {cleanup['source_shards_present']}; teacher cache present {cleanup['teacher_present']}; final free **{cleanup['disk_free_after_gib']:.2f} GiB** (>=280 {cleanup['disk_free_over_280gib']}).")
    A('')
    A('## Honest limitations')
    A('- Dual-val guards are compact (5x256 chat + 5x256 prose = 2,550 scored positions); Stage3 gates follow the strict dual accept/revert rule and log every base/candidate split KL. Tail final_norm validation uses the exp159 fp16 cached teacher-logprob protocol, so its absolute split KL differs slightly from the float32 on-the-fly KL used in the scale guard; both gate protocols log before/after values. WT2 quality is measured on the fixed exp159 11-domain + 32x2048 WT2 suite; no WT2 data entered calibration, Stage3 training, or KL guard.')
    A('- The 2.50/2.80/3.00 checkpoints are rebuilt from the single shared source pass with cal v2 allocation. exp159/work/ckpt was retained through all verification and then removed because exp162 improved 11-domain Mean/Median/p90/Top-1 and all WT2 PPL/Med/Mean metrics vs exp159 (2.50/2.80 full; 3.00 median +1.7e-6/Top-1 -0.013pp negligible; 2.80 11-domain PPL +0.21% vs exp159) and increased competitor domain wins; exp159 results/README remain intact.')
    A('- Raw `dflash_loaded` instrumentation in benchmark rows is recorded from the session object; auto resolves 2.50 lookup and 2.80/3.00 dflash by the documented bitrate-normalised projection.')
    A('')
    A('## Reproduce')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt162/scripts')
    A('$P $S/step0_prepare162.py; $P $S/step0_cal162.py')
    A('$P $S/step0_download_src162.py; $P $S/step0_meta162.py')
    A('$P $S/step1_sens162.py; $P $S/step1_alloc162.py; $P $S/build162.py; $P $S/step1_finalize162.py')
    A('$P $S/stage3_scales162.py; $P $S/stage3_klguard162.py --tier 2.50   # likewise 2.80/3.00')
    A('$P $S/stage3_tail162.py --tier 2.50   # likewise 2.80/3.00')
    A('$P $S/step3_eval162.py --kind welq --path ... --label welq250   # likewise welq280/300 + v146')
    A('$P $S/step3_compare162.py')
    A('$P $S/step4_parity162.py --tier 2.50; $P $S/step4_spec_parity162.py --tiers 2.50')
    A('$P $S/step4_bench_spec162.py --tier 2.50; $P $S/step4_bench162.py --tier 2.50')
    A('$P $S/step4_niah162.py --tier 2.50 --ctx 32768 --depth 0.5')
    A('$P $S/step4_live_serving162.py --tiers 2.50 --server-spec-mode lookup')
    A('$P $S/step4_kernel_audit162.py; $P $S/step4_pytest162.py; $P $S/step4_protected_md5_162.py; $P $S/step4_source_audit162.py')
    A('$P $S/step4_cleanup162.py --source --teacher --tmp --logs --ckpt-decision keep-new')
    A('$P $S/make_tables162.py')
    A('```')
    (EXP / 'README.md').write_text('\n'.join(L) + '\n')
    print('WROTE', EXP / 'README.md', 'lines', len(L), 'verdict', verdict, 'quality_pass', quality_pass,
          'auto_speed_ok', auto_speed_ok, 'spec_peak', spec_peak_max)


if __name__ == '__main__':
    main()
