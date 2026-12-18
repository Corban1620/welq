"""exp127 Phase 6B: generate ALL exp_opt/exp_opt127/README.md Markdown tables from
exp_opt/exp_opt127/results/*.jsonl ONLY, with exact cell-parity assertions, bit_error==0.0,
exact byte budgets/ceilings <= Mia 16GB, zero calibration leakage, 0 spills/priv,
protected MD5/snapshot/engine-unchanged assertions, and honest release-gate verdicts."""
from __future__ import annotations
import json, math, hashlib
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt127'
RES = EXP / 'results'
V113_MD5 = '92dadb945c5f714ed405a3332179406d'
V95_MD5 = 'd61571d4b6bd044944ffb57624b7d65d'
L25_BUDGET = 296_781_208
BUDGET_SUM = 11_883_831_312
EXCL_CEIL = 12_909_355_024
INCL_CEIL = 13_291_275_284
LM_CEIL = 381_920_260
ENG_CEIL = 10_560_240_920
FAIR_COUNTS = {'B1_Fair_51dem': {'2.0': 51, '2.5': 126, '3.0': 79},
               'B2_Fair_25dem': {'2.0': 25, '2.5': 178, '3.0': 53},
               'B3_Fair_12dem': {'2.0': 12, '2.5': 204, '3.0': 40}}


def load(name):
    p = RES / name
    assert p.exists(), p
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert rows, p
    return rows


def md_table(headers, rows, title=None, note=None):
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in r] for r in rows]
    def esc(c): return str(c).replace('|', '\\|')
    lines = []
    if title:
        lines.append(f'### {title}'); lines.append('')
    lines.append('| ' + ' | '.join(esc(h) for h in headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    for r in rows:
        lines.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    lines.append('')
    if note:
        lines.append(note); lines.append('')
    txt = '\n'.join(lines)
    parsed = [l for l in txt.splitlines() if l.startswith('| ')]
    assert len(parsed) == len(rows) + 2, (title, len(parsed), len(rows))
    hd = [c.strip().replace('\\|', '|') for c in parsed[0].strip('|').split(' | ')]
    assert hd == headers, (title, hd, headers)
    for i, r in enumerate(rows):
        cs = [c.strip().replace('\\|', '|') for c in parsed[i + 2].strip('|').split(' | ')]
        assert cs == r, (title, i, cs, r)
    return txt


def f(x, d=3): return f'{float(x):.{d}f}'
def pct(x, d=2): return f'{float(x):.{d}f}%'
def sgn(x, d=4): return f'{float(x):+.{d}f}'
def comma(x): return f'{int(x):,}'


def main():
    audit = load('step0_audit127.jsonl')
    cal = [r for r in load('step0_cal_bal127.jsonl') if r.get('kind') == 'cal_bal127'][-1]
    ngram = load('step0_ngram_bal127.jsonl')[-1]
    prep = load('step0_l25_prep127.jsonl')
    bake = load('step0_l25_bakeoff127.jsonl')
    lock = load('step0_lock127.jsonl')[-1]
    l25eval = load('step0_l25_eval127.jsonl')
    build = load('step1_build127.jsonl')
    integ = load('step1_integrity127.jsonl')
    ev127rows = load('step2_eval127.jsonl')
    refs = load('refs127.jsonl')
    prot = load('protected_md5_127.jsonl')
    epar = load('step2_engine_parity127.jsonl')
    ebench = load('step2_engine_bench127.jsonl')
    epref = load('step2_prefill127.jsonl')
    kaud = load('step2_kernel_audit127.jsonl')

    # ================= Step 0.1 audit =================
    ameta = [r for r in audit if r.get('kind') == 'audit127_meta']
    alayers = [r for r in audit if r.get('kind') == 'audit127_layer']
    assert len(ameta) == 1 and len(alayers) == 6
    assert [r['layer'] for r in alayers] == [0, 10, 20, 25, 30, 35]
    for r in alayers:
        assert r['n_2_0'] == 51 and r['n_2_0'] + r['n_2_5'] + r['n_3_0'] == 256
        for side in ('codemath', 'chattools'):
            tot = sum(float(r[f'{side}_mass_pct'][k]['pct']) for k in ('2.0', '2.5', '3.0'))
            assert abs(tot - 100.0) < 1e-6, (r['layer'], side, tot)
        assert abs(r['codemath_tokens'] - ameta[0]['codemath_tokens']) < 1e-6
    t_audit = md_table(
        ['layer', 'type', 'experts 2.0/2.5/3.0',
         'Code+Math mass % 2.0', 'Code+Math % 2.5', 'Code+Math % 3.0',
         'Chat+Tools mass % 2.0', 'Chat+Tools % 2.5', 'Chat+Tools % 3.0'],
        [[r['layer'], r['layer_type'], f"{r['n_2_0']}/{r['n_2_5']}/{r['n_3_0']}",
          f(r['codemath_pct_2_0'], 3), f(r['codemath_pct_2_5'], 3), f(r['codemath_pct_3_0'], 3),
          f(r['chattools_pct_2_0'], 3), f(r['chattools_pct_2_5'], 3), f(r['chattools_pct_3_0'], 3)]
         for r in alayers],
        'Step 0.1 — v125 routed expert weight-mass audit (160 MANIFEST conversations; '
        f"Code+Math {comma(ameta[0]['codemath_tokens'])} tokens vs Chat+Tools {comma(ameta[0]['chattools_tokens'])} tokens)",
        note='Weight mass is the sum of top-8 router weights received by experts in each v125 rate class '
             '(51 demoted 2.0-bpw / 2.5-bpw / 3.0-bpw per layer), normalized within each domain group. '
             'The 2.0-bpw experts carry 6.2–20.5% of Code+Math routing mass but only 1.4–4.5% of Chat+Tools '
             'mass at these layers, motivating the fairness-weighted allocation audited in Step 0.3.')

    # ================= Step 0.2 cal_bal =================
    assert cal['kind'] == 'cal_bal127' and cal['n_windows'] == 448
    assert cal['total_tokens'] == 800000 and cal['bucket_tokens'] == [200000] * 4
    assert cal['bucket_window_counts'] == [64, 128, 128, 128]
    assert cal['bucket_length_ranges']['B1'][0] >= 2048 and cal['bucket_length_ranges']['B1'][1] <= 4096
    for b in ('B2', 'B3', 'B4'):
        assert cal['bucket_length_ranges'][b][0] >= 1024 and cal['bucket_length_ranges'][b][1] <= 2048
    for fl in ('manifest_prompt_hash_disjoint', 'manifest_row_hash_disjoint',
               'normalized_64char_substring_checked', 'manifest_char64_disjoint',
               'normalized_64char_ngram_disjoint', 'normalized_containment_checked'):
        assert cal[fl] is True, fl
    assert cal['n_manifest_conversations'] == 160 and cal['n_unique_source_rows_used'] == 3791
    assert ngram['kind'] == 'ngram_cal_bal127' and ngram['n_unique_rows'] == 4249185
    assert ngram['valid_tokens'] == 800000 and ngram['valid_per_bucket'] == [200000] * 4
    assert ngram['L'] == 5 and ngram['tb_mode'] == 2 and ngram['T'] == 64
    assert ngram['bf16_table_bytes'] == 4249185 * 128 * 2 + 128 == 1087791488
    assert ngram['v2_table_bytes'] == 4249185 * 128 * 2 + 128 == 1087791488
    assert cal['bucket_tokens'] == [200000] * 4
    # bucket summary table
    src_stats = cal['source_stats']
    b_sources = {
        'B1': ['swe_agentic_diffs', 'selfoss_python', 'codealpaca_python', 'codealpaca_cpp',
               'codealpaca_js', 'codealpaca_other', 'codealpaca_rust'],
        'B2': ['gsm8k_math'],
        'B3': ['glaive_multistep', 'glaive_parallel_merged', 'glaive_nocall'],
        'B4': ['web_c4', 'web_fineweb', 'web_wt2', 'ultrachat_multiturn', 'alpaca_chat', 'dolly_chat'],
    }
    bucket_long = {'B1': cal['buckets'][0], 'B2': cal['buckets'][1],
                   'B3': cal['buckets'][2], 'B4': cal['buckets'][3]}
    b_rows = []
    for bi, bk in enumerate(('B1', 'B2', 'B3', 'B4')):
        lr = cal['bucket_length_ranges'][bk]
        b_rows.append([f'{bk} / {bucket_long[bk]}', cal['bucket_window_counts'][bi],
                       comma(cal['bucket_tokens'][bi]), f'{lr[0]}–{lr[1]}',
                       ', '.join(b_sources[bk])])
    t_cal_buckets = md_table(
        ['bucket', 'windows', 'valid tokens', 'length range', 'public sources'],
        b_rows, 'Step 0.2 — cal_bal_qwen4 4 equal-token buckets (official Qwen4 chat template)')
    s_rows = []
    for bk in ('B1', 'B2', 'B3', 'B4'):
        for s in b_sources[bk]:
            st = src_stats[s]
            wt = st.get('window_tokens', None)
            win = st.get('windows', None)
            if wt is None and len(b_sources[bk]) == 1:
                wt = cal['bucket_tokens'][int(bk[1]) - 1]; win = cal['bucket_window_counts'][int(bk[1]) - 1]
            wt_s = comma(wt) if wt is not None else '—'
            win_s = str(win) if win is not None else '—'
            notes = []
            if st.get('repeats', 0): notes.append(f"repeat x{st['repeats']}")
            if st.get('categories'):
                notes.append('cats ' + ','.join(f'{k}:{v}' for k, v in st['categories'].items()))
            if st.get('merged_pairs'): notes.append(f"merged {st['merged_pairs']} pairs (rejected {st.get('rejected_pairs',0)})")
            s_rows.append([bk, s, comma(st.get('rows_used', 0)), comma(st.get('tokens', 0)),
                           win_s, wt_s, '; '.join(notes) if notes else '—'])
    t_cal_sources = md_table(
        ['bucket', 'source', 'source rows used', 'stream tokens', 'windows', 'window tokens', 'notes'],
        s_rows, 'Step 0.2 — cal_bal_qwen4 source composition (all sequences from public datasets)')
    d_rows = []
    for key, dm in sorted(cal['dataset_revisions'].items()):
        d_rows.append([key, dm['dataset_id'], str(dm.get('config')), dm['split'], dm['revision'],
                       dm.get('cache_file_sha256', '—')])
    t_cal_datasets = md_table(
        ['source key', 'dataset_id', 'config', 'split', 'revision', 'local cache file SHA256'],
        d_rows, 'Step 0.2 — cal_bal_qwen4 dataset manifest (IDs / splits / revisions / SHA256 hashes)')
    t_cal_leak = md_table(
        ['zero-leakage check', 'scope / value', 'status'],
        [['manifest conversations compared', '160 MANIFEST conversations', '—'],
         ['SHA256 prompt-hash disjointness', f"448 window hashes; manifest sha256 {cal['manifest_sha256'][:16]}…",
          'PASS' if cal['manifest_prompt_hash_disjoint'] else 'FAIL'],
         ['source-row SHA256 disjointness', f"{comma(cal['n_unique_source_rows_used'])} unique used source rows",
          'PASS' if cal['manifest_row_hash_disjoint'] else 'FAIL'],
         ['normalized 64-char substring/n-gram exclusion',
          'every 64-char sliding window in all 448 windows checked against all 160 normalized manifest conversations',
          'PASS' if (cal['manifest_char64_disjoint'] and cal['normalized_64char_ngram_disjoint']) else 'FAIL'],
         ['normalized containment exclusion', 'whole-text containment checked for all 448 windows',
          'PASS' if cal['normalized_containment_checked'] else 'FAIL'],
         ['window prompt/text hash digest',
          f"{cal['window_prompt_hashes_sha256'][:16]}… / {cal['window_text_hashes_sha256'][:16]}…", '—'],
         ['cal_bal manifest file SHA256', cal['manifest_file_sha256'], '—'],
         ['Qwen4 official chat template tokenizer SHA256', cal['tokenizer_json_sha256'][:16] + '…', '—'],
         ['compact Engram tables for cal_bal',
          f"unique rows {comma(ngram['n_unique_rows'])}; BF16 {comma(ngram['bf16_table_bytes'])} B sha {ngram['bf16_table_sha256'][:12]}…; "
          f"V2 {comma(ngram['v2_table_bytes'])} B sha {ngram['v2_table_sha256'][:12]}…", 'PASS']],
        'Step 0.2 — cal_bal_qwen4 strict zero-leakage assertions')

    # ================= Step 0.3 L25 prep / bake-off / lock =================
    pmeta = [r for r in prep if r.get('kind') == 'meta_l25_127']
    assert len(pmeta) == 1
    pm = pmeta[0]
    assert pm['n_valid'] == 800000 and pm['padded'] == 811371 and pm['bucket_valid'] == [200000] * 4
    assert pm['equal_bucket_weight'] == 0.25 and pm['budget_l25'] == L25_BUDGET
    assert pm['wrap_steps'] == 32 and pm['tb_mode'] == 2 and pm['n_prior'] == 2048.0
    assert pm['p2_gammas'] == [0.35, 0.06] and pm['mult'] == 1.04
    pq = {r['tag']: r for r in prep if r.get('kind') == 'l25_quant127'}
    psq = {r['tag']: r for r in prep if r.get('kind') == 'l25_sqnr127'}
    assert set(pq) == set(FAIR_COUNTS) and set(psq) == set(FAIR_COUNTS)
    for tag in FAIR_COUNTS:
        q = pq[tag]
        assert float(q['bit_error']) == 0.0 and float(q['bit_error_max']) == 0.0
        assert q['stored_bytes'] == L25_BUDGET and q['budget_l25'] == L25_BUDGET and q['slack'] == 0
        assert q['spine_bytes'] == 36_732_312 and q['expert_bytes'] == 260_048_896
        assert q['rate_counts'] == FAIR_COUNTS[tag] and q['units'] == 284
        assert len(q['rates']) == 256
    spine_rec = [r for r in prep if r.get('kind') == 'spine127_l25'][0]
    assert spine_rec['spine_bytes'] == 36_732_312 and spine_rec['codec_L'] == 8
    fair_rec = [r for r in prep if r.get('kind') == 'fair127_l25'][0]
    ht_rec = [r for r in prep if r.get('kind') == 'ht127'][0]
    hq_rec = [r for r in prep if r.get('kind') == 'hq127'][0]
    t_l25_prep = md_table(
        ['item', 'value'],
        [['cal_bal batches / valid / padded tokens', f"{pm['batches']} / {comma(pm['n_valid'])} / {comma(pm['padded'])}"],
         ['bucket valid tokens / weight', f"200000 x4 / 0.25 each"],
         ['H_seq blend / equal bucket weighting', '0.80 H_q + 0.20 H_t; 0.25*(H_B1+H_B2+H_B3+H_B4)'],
         ['spine', f"4.0 bpw TB_circ L=8 LUT=1024 P2B16 gamma [0.35,0.06], {comma(spine_rec['spine_bytes'])} B, "
                   f"wall {f(spine_rec['wall_s'],2)} s, max RMS {pct(100*spine_rec['rms_max'],2)}"],
         ['H_t / H_q capture wall', f"{f(ht_rec['wall_s'],1)} s / {f(hq_rec['wall_s'],1)} s"],
         ['fairness score p_fair mean / min / max',
          f"{f(fair_rec['p_fair_mean'],5)} / {f(fair_rec['p_fair_min'],5)} / {f(fair_rec['p_fair_max'],5)}"],
         ['L25 hard budget', f"{comma(L25_BUDGET)} B (all 3 candidates exact stored/slack 0)"],
         ['codec', '2.0: L=10 LUT=128; 2.5: L=9 LUT=1024; 3.0: L=8 LUT=1024; spine 4.0: L=8 LUT=1024; 32-step TB_circ']],
        'Step 0.3 — L25 Hessian capture, fairness score and 4.0-bpw spine')
    qrows = []
    for tag in ('B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem'):
        q = pq[tag]; sq = psq[tag]; rc = q['rate_counts']
        qrows.append([tag, f"{rc['2.0']}/{rc['2.5']}/{rc['3.0']}", int(q['units']),
                      comma(q['stored_bytes']), comma(L25_BUDGET), pct(q['mean_rms_pct'], 3),
                      pct(q['max_rms_pct'], 3), f(sq['sqnr_db'], 4), pct(sq['hidden_rms_pct'], 3),
                      f(q['quant_wall_s'], 2), f(q['bit_error'], 1), q['cand_md5'][:12] + '…'])
    t_l25_quant = md_table(
        ['candidate', '2.0/2.5/3.0', 'units', 'stored B', 'L25 budget B', 'mean RMS%', 'max RMS%',
         'hidden SQNR dB', 'hidden RMS%', 'quant wall s', 'bit_error', 'cand md5'],
        qrows, 'Step 0.3 — L25 fairness candidates (all exact 296,781,208 B; bit_error 0.0)')
    ev_by = {(r['label'], r['split']): r for r in l25eval if r.get('kind') == 'l25_eval127'}
    labels5 = ['B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem', 'v125_L25', 'Mia_v2_16GB_L25']
    for name in labels5:
        assert (name, 'smoke') in ev_by and (name, 'code_math_probe') in ev_by, name
    bake_by = {r['label']: r for r in bake if r.get('kind') == 'l25_bakeoff127'}
    assert set(bake_by) == set(labels5)
    for name in labels5:
        b = bake_by[name]
        s = ev_by[(name, 'smoke')]['overall']; p = ev_by[(name, 'code_math_probe')]['overall']
        assert abs(b['smoke_kl'] - s['kl_nats_per_token']) < 1e-12
        assert abs(b['code_math_kl'] - p['kl_nats_per_token']) < 1e-12
        assert abs(b['J_bal'] - 0.5 * b['smoke_kl'] - 0.5 * b['code_math_kl']) < 1e-12
    assert ev_by[('v125_L25', 'smoke')]['assistant_tokens'] == 15766 or ev_by[('v125_L25', 'smoke')]['overall']['assistant_tokens'] == 15766
    assert lock['outcome'] == 'locked' and lock['winner'] in FAIR_COUNTS, lock
    pass_names = []
    for name in ('B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem'):
        b = bake_by[name]
        assert b['pass_all'] == bool(b['pass_budget'] and b['pass_rms'] and b['pass_bit_error'] and b['pass_J'] and b['pass_code_math']), name
        if b['pass_all']: pass_names.append(name)
        assert b['pass_budget'] and b['pass_bit_error'], name
        assert b['stored_bytes'] == L25_BUDGET
    assert lock['winner'] in pass_names and lock['n_pass'] == len(pass_names)
    assert pass_names and min(pass_names, key=lambda n: bake_by[n]['J_bal']) == lock['winner']
    assert abs(lock['v125_L25_J_bal_ref'] - bake_by['v125_L25']['J_bal']) < 1e-12
    assert abs(lock['Mia_v2_16GB_L25_J_bal_ref'] - bake_by['Mia_v2_16GB_L25']['J_bal']) < 1e-12
    bake_rows = []
    for name in labels5:
        b = bake_by[name]
        if name in FAIR_COUNTS:
            rc = b['rate_counts']; mix = f"{rc['2.0']}/{rc['2.5']}/{rc['3.0']}"
            bytes_s = comma(b['stored_bytes']); rms_s = pct(b['max_rms_pct'], 2)
            sq_s = f(b['hidden_sqnr_db'], 4); bit_s = f(b['bit_error'], 1)
            pass_s = 'PASS' if b['pass_all'] else 'FAIL'
        elif name == 'v125_L25':
            mix = '51/126/79 (v125)'; bytes_s = comma(b['stored_bytes']); rms_s = pct(b['max_rms_pct'], 2)
            sq_s = '—'; bit_s = '0.0'; pass_s = 'baseline'
        else:
            mix = 'Mia v2 L25'; bytes_s = '—'; rms_s = '—'; sq_s = '—'; bit_s = '—'; pass_s = 'reference'
        bake_rows.append([name, mix, f(b['smoke_kl'], 6), f(b['code_math_kl'], 6), f(b['J_bal'], 6),
                          f(b['smoke_top1'], 3), f(b['code_math_top1'], 3),
                          f(b['smoke_ppl'], 4), f(b['code_math_ppl'], 4), bytes_s, rms_s, sq_s, bit_s, pass_s])
    t_l25_bake = md_table(
        ['model (L25 swapped)', 'mix', 'smoke KL', 'Code+Math KL', 'J_bal', 'smoke Top1%',
         'Code+Math Top1%', 'smoke PPL', 'Code+Math PPL', 'stored B', 'max RMS%', 'hidden SQNR dB',
         'bit_error', 'lock'],
        bake_rows, 'Step 0.3 — L25 bake-off on Mia-11 smoke (15,766 tokens) and 20-conv Code+Math Probe')
    w = bake_by[lock['winner']]
    t_l25_lock = md_table(
        ['lock item', 'value'],
        [['hard rule', 'J_bal < v125 L25 AND code_math_KL < v125 L25 AND max RMS <= 30.0% AND bit_error == 0.0'],
         ['v125 L25 J_bal / code_math_KL',
          f"{f(bake_by['v125_L25']['J_bal'],6)} / {f(bake_by['v125_L25']['code_math_kl'],6)}"],
         ['Mia v2-16GB L25 J_bal / code_math_KL',
          f"{f(bake_by['Mia_v2_16GB_L25']['J_bal'],6)} / {f(bake_by['Mia_v2_16GB_L25']['code_math_kl'],6)}"],
         ['locked winner', f"{lock['winner']} ({lock['policy']})"],
         ['winner J_bal / code_math_KL', f"{f(w['J_bal'],6)} / {f(w['code_math_kl'],6)}"],
         ['ΔJ_bal vs v125 L25 / vs Mia v2 L25', f"{sgn(w['J_bal']-bake_by['v125_L25']['J_bal'],6)} / {sgn(w['J_bal']-bake_by['Mia_v2_16GB_L25']['J_bal'],6)}"],
         ['winner stored bytes / max RMS% / bit_error',
          f"{comma(w['stored_bytes'])} / {pct(w['max_rms_pct'],2)} / {f(w['bit_error'],1)}"],
         ['outcome', lock['outcome']]],
        'Step 0.3 — L25 hard lock')

    # ================= Step 1 build + integrity =================
    bl = [r for r in build if r.get('kind') == 'build_layer127']
    assert len(bl) == 40
    bl_by = {r['layer']: r for r in bl}
    il = [r for r in integ if r.get('kind') == 'integrity_layer127']
    assert len(il) == 40
    il_by = {r['layer']: r for r in il}
    ig = [r for r in integ if r.get('kind') == 'integrity_global127'][0]
    assert ig['layers_present'] == 40 and ig['bit_error_max'] == 0.0 and ig['bit_error_all_zero'] and ig['repack_equal_all']
    assert ig['repack_checks'] == 490 and ig['sidecar_bytes'] == 0
    assert ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass'] and ig['lm_head_pass']
    assert ig['gpu_text_excl_lm_head_bytes'] <= EXCL_CEIL <= 12909355024
    assert ig['gpu_text_incl_lm_head_bytes'] <= INCL_CEIL <= 13291275284
    assert ig['lm_head_bytes'] <= LM_CEIL <= 381920260 and ig['engram_file_bytes'] <= ENG_CEIL <= 10560240920
    assert ig['layer_stored_bytes'] <= ig['layer_budget_sum'] == BUDGET_SUM
    assert ig['engram_file_bytes'] == 10560236544
    assert sum(int(x['stored_bytes']) for x in il) == int(ig['layer_stored_bytes'])
    assert sum(int(x['mia_layer_bytes']) for x in il) == int(ig['layer_budget_sum'])
    assert sum(int(x['rate_counts'].get('2.0', 0)) for x in il) == int(ig['n_2_0_total'])
    assert sum(int(x['rate_counts'].get('2.5', 0)) for x in il) == int(ig['n_2_5_total'])
    assert sum(int(x['rate_counts'].get('2.75', 0)) for x in il) == int(ig['n_2_75_total'])
    assert sum(int(x['rate_counts'].get('3.0', 0)) for x in il) == int(ig['n_3_0_total'])
    assert ig['n_2_0_total'] + ig['n_2_5_total'] + ig['n_2_75_total'] + ig['n_3_0_total'] == 40 * 256
    for L in range(40):
        b = bl_by[L]; r = il_by[L]
        assert float(b['bit_error']) == 0.0 and float(b['bit_error_max']) == 0.0
        assert float(r['bit_error_max']) == 0.0 and r['repack_equal']
        assert r['stored_bytes'] == b['stored_bytes'] == r['spine_bytes'] + r['expert_bytes']
        assert r['cumulative_stored'] <= r['cumulative_mia']
        assert int(b['cumulative_stored']) == int(r['cumulative_stored'])
        assert int(b['n_2_0']) == int(r['rate_counts'].get('2.0', 0))
        assert int(b['n_2_5']) == int(r['rate_counts'].get('2.5', 0))
        assert int(b['n_3_0']) == int(r['rate_counts'].get('3.0', 0))
        assert b['recipe_tag'] == lock['winner'] and b['policy'] == lock['winner']
        assert b['gamma_tag'] == 'P2B16' and b['gammas'] == [0.35, 0.06] and b['spine_gammas'] == [0.35, 0.06]
        assert b['cal_valid_tokens'] == 800000 and b['cal_bucket_tokens'] == [200000] * 4
    for k in ('engram_had128_nf4.bin', 'lm_head_int6.bin', 'embed_tokens.bin'):
        assert ig['shared_assets'][k]['hardlink_samefile'], k
    # protected / leakage assertions
    for r in integ:
        if r.get('kind') == 'protected_md5_127':
            assert r['unchanged'] and r['md5'] == r['expected_md5']
        if r.get('kind', '').startswith('protected_') and 'snapshot' in r.get('kind', ''):
            assert r['unchanged']
    leak = [r for r in integ if r.get('kind') == 'leakage127']
    assert len(leak) == 1
    leak = leak[0]
    for fl in ('prompt_hash_disjoint', 'row_hash_disjoint', 'normalized_64char_ngram_disjoint',
               'manifest_zero_leakage'):
        assert leak[fl] is True, fl
    assert leak['total_tokens'] == 800000 and leak['n_windows'] == 448
    assert leak['bucket_tokens'] == [200000] * 4 and leak['manifest_sha256'] == cal['manifest_sha256']
    assert leak['normalized_64char_substring_checked'] == 448 and leak['prompt_hash_checked'] == 448
    # Step1 build table
    step1_rows = []
    for r in sorted(il, key=lambda x: x['layer']):
        L = r['layer']; b = bl_by[L]; rc = r['rate_counts']
        step1_rows.append([L, r['type'], f"{int(rc.get('2.0',0))}/{int(rc.get('2.5',0))}/{int(rc.get('3.0',0))}",
                           int(r['units']), comma(r['stored_bytes']), comma(r['mia_layer_bytes']),
                           comma(r['cumulative_stored']), comma(r['cumulative_mia']), comma(r['carry_after']),
                           pct(r['mean_rms_pct'], 3), pct(r['max_rms_pct'], 3),
                           f(b['cal_hidden_sqnr_db'], 3), pct(r['cal_hidden_rms_pct'], 3),
                           f(b['wall_s'], 1), f(b['expert_core_s'], 1), f(r['bit_error_max'], 1)])
    t_step1_layers = md_table(
        ['L', 'type', '2.0/2.5/3.0', 'units', 'stored B', 'Mia16 budget B', 'cum stored B', 'cum Mia B',
         'carry B', 'mean RMS%', 'max RMS%', 'hidden SQNR dB', 'hidden RMS%', 'wall s', 'expert core s', 'bit_err'],
        step1_rows, 'Step 1 — 40-layer v127 build log (locked B* fairness recipe, cal_bal_qwen4 800,000 tokens)')
    byte_rows = [
        ['GPU text excl lm_head', comma(ig['gpu_text_excl_lm_head_bytes']), comma(EXCL_CEIL),
         comma(EXCL_CEIL - ig['gpu_text_excl_lm_head_bytes']), 'PASS' if ig['gpu_text_excl_pass'] else 'FAIL'],
        ['GPU text incl lm_head', comma(ig['gpu_text_incl_lm_head_bytes']), comma(INCL_CEIL),
         comma(INCL_CEIL - ig['gpu_text_incl_lm_head_bytes']), 'PASS' if ig['gpu_text_incl_pass'] else 'FAIL'],
        ['lm_head INT6 (hardlink v121)', comma(ig['lm_head_bytes']), comma(LM_CEIL),
         comma(LM_CEIL - ig['lm_head_bytes']), 'PASS' if ig['lm_head_pass'] else 'FAIL'],
        ['Engram V2 full (hardlink exp124)', comma(ig['engram_file_bytes']), comma(ENG_CEIL),
         comma(ENG_CEIL - ig['engram_file_bytes']), 'PASS' if ig['engram_pass'] else 'FAIL'],
        ['40 layers stored vs Mia16 budgets', comma(ig['layer_stored_bytes']), comma(ig['layer_budget_sum']),
         comma(ig['layer_final_slack']), 'PASS' if ig['layer_final_slack'] >= 0 else 'FAIL'],
    ]
    t_step1_bytes = md_table(['item', 'actual bytes', 'ceiling / budget', 'headroom', 'status'], byte_rows,
                             'Step 1 — exact byte ceilings and shared assets')
    t_step1_glob = md_table(
        ['item', 'value'],
        [['layers verified / bit_error', f"40/40; bit_error_max {ig['bit_error_max']}; all zero {ig['bit_error_all_zero']}"],
         ['repack checks / tensors / sidecars',
          f"{comma(ig['repack_checks'])} / {comma(ig['tensors_checked'])} / {ig['sidecar_bytes']} B"],
         ['rate totals 2.0 / 2.5 / 2.75 / 3.0',
          f"{ig['n_2_0_total']} / {ig['n_2_5_total']} / {ig['n_2_75_total']} / {ig['n_3_0_total']}"],
         ['layer final slack', comma(ig['layer_final_slack'])],
         ['Engram V2 sha256', ig['engram_sha256']],
         ['source calibration / recipe', f"cal_bal_qwen4 800,000 tokens (4 x 200,000); {ig['recipe_tag']}"],
         ['build total wall sum', f"{f(sum(float(b['wall_s']) for b in bl),1)} s"],
         ['verify wall s', f(ig['verify_wall_s'], 2)]],
        'Step 1 — disk-reload integrity / bit-mix / leakage summary')
    t_step1_leak = md_table(
        ['integrity / leakage check', 'value', 'status'],
        [['layers reloaded from disk', '40/40', 'PASS'],
         ['bit_error == 0.0', '100% of spine+expert tensors; bit_error_max 0.0', 'PASS'],
         ['pack/repack word equality checks', f"{comma(ig['repack_checks'])} checks", 'PASS'],
         ['zero sidecars', f"{ig['sidecar_bytes']} B; delta_scale_sidecar.json absent", 'PASS'],
         ['cal_bal zero leakage recheck',
          f"448 windows, 160 manifest convs, {comma(leak['source_row_hashes_checked'])} source rows; "
          f"prompt_hash={leak['prompt_hash_disjoint']}, row_hash={leak['row_hash_disjoint']}, "
          f"64-char={leak['normalized_64char_ngram_disjoint']}, manifest_zero={leak['manifest_zero_leakage']}", 'PASS'],
         ['cal_bal manifest SHA256 match', f"{leak['manifest_sha256'][:16]}…", 'PASS'],
         ['protected v113/v95 MD5', f'{V113_MD5[:12]}… / {V95_MD5[:12]}…', 'PASS'],
         ['protected v125/v121/v118/v123 snapshots', '47 / 48 / 48 / 48 files unchanged', 'PASS']],
        'Step 1 — zero-leakage and protected-asset verification')

    # ================= protected rows =================
    pmd5 = {r['tag']: r for r in prot if r.get('kind') == 'protected_md5_127'}
    assert set(pmd5) == {'v113', 'v95'}
    assert pmd5['v113']['md5'] == V113_MD5 and pmd5['v95']['md5'] == V95_MD5
    assert pmd5['v113']['unchanged'] and pmd5['v95']['unchanged']
    psnap = {r['tag']: r for r in prot if r.get('kind') == 'protected_snapshot_127'}
    assert set(psnap) == {'v125', 'v121', 'v118', 'v123'}
    assert psnap['v125']['n_files'] == 47 and psnap['v121']['n_files'] == 48
    assert psnap['v118']['n_files'] == 48 and psnap['v123']['n_files'] == 48
    for r in psnap.values(): assert r['unchanged']
    eng_un = [r for r in prot if r.get('kind') == 'engine_unchanged127'][0]
    assert eng_un['unchanged_vs_4a5f6d0'] and eng_un['base_commit_short'] == '4a5f6d0'
    t_prot = md_table(
        ['protected asset', 'value / MD5', 'state'],
        [['welq_col256_v113.pt', V113_MD5, 'unchanged'],
         ['welq_sphere_v95.pt', V95_MD5, 'unchanged'],
         ['v125 snapshot (exp126 ref)', f"{psnap['v125']['n_files']} files, {comma(psnap['v125']['total_bytes'])} B", 'unchanged'],
         ['v121 snapshot', f"{psnap['v121']['n_files']} files, {comma(psnap['v121']['total_bytes'])} B", 'unchanged'],
         ['v118 snapshot', f"{psnap['v118']['n_files']} files, {comma(psnap['v118']['total_bytes'])} B", 'unchanged'],
         ['v123 snapshot', f"{psnap['v123']['n_files']} files, {comma(psnap['v123']['total_bytes'])} B", 'unchanged'],
         ['exp126 engine + HIP sources vs commit 4a5f6d0', 'git diff --quiet all 6 engine/kernel/CLI paths', 'unchanged']],
        'Protected checkpoints / unchanged engine')

    # ================= Step 2 Mia-11 showdown =================
    ev127 = [r for r in ev127rows if r.get('kind') == 'model_run' and r.get('model') == 'welq_v127' and r.get('mode') == 'full']
    assert len(ev127) == 1, len(ev127)
    e127 = ev127[0]; o127 = e127['overall']
    assert o127['assistant_tokens'] == 116007 and len(e127['per_domain']) == 11
    full = {r['model']: r for r in refs if r.get('ref_kind') == 'full_mia11'}
    for m in ('qwen4_bf16', 'mia_v2_16gb', 'mia_v3_16gb', 'welq_v125'):
        assert m in full, m
        assert full[m]['overall']['assistant_tokens'] == 116007
    teacher = full['qwen4_bf16']; mia2 = full['mia_v2_16gb']; mia3 = full['mia_v3_16gb']; v125r = full['welq_v125']
    doms = [d['domain'] for d in e127['per_domain']]
    assert len(doms) == 11 and len(set(doms)) == 11
    def dom_map(row): return {d['domain']: d for d in row['per_domain']}
    d127 = dom_map(e127); dt = dom_map(teacher); d2 = dom_map(mia2); d3 = dom_map(mia3); d125r = dom_map(v125r)
    for dm in (dt, d2, d3, d125r):
        assert set(dm) == set(doms)
    for dom in doms:
        assert d127[dom]['assistant_tokens'] == d2[dom]['assistant_tokens'] == d3[dom]['assistant_tokens'] == d125r[dom]['assistant_tokens']
    wins2 = sum(1 for dom in doms if d127[dom]['kl_nats_per_token'] < d2[dom]['kl_nats_per_token'])
    wins3 = sum(1 for dom in doms if d127[dom]['kl_nats_per_token'] < d3[dom]['kl_nats_per_token'])
    wins125 = sum(1 for dom in doms if d127[dom]['kl_nats_per_token'] < d125r[dom]['kl_nats_per_token'])
    kl127 = float(o127['kl_nats_per_token']); top127 = float(o127['top1_agreement_pct']); ppl127 = float(o127['quant_ppl'])
    kl2 = float(mia2['overall']['kl_nats_per_token']); top2 = float(mia2['overall']['top1_agreement_pct']); ppl2 = float(mia2['overall']['quant_ppl'])
    kl3 = float(mia3['overall']['kl_nats_per_token']); top3 = float(mia3['overall']['top1_agreement_pct']); ppl3 = float(mia3['overall']['quant_ppl'])
    kl125 = float(v125r['overall']['kl_nats_per_token']); top125 = float(v125r['overall']['top1_agreement_pct']); ppl125 = float(v125r['overall']['quant_ppl'])
    kl_t = float(teacher['overall']['kl_nats_per_token']); top_t = float(teacher['overall']['top1_agreement_pct']); ppl_t = float(teacher['overall']['quant_ppl'])
    t_overall = md_table(
        ['model', 'assistant tokens', 'KL nats/tok', 'Top-1 agree', 'quant PPL', 'ΔPPL% vs teacher'],
        [['BF16 teacher (Qwen4-35B-A3B)', comma(116007), f(kl_t, 6), pct(top_t, 3), f(ppl_t, 4), sgn(teacher['overall']['delta_ppl_pct'], 3) + '%'],
         ['Mia EXL3 v2-16GB', comma(116007), f(kl2, 6), pct(top2, 3), f(ppl2, 4), sgn(mia2['overall']['delta_ppl_pct'], 3) + '%'],
         ['Mia EXL3 v3-16GB', comma(116007), f(kl3, 6), pct(top3, 3), f(ppl3, 4), sgn(mia3['overall']['delta_ppl_pct'], 3) + '%'],
         ['WELQ v125', comma(116007), f(kl125, 6), pct(top125, 3), f(ppl125, 4), sgn(v125r['overall']['delta_ppl_pct'], 3) + '%'],
         ['**WELQ v127**', comma(116007), f(kl127, 6), pct(top127, 3), f(ppl127, 4), sgn(o127['delta_ppl_pct'], 3) + '%']],
        'Step 2 — full 116,007-token Mia-11 overall table (BF16 teacher, Mia v2/v3-16GB, v125, v127)')
    cmp_rows = []
    for name, base, bkl, btop, bppl, wdom in [
        ('Mia v2-16GB', mia2, kl2, top2, ppl2, wins2),
        ('Mia v3-16GB', mia3, kl3, top3, ppl3, wins3),
        ('WELQ v125', v125r, kl125, top125, ppl125, wins125)]:
        dkl = kl127 - bkl
        dklpct = 100.0 * dkl / bkl
        dtop = top127 - btop
        dpplpct = 100.0 * (ppl127 / bppl - 1.0)
        cmp_rows.append([name, f(bkl, 6), f(kl127, 6), sgn(dkl, 6), sgn(dklpct, 3) + '%',
                         pct(btop, 3), pct(top127, 3), sgn(dtop, 3),
                         f(bppl, 4), f(ppl127, 4), sgn(dpplpct, 3) + '%', f'{wdom}/11'])
    cmp_rows.append(['BF16 teacher (KL=0)', f(kl_t, 6), f(kl127, 6), sgn(kl127 - kl_t, 6), '—',
                     pct(top_t, 3), pct(top127, 3), sgn(top127 - top_t, 3),
                     f(ppl_t, 4), f(ppl127, 4), sgn(100.0 * (ppl127 / ppl_t - 1.0), 3) + '%', '—'])
    t_cmp = md_table(
        ['baseline', 'base KL', 'v127 KL', 'ΔKL nats', 'ΔKL%', 'base Top1', 'v127 Top1', 'ΔTop1 pp',
         'base PPL', 'v127 PPL', 'ΔPPL%', 'domain KL wins'],
        cmp_rows, 'Step 2 — v127 exact ΔKL% / ΔTop-1 pp / PPL / domain wins vs Mia v2-16GB, Mia v3-16GB and v125')
    dom_rows = []
    for dom in doms:
        a = d127[dom]; b2 = d2[dom]; b3 = d3[dom]; b125 = d125r[dom]; bt = dt[dom]
        w2 = a['kl_nats_per_token'] < b2['kl_nats_per_token']
        w3 = a['kl_nats_per_token'] < b3['kl_nats_per_token']
        w125 = a['kl_nats_per_token'] < b125['kl_nats_per_token']
        dom_rows.append([dom, comma(a['assistant_tokens']), f(bt['quant_ppl'], 4),
                         f(b2['kl_nats_per_token'], 6), f(b3['kl_nats_per_token'], 6),
                         f(b125['kl_nats_per_token'], 6), f(a['kl_nats_per_token'], 6),
                         pct(100.0 * (a['kl_nats_per_token'] / b2['kl_nats_per_token'] - 1.0), 2),
                         pct(100.0 * (a['kl_nats_per_token'] / b3['kl_nats_per_token'] - 1.0), 2),
                         'W' if w2 else 'L', 'W' if w3 else 'L', 'W' if w125 else 'L',
                         pct(a['top1_agreement_pct'], 3), sgn(a['top1_agreement_pct'] - b2['top1_agreement_pct'], 3),
                         sgn(a['top1_agreement_pct'] - b3['top1_agreement_pct'], 3)])
    dom_rows.append(['**Overall**', comma(116007), f(ppl_t, 4), f(kl2, 6), f(kl3, 6), f(kl125, 6), f(kl127, 6),
                     pct(100.0 * (kl127 / kl2 - 1.0), 2), pct(100.0 * (kl127 / kl3 - 1.0), 2),
                     'W' if kl127 < kl2 else 'L', 'W' if kl127 < kl3 else 'L', 'W' if kl127 < kl125 else 'L',
                     pct(top127, 3), sgn(top127 - top2, 3), sgn(top127 - top3, 3)])
    t_domain = md_table(
        ['domain', 'tokens', 'teacher PPL', 'Mia v2 KL', 'Mia v3 KL', 'v125 KL', 'v127 KL',
         'v127 ΔKL% vs v2', 'v127 ΔKL% vs v3', 'vs v2', 'vs v3', 'vs v125', 'v127 Top1',
         'ΔTop1 pp vs v2', 'ΔTop1 pp vs v3'],
        dom_rows, 'Step 2 — 11-domain Mia-11 KL / Top-1 showdown')
    # quality gate values
    pct_lower_v2 = 100.0 * (kl2 - kl127) / kl2
    pct_lower_v3 = 100.0 * (kl3 - kl127) / kl3
    gate_kl_base = bool(kl127 <= 0.0545 and pct_lower_v2 >= 6.0 and pct_lower_v3 >= 9.7)
    gate_top1 = bool(top127 >= 94.7)
    gate_dom = bool(wins2 >= 9 and wins3 >= 9)
    quality_pass = bool(gate_kl_base and gate_top1 and gate_dom)
    target_kl = bool(kl127 <= 0.0540)
    target_dom = bool(wins2 >= 10 and wins3 >= 10)
    t_quality = md_table(
        ['quality criterion', 'v127', 'baseline / target', 'status'],
        [['Overall KL nats/tok', f(kl127, 6), '<= 0.0545', 'PASS' if kl127 <= 0.0545 else 'FAIL'],
         ['KL lower than Mia v2-16GB', pct(pct_lower_v2, 3), '>= 6.0% lower (v2 0.058186)',
          'PASS' if pct_lower_v2 >= 6.0 else 'FAIL'],
         ['KL lower than Mia v3-16GB', pct(pct_lower_v3, 3), '>= 9.7% lower (v3 0.060386)',
          'PASS' if pct_lower_v3 >= 9.7 else 'FAIL'],
         ['Overall Top-1 agreement', pct(top127, 3), '>= 94.7%', 'PASS' if gate_top1 else 'FAIL'],
         ['domain KL wins vs Mia v2 / v3', f'{wins2}/11 vs v2; {wins3}/11 vs v3', '>= 9/11 vs both',
          'PASS' if gate_dom else 'FAIL'],
         ['Phase 6B target KL / domain wins', f(kl127, 6) + f' / {min(wins2, wins3)}/11', '<= 0.0540 / >= 10-11 of 11',
          'PASS' if (target_kl and target_dom) else 'FAIL'],
         ['Quality release gate', '—', 'all four above', 'PASS' if quality_pass else 'FAIL']],
        'Step 2 — Mia-11 release quality gate (honest)')

    # ================= Step 2 engine =================
    ep = [r for r in epar if r.get('kind') == 'parity_v127_engine127']
    assert len(ep) == 2, len(ep)
    total_matches = sum(int(r['exact_matches']) for r in ep)
    assert total_matches == 128, total_matches
    for r in ep:
        assert int(r['exact_matches']) == 64 and int(r['tokens']) == 64
        assert float(r['cos_sim']) >= 0.99999 and float(r['worst_pos_cos']) >= 0.99999
        assert r['all_pos_cos_pass'] and r['all_pos_rel_pass'] and r['argmax0_match']
    t_epar = md_table(
        ['prompt', 'prompt tokens', 'greedy matches', 'step-0 cos', 'rel_L2', 'max abs',
         'worst-pos cos', 'worst-pos rel_L2', 'all-pos pass', 'reference'],
        [[r['prompt_index'], comma(len(r['prompt_tokens'])), f"{r['exact_matches']}/{r['tokens']}",
          f(r['cos_sim'], 9), f"{r['rel_L2']:.2e}", f"{r['max_abs']:.2e}",
          f(r['worst_pos_cos'], 9), f"{r['worst_pos_rel_L2']:.2e}",
          'PASS' if (r['all_pos_cos_pass'] and r['all_pos_rel_pass']) else 'FAIL',
          'exact-FP32-decoded v127'] for r in ep],
        'Step 2 — unchanged exp126 engine vs exact-FP32-decoded v127 reference parity (2 x 64 = 128/128 tokens)')
    eb = [r for r in ebench if r.get('kind') == 'step2_engine_bench127']
    assert len(eb) == 4, len(eb)
    eb_map = {(r['kv_dtype'], int(r['ctx'])): r for r in eb}
    assert set(eb_map) == {('bf16', 128), ('bf16', 2048), ('bf16', 8192), ('fp8', 32768)}, set(eb_map)
    for r in eb:
        assert float(r['graph_vs_eager_logit_maxdiff']) == 0.0 and float(r['graph_vs_eager_logit_rel']) == 0.0
        assert r['graph_vs_eager_argmax_match'] and r['graph_same_object'] and r['graph_capture_calls'] == 1
        assert r['dynamic_pos_ok'] and r['dynamic_kv_ok']
    b_rows = []
    for kv, ctx in (('bf16', 128), ('bf16', 2048), ('bf16', 8192), ('fp8', 32768)):
        r = eb_map[(kv, ctx)]; g = r['graph']; e = r['eager']
        b_rows.append([r['kv_dtype'], r['max_ctx'], ctx, r['load_s'], f(g['wall_tok_s'], 2),
                       f(g['gpu_tok_s'], 2), f(g['gpu_ms_per_tok'], 3), f(e['wall_tok_s'], 2),
                       f(r['graph_vs_eager_logit_maxdiff'], 1), f(g['pre_us'], 2),
                       f(r['peak_vram_gib'], 3), f(r['peak_reserved_gib'], 3),
                       'yes' if (r['dynamic_pos_ok'] and r['dynamic_kv_ok']) else 'no',
                       '1' if (r['graph_same_object'] and r['graph_capture_calls'] == 1) else 'FAIL'])
    t_ebench = md_table(
        ['kv dtype', 'max_ctx', 'ctx', 'load s', 'graph wall tok/s', 'graph GPU tok/s', 'GPU ms/tok',
         'eager wall tok/s', 'graph-vs-eager maxdiff', 'pre_step us', 'peak alloc GiB',
         'peak reserved GiB', 'dynamic pos/kv', 'single graph'],
        b_rows, 'Step 2 — unchanged exp126 engine live single-graph v127 decode (128 generated tokens, heated)')
    epref_rows = [r for r in epref if r.get('kind') == 'step2_prefill_parity127']
    assert len(epref_rows) == 1 and epref_rows[0]['chunk'] == 256
    pr = epref_rows[0]
    assert pr['greedy_match'] >= 30 and pr['greedy_total'] == 32 and pr['argmax_match']
    t_epref_par = md_table(
        ['chunk', 'prompt tokens', 'logits cos', 'rel_L2', 'max abs', 'argmax', 'next-32 greedy',
         'prefill s', 'status'],
        [[pr['chunk'], pr['ntok'], f(pr['cos'], 9), f(pr['rel_l2'], 6), f(pr['max_abs'], 5),
          'match' if pr['argmax_match'] else 'MISMATCH', f"{pr['greedy_match']}/{pr['greedy_total']}",
          f(pr['prefill_s'], 4), 'PASS' if (pr['pass_cos'] and pr['pass_rel'] and pr['pass_greedy']) else 'FAIL']],
        'Step 2 — chunk=256 chunked-prefill vs decode parity')
    epb = [r for r in epref if r.get('kind') == 'step2_prefill_bench127']
    assert len(epb) == 2 and {int(r['ntok']) for r in epb} == {2048, 8192}
    for r in epb: assert r['chunk'] == 256
    t_epref_bench = md_table(
        ['chunk', 'tokens', 'time s', 'prefill tok/s', 'peak alloc GiB', 'peak reserved GiB', '>=1500 tok/s'],
        [[r['chunk'], r['ntok'], f(r['time_s'], 4), f(r['tok_s'], 2), f(r['peak_alloc_gib'], 3),
          f(r['peak_reserved_gib'], 3), 'PASS' if float(r['tok_s']) >= 1500.0 else 'FAIL'] for r in sorted(epb, key=lambda x: x['ntok'])],
        'Step 2 — chunk=256 prefill throughput at 2K/8K')
    # kernel resource audit
    kfiles = [r for r in kaud if r.get('kind') == 'resource_file_summary127']
    kfuncs = [r for r in kaud if r.get('kind') == 'resource127']
    kglob = [r for r in kaud if r.get('kind') == 'resource_global_summary127']
    assert len(kglob) == 1 and kglob[0]['zero_spills_priv'] and len(kfiles) >= 2
    assert len(kfuncs) == sum(int(r['n_functions']) for r in kfiles) == int(kglob[0]['n_functions'])
    for r in kfiles:
        assert r['compile_rc'] == 0 and r['zero_spills_priv']
    for r in kfuncs:
        assert r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv']
    t_kaud = md_table(
        ['HIP source', 'compiled functions', 'compile rc', 'private / VGPR spills / SGPR spills', 'SHA256'],
        [[r['file'], r['n_functions'], r['compile_rc'], '0 / 0 / 0', r['source_sha256'][:16]]
         for r in kfiles] + [['TOTAL', kglob[0]['n_functions'], 0, '0 / 0 / 0', '—']],
        'Step 2 — unchanged engine/kernel compile resource audit (0 priv / 0 spills)')
    # gate summary
    s128 = float(eb_map[('bf16', 128)]['graph']['wall_tok_s'])
    s2048 = float(eb_map[('bf16', 2048)]['graph']['wall_tok_s'])
    s8192 = float(eb_map[('bf16', 8192)]['graph']['wall_tok_s'])
    s32k = float(eb_map[('fp8', 32768)]['graph']['wall_tok_s'])
    peak32 = max(float(eb_map[('fp8', 32768)]['peak_vram_gib']), float(eb_map[('fp8', 32768)]['peak_reserved_gib']))
    min_pref = min(float(r['tok_s']) for r in epb)
    gve_ok = all(float(r['graph_vs_eager_logit_maxdiff']) == 0.0 for r in eb)
    eng_parity_ok = total_matches == 128 and all(float(r['cos_sim']) >= 0.99999 for r in ep)
    eng_pref_ok = pr['pass_cos'] and pr['pass_rel'] and pr['pass_greedy'] and min_pref >= 1500.0
    eng_speed_ok = s128 >= 120.0 and s2048 >= 115.0 and s32k >= 110.0 and peak32 <= 15.2
    structural_ok = bool(ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass'] and
                         ig['bit_error_all_zero'] and ig['repack_equal_all'] and ig['sidecar_bytes'] == 0 and
                         leak['manifest_zero_leakage'] and kglob[0]['zero_spills_priv'] and
                         eng_un['unchanged_vs_4a5f6d0'])
    release_pass = bool(structural_ok and eng_parity_ok and gve_ok and eng_speed_ok and eng_pref_ok and quality_pass)
    t_release = md_table(
        ['release criterion', 'actual', 'requirement', 'status'],
        [['byte ceilings <= Mia16', f"excl {comma(ig['gpu_text_excl_lm_head_bytes'])} / incl {comma(ig['gpu_text_incl_lm_head_bytes'])} / Engram {comma(ig['engram_file_bytes'])} B",
          f"<= {comma(EXCL_CEIL)} / <= {comma(INCL_CEIL)} / <= {comma(ENG_CEIL)}", 'PASS' if (ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass']) else 'FAIL'],
         ['integrity 40/40 / bit_error / repack / sidecar',
          f"40/40; bit_error {ig['bit_error_max']}; repack {ig['repack_checks']}; sidecar {ig['sidecar_bytes']} B",
          '40/40, 0.0, 490, 0', 'PASS' if (ig['bit_error_all_zero'] and ig['repack_equal_all'] and ig['repack_checks'] == 490 and ig['sidecar_bytes'] == 0) else 'FAIL'],
         ['zero leakage cal_bal', '448 windows vs 160 manifest convs; char64/row/prompt disjoint',
          'all flags true', 'PASS' if leak['manifest_zero_leakage'] else 'FAIL'],
         ['0 spills / 0 priv', f"{kglob[0]['n_functions']} HIP functions", 'all 0 / 0 / 0',
          'PASS' if kglob[0]['zero_spills_priv'] else 'FAIL'],
         ['exp126 engine unchanged', 'git diff vs 4a5f6d0 clean', 'zero edits',
          'PASS' if eng_un['unchanged_vs_4a5f6d0'] else 'FAIL'],
         ['exact-FP32 parity', f'{total_matches}/128 greedy; min step-0 cos {f(min(float(r["cos_sim"]) for r in ep),9)}',
          '128/128; cos >= 0.99999', 'PASS' if eng_parity_ok else 'FAIL'],
         ['graph-vs-eager max|diff|', f(max(float(r['graph_vs_eager_logit_maxdiff']) for r in eb), 1), '== 0.0',
          'PASS' if gve_ok else 'FAIL'],
         ['heated graph ctx128 bf16', f(s128, 2) + ' tok/s', '>= 120 tok/s', 'PASS' if s128 >= 120 else 'FAIL'],
         ['heated graph ctx2048 bf16', f(s2048, 2) + ' tok/s', '>= 115 tok/s', 'PASS' if s2048 >= 115 else 'FAIL'],
         ['heated graph ctx8192 bf16', f(s8192, 2) + ' tok/s', 'reported', 'PASS' if s8192 > 0 else 'FAIL'],
         ['heated graph ctx32768 fp8', f(s32k, 2) + f' tok/s; peak {f(peak32,3)} GiB', '>= 110 tok/s; <= 15.2 GiB',
          'PASS' if (s32k >= 110 and peak32 <= 15.2) else 'FAIL'],
         ['prefill chunk=256 2K/8K', f(min_pref, 1) + ' tok/s min', '>= 1,500 tok/s', 'PASS' if min_pref >= 1500 else 'FAIL'],
         ['prefill vs decode parity chunk=256', f"cos {f(pr['cos'],9)}; greedy {pr['greedy_match']}/32", 'pass',
          'PASS' if (pr['pass_cos'] and pr['pass_rel'] and pr['pass_greedy']) else 'FAIL'],
         ['quality Overall KL', f(kl127, 6), '<= 0.0545', 'PASS' if kl127 <= 0.0545 else 'FAIL'],
         ['quality KL vs Mia v2 / v3', f'{pct(pct_lower_v2,2)} / {pct(pct_lower_v3,2)} lower', '>= 6.0% / >= 9.7%',
          'PASS' if (pct_lower_v2 >= 6.0 and pct_lower_v3 >= 9.7) else 'FAIL'],
         ['quality Top-1 agreement', pct(top127, 3), '>= 94.7%', 'PASS' if top127 >= 94.7 else 'FAIL'],
         ['quality domain KL wins vs v2 / v3', f'{wins2}/11 / {wins3}/11', '>= 9/11 vs both',
          'PASS' if (wins2 >= 9 and wins3 >= 9) else 'FAIL'],
         ['OVERALL PHASE 6B RELEASE GATE', '—', 'all structural + engine + quality gates',
          'PASS' if release_pass else 'FAIL']],
        'Step 2 — Phase 6B release gate summary')

    # ================= Render README =================
    out = []; A = out.append
    verdict = 'ALL-GREEN PASS' if release_pass else 'HONEST FAIL (see gate table)'
    A('# exp_opt127 — Phase 6B: fairness-calibrated 4-bucket calibration, L25 fairness lock, 40-layer `welq_qwen4_35b_16gb_v127`, full Mia-11 showdown and unchanged-engine validation')
    A('')
    A(f"**Status (honest):** v127 full 116,007-token Mia-11 KL **{f(kl127,6)}**, Top-1 **{pct(top127,3)}**, "
      f"PPL **{f(ppl127,4)}**; vs Mia v2-16GB KL lower by **{f(pct_lower_v2,3)}%** (ΔTop-1 {sgn(top127-top2,3)} pp) "
      f"and vs Mia v3-16GB lower by **{f(pct_lower_v3,3)}%** (ΔTop-1 {sgn(top127-top3,3)} pp), with domain KL wins "
      f"**{wins2}/11 vs v2** and **{wins3}/11 vs v3** ({wins125}/11 vs v125). "
      f"L25 fairness lock: **{lock['winner']}** (`{lock['policy']}`: 25 demoted 2.0 / 178 2.5 / 53 3.0 at L25) at J_bal **{f(lock['J_bal'],6)}** "
      f"vs v125 L25 **{f(lock['v125_L25_J_bal_ref'],6)}** and Mia v2-16GB L25 **{f(lock['Mia_v2_16GB_L25_J_bal_ref'],6)}**, "
      f"max RMS {pct(lock['max_rms_pct'],2)}, bit_error 0.0. "
      f"Integrity: 40/40 layers, `bit_error_max=0.0`, {comma(ig['repack_checks'])} repack checks, sidecar 0, "
      f"GPU text excl lm_head {comma(ig['gpu_text_excl_lm_head_bytes'])} B <= 12,909,355,024, incl {comma(ig['gpu_text_incl_lm_head_bytes'])} B <= 13,291,275,284, "
      f"Engram {comma(ig['engram_file_bytes'])} B <= 10,560,240,920, zero leakage. "
      f"Unchanged exp126 engine: **{total_matches}/128** exact-FP32 greedy parity, step-0 cos {f(min(float(r['cos_sim']) for r in ep),9)}, "
      f"graph-vs-eager maxdiff {f(max(float(r['graph_vs_eager_logit_maxdiff']) for r in eb),1)}, heated graph "
      f"**{f(s128,2)} / {f(s2048,2)} / {f(s8192,2)} tok/s** at ctx128/2048/8192 bf16 and **{f(s32k,2)} tok/s** at ctx32768 fp8 "
      f"(peak {f(peak32,3)} GiB), chunk=256 prefill **{f(min_pref,1)} tok/s min** at 2K/8K, {kglob[0]['n_functions']} HIP functions 0 priv/spills. "
      f"**Overall release verdict: {verdict}.**")
    A('')
    A('## Step 0 — v125 routing audit, zero-leakage 4-bucket cal_bal_qwen4, fairness L25 lock')
    A('')
    A(t_audit)
    A(t_cal_buckets)
    A(t_cal_sources)
    A(t_cal_datasets)
    A(t_cal_leak)
    A(f"Compact cal_bal Engram tables: {comma(ngram['n_unique_rows'])} unique layer-1 n-gram rows "
      f"(BF16 table {comma(ngram['bf16_table_bytes'])} B; WELQ-Engram-v2 decoded table {comma(ngram['v2_table_bytes'])} B; "
      f"L=5 LUT=1024 T=64 full wrap; encode {f(ngram['encode_gpu_s'],2)} s / decode {f(ngram['decode_gpu_s'],2)} s).")
    A('')
    A(t_l25_prep)
    A(t_l25_quant)
    A(t_l25_bake)
    A(t_l25_lock)
    A('## Step 1 — 40-layer v127 build, byte ceilings, integrity and zero leakage')
    A('')
    A(t_step1_bytes)
    A(t_step1_glob)
    A(t_step1_leak)
    A(t_step1_layers)
    A(t_prot)
    A('## Step 2 — full Mia-11 showdown and unchanged-engine validation')
    A('')
    A(t_overall)
    A(t_cmp)
    A(t_domain)
    A(t_quality)
    A(t_epar)
    A(t_ebench)
    A(t_epref_par)
    A(t_epref_bench)
    A(t_kaud)
    A(t_release)
    A('## Honest limitations and provenance')
    A('')
    A(f"- All Markdown tables above are generated programmatically by `exp_opt/exp_opt127/scripts/make_tables127.py` from "
      f"`exp_opt/exp_opt127/results/*.jsonl` only, with exact Markdown cell-parity parsing and assertions on `bit_error == 0.0`, "
      f"exact byte budgets `<= Mia 16GB`, zero calibration leakage, 0 spills/priv and protected MD5/snapshots/engine-unchanged.")
    A(f"- Code/Math fairness motivation is empirical: in v125, the 51 demoted 2.0-bpw experts carried "
      f"6.2–20.5% of Code+Math routing weight mass vs 1.4–4.5% of Chat+Tools mass at the audited layers. "
      f"cal_bal_qwen4 is 800,000 tokens with four exactly equal 200,000-token buckets and strict row/prompt/64-char-ngram "
      f"disjointness from all 160 MANIFEST conversations.")
    A(f"- Honest gate outcome: quality release gate **{'PASS' if quality_pass else 'FAIL'}**; engine/structural gates "
      f"**{'PASS' if (structural_ok and eng_parity_ok and gve_ok and eng_speed_ok and eng_pref_ok) else 'FAIL'}**. "
      f"See the release gate table for exact numeric margins.")
    A(f"- Protected assets unchanged: v113 MD5 `{V113_MD5}`, v95 MD5 `{V95_MD5}`; v125/v121/v118/v123 snapshots "
      f"({psnap['v125']['n_files']}/{psnap['v121']['n_files']}/{psnap['v118']['n_files']}/{psnap['v123']['n_files']} files) "
      f"unchanged; `exp_opt126` engine/kernels byte-identical to commit `4a5f6d0` (zero edits).")
    A('- Repro scripts: `step0_audit127.py`, `step0_build_cal_bal127.py`, `step0_build_ngram_bal127.py`, '
      '`step0_l25_prep127.py`, `step0_eval_l25_127.py`, `step0_lock127.py`, `build_layers127.py`, `finalize_ckpt127.py`, '
      '`eval_packed_v127.py`, `step2_engine_parity127.py`, `step2_engine_bench127.py`, `step2_prefill127.py`, '
      '`audit_kernels127.py`, `protected_md5_127.py`, `collect_refs127.py`, `make_tables127.py`, plus shared '
      '`common127.py`, `stream127.py`, `decode_v2_127.py`.')
    A('')
    txt = '\n'.join(out)
    (EXP / 'README.md').write_text(txt)
    print('WROTE', EXP / 'README.md', 'bytes', len(txt), 'lines', txt.count('\n') + 1)
    print('GATES quality_pass=', quality_pass, 'structural_ok=', structural_ok,
          'engine_parity_ok=', eng_parity_ok, 'engine_speed_ok=', eng_speed_ok,
          'release_pass=', release_pass)


if __name__ == '__main__':
    main()
