"""exp128 Phase 6C: generate ALL exp_opt/exp_opt128/README.md Markdown tables from
exp_opt/exp_opt128/results/*.jsonl ONLY, with exact cell-parity assertions, bit_error
== 0.0, exact byte budgets <= Mia 12GB, zero leakage vs MANIFEST, 0 spills/priv,
protected MD5/snapshots/engine-unchanged assertions, and honest release gates."""
from __future__ import annotations
import json, math, hashlib
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt128'
RES = EXP / 'results'
V113_MD5 = '92dadb945c5f714ed405a3332179406d'
V95_MD5 = 'd61571d4b6bd044944ffb57624b7d65d'
L25_BUDGET = 246_449_560
BUDGET_SUM = 9_870_565_392
EXCL_CEIL = 10_896_089_104
INCL_CEIL = 11_278_009_364
LM_CEIL = 381_920_260
ENG_CEIL = 10_560_240_920
CAND_TAGS = ['C1_25only_P2', 'C2_25_30_P2', 'C3_25only_P4']
EVAL_MODELS = CAND_TAGS + ['v121_L25', 'Mia_v2_12GB_L25']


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
    m3 = load('step0_mia_v3_12gb128.jsonl')
    m3chk = next(r for r in m3 if r.get('kind') == 'mia_v3_12gb_check128')
    m3ref = next(r for r in m3 if r.get('kind') == 'mia_v2_12gb_ref128')
    prep = load('step0_l25_prep128.jsonl')
    bake = load('step0_l25_bakeoff128.jsonl')
    lock = load('step0_lock128.jsonl')[-1]
    l25eval = load('step0_l25_eval128.jsonl')
    build = load('step1_build128.jsonl')
    integ = load('step1_integrity128.jsonl')
    ev128rows = load('step2_eval128.jsonl')
    refs = load('refs128.jsonl')
    prot = load('protected_md5_128.jsonl')
    pmd5 = {r['tag']: r for r in prot if r.get('kind') == 'protected_md5_128'}
    assert pmd5['v113']['unchanged'] is True and pmd5['v113']['md5'] == V113_MD5
    assert pmd5['v95']['unchanged'] is True and pmd5['v95']['md5'] == V95_MD5
    psnap_chk = {r['tag']: r for r in prot if r.get('kind') == 'protected_snapshot_128'}
    assert set(psnap_chk) == {'v127', 'v125', 'v121', 'v118', 'v123'}
    for tag, r in psnap_chk.items():
        assert r['unchanged'] is True and int(r['n_files']) > 0, tag
    epar = load('step2_engine_parity128.jsonl')
    ebench = load('step2_engine_bench128.jsonl')
    epref = load('step2_prefill128.jsonl')
    kaud = load('step2_kernel_audit128.jsonl')

    # ================= Step 0.1 Mia v3-12GB baseline check =================
    assert m3chk['kind'] == 'mia_v3_12gb_check128'
    assert m3chk['ceilings_match_v2_12gb'] is True
    assert int(m3chk['gpu_text_excl_lm_head_bytes']) == EXCL_CEIL
    assert int(m3chk['gpu_text_incl_lm_head_bytes']) == INCL_CEIL
    assert int(m3chk['engram_ceiling_bytes']) == ENG_CEIL
    assert int(m3chk['lm_head_ceiling_bytes']) == LM_CEIL
    assert int(m3chk['text_layer_bytes']) == BUDGET_SUM
    assert int(m3chk['layer_budget_sum']) == BUDGET_SUM
    assert m3chk['downloaded'] is False and m3chk['full_eval_done'] is False
    assert m3chk['disk_free_bytes'] < int(m3chk['threshold_bytes'])
    t_v3 = md_table(
        ['item', 'value', 'status'],
        [['repo', m3chk['repo'], '—'],
         ['disk free on /run/media at check', f"{comma(m3chk['disk_free_bytes'])} B ({f(m3chk['disk_free_gib'],3)} GiB)", '—'],
         ['download threshold', f"{comma(m3chk['threshold_bytes'])} B ({f(m3chk['threshold_gib'],1)} GiB)", 'not met'],
         ['local cached model paths', ', '.join(m3chk['cached_model_paths']) if m3chk['cached_model_paths'] else 'none', '—'],
         ['downloaded / full eval / live decode', f"no / no / no ({m3chk['skipped_reason']})", 'honest skip'],
         ['ceilings match Mia v2-12GB', f"excl {comma(m3chk['gpu_text_excl_lm_head_bytes'])} B ({f(m3chk['gpu_text_excl_gib'],4)} GiB); "
          f"incl {comma(m3chk['gpu_text_incl_lm_head_bytes'])} B ({f(m3chk['gpu_text_incl_gib'],4)} GiB); "
          f"Engram {comma(m3chk['engram_ceiling_bytes'])} B; lm_head {comma(m3chk['lm_head_ceiling_bytes'])} B", 'PASS'],
         ['per-layer budget sum (40 layers)', f"{comma(m3chk['layer_budget_sum'])} B", 'PASS']],
        'Step 0.1 — Mia EXL3-v3-12GB baseline disk-space check and ceiling verification')
    o2 = m3ref['overall']
    src_disp = m3ref['source_file']
    if src_disp.startswith('exp_opt') and not src_disp.startswith('exp_opt/'):
        src_disp = 'exp_opt/' + src_disp
    t_v2ref = md_table(
        ['baseline', 'KL nats/tok', 'Top-1 agree', 'quant PPL', 'tokens', 'source'],
        [['Mia v2-12GB', f(o2['kl_nats_per_token'], 6), pct(o2['top1_agreement_pct'], 4),
          f(o2['quant_ppl'], 4), comma(o2['assistant_tokens']), src_disp]],
        'Step 0.1 — carried clean Mia v2-12GB full-eval reference')

    # ================= Step 0.2 L25 prep / candidates / bake-off / lock =================
    pmeta = [r for r in prep if r.get('kind') == 'meta_l25_128']
    assert len(pmeta) == 1
    pm = pmeta[0]
    assert pm['n_valid'] == 800000 and pm['padded'] == 811371 and pm['bucket_valid'] == [200000] * 4
    assert pm['equal_bucket_weight'] == 0.25 and pm['budget_l25'] == L25_BUDGET
    assert pm['wrap_steps'] == 32 and pm['tb_mode'] == 2 and pm['n_prior'] == 2048.0
    assert pm['p2_gammas'] == [0.35, 0.06] and pm['p4_gammas'] == [0.45, 0.2, 0.08, 0.03]
    assert pm['mult'] == 1.04 and pm['cal_source'] == 'cal_bal_qwen4'
    pq = {r['tag']: r for r in prep if r.get('kind') == 'l25_quant128'}
    psq = {r['tag']: r for r in prep if r.get('kind') == 'l25_sqnr128'}
    assert set(pq) == set(CAND_TAGS) and set(psq) == set(CAND_TAGS), (set(pq), set(psq))
    EXPECT_COUNTS = {
        'C1_25only_P2': {'2.0': 228, '2.5': 28, '3.0': 0},
        'C2_25_30_P2': {'2.0': 230, '2.5': 24, '3.0': 2},
        'C3_25only_P4': {'2.0': 228, '2.5': 28, '3.0': 0},
    }
    EXPECT_GAMMA = {'C1_25only_P2': 'P2B16', 'C2_25_30_P2': 'P2B16', 'C3_25only_P4': 'P4aB16'}
    for tag in CAND_TAGS:
        q = pq[tag]
        assert float(q['bit_error']) == 0.0 and float(q['bit_error_max']) == 0.0
        assert q['stored_bytes'] == L25_BUDGET and q['budget_l25'] == L25_BUDGET and q['slack'] == 0
        assert q['spine_bytes'] == 36_732_312 and q['expert_bytes'] == 209_717_248
        assert q['rate_counts'] == EXPECT_COUNTS[tag], (tag, q['rate_counts'])
        assert q['gamma_tag'] == EXPECT_GAMMA[tag]
        assert q['units'] == 28 and len(q['rates']) == 256
        assert float(psq[tag]['sqnr_db']) > 0.0
    spine_rec = [r for r in prep if r.get('kind') == 'spine128_l25'][0]
    assert spine_rec['spine_bytes'] == 36_732_312 and spine_rec['codec_L'] == 8
    fair_rec = [r for r in prep if r.get('kind') == 'fair128_l25'][0]
    ht_rec = [r for r in prep if r.get('kind') == 'ht128'][0]
    hq_rec = [r for r in prep if r.get('kind') == 'hq128'][0]
    prefix_rec = [r for r in prep if r.get('kind') == 'prefix_q128'][0]
    t_l25_prep = md_table(
        ['item', 'value'],
        [['cal_bal_qwen4 (reused, SHA re-asserted)', f"800,000 valid tokens = 4 x 200,000; 448 windows; manifest sha {pm['reused_cal_bal_manifest_sha256'][:16]}…"],
         ['compact cal_bal Engram tables', f"BF16 sha {pm['reused_ngram_bf16_sha256'][:12]}…; WELQ-v2 sha {pm['reused_ngram_v2_sha256'][:12]}…"],
         ['base context for H_q', 'v121 prefix layers 0..24 with WELQ-Engram-v2 at layer 1'],
         ['cal_bal batches / valid / padded tokens', f"{pm['batches']} / {comma(pm['n_valid'])} / {comma(pm['padded'])}"],
         ['bucket valid tokens / weight', '200000 x4 / 0.25 each'],
         ['H_seq blend / equal bucket weighting', '0.80 H_q + 0.20 H_t; 0.25*(H_B1+H_B2+H_B3+H_B4)'],
         ['spine', f"4.0 bpw TB_circ L=8 LUT=1024 P2B16 gamma [0.35,0.06], {comma(spine_rec['spine_bytes'])} B, "
                   f"wall {f(spine_rec['core_s'],2)} s, max RMS {pct(100*spine_rec['rms_max'],2)}"],
         ['v121 prefix replay / H_t / H_q wall', f"{f(prefix_rec['wall_s'],1)} s / {f(ht_rec['wall_s'],1)} s / {f(hq_rec['wall_s'],1)} s"],
         ['fairness score p_fair mean / min / max',
          f"{f(fair_rec['p_fair_mean'],5)} / {f(fair_rec['p_fair_min'],5)} / {f(fair_rec['p_fair_max'],5)}"],
         ['L25 hard budget', f"{comma(L25_BUDGET)} B (all 3 candidates exact stored/slack 0)"],
         ['codec', '2.0: L=10 LUT=128; 2.5: L=9 LUT=1024; 3.0: L=8 LUT=1024; spine 4.0: L=8 LUT=1024; 32-step TB_circ'],
         ['recipe', 'upward allocation from 2.0 floor with min-max fairness S_e=(0.5*mean_d(p)+0.5*max_d(p))*trace(W H W^T); 4-bucket cal_bal Hessian']],
        'Step 0.2 — L25 Hessians, min-max fairness and 4.0-bpw spine')
    qrows = []
    for tag in CAND_TAGS:
        q = pq[tag]; sq = psq[tag]; rc = q['rate_counts']
        qrows.append([tag, q['gamma_tag'], f"{rc['2.0']}/{rc['2.5']}/{rc['3.0']}", int(q['units']),
                      comma(q['stored_bytes']), comma(L25_BUDGET), pct(q['mean_rms_pct'], 3),
                      pct(q['max_rms_pct'], 3), f(sq['sqnr_db'], 4), pct(sq['hidden_rms_pct'], 3),
                      f(q['quant_wall_s'], 2), f(q['spine_wall_s'], 2), f(q['work_s'], 2),
                      f(q['bit_error'], 1), q['cand_md5'][:12] + '…'])
    t_l25_quant = md_table(
        ['candidate', 'expert gamma', '2.0/2.5/3.0', 'units', 'stored B', 'L25 budget B', 'mean RMS%',
         'max RMS%', 'hidden SQNR dB', 'hidden RMS%', 'quant wall s', 'spine wall s', 'work s',
         'bit_error', 'cand md5'],
        qrows, 'Step 0.2 — L25 12GB fairness candidates (all exact 246,449,560 B; bit_error 0.0)')
    # bake-off eval rows
    ev = [r for r in l25eval if r.get('kind') == 'l25_eval128']
    by = {(r['label'], r['split']): r for r in ev}
    for name in EVAL_MODELS:
        assert (name, 'smoke') in by and (name, 'code_math_probe') in by, name
    b_map = {r['label']: r for r in bake if r.get('kind') == 'l25_bakeoff128'}
    assert set(b_map) == set(EVAL_MODELS), (set(b_map), set(EVAL_MODELS))
    for name in EVAL_MODELS:
        b = b_map[name]
        assert int(b['smoke_tokens']) == 15766 and int(b['code_math_tokens']) == 15678
        assert abs(float(b['J_bal']) - 0.5 * (float(b['smoke_kl']) + float(b['code_math_kl']))) < 1e-12
        if name in CAND_TAGS:
            assert float(b['bit_error']) == 0.0 and b['stored_bytes'] == L25_BUDGET
            assert abs(float(b['work_s']) - float(pq[name]['work_s'])) < 1e-9
    # hard lock assertions
    assert lock['kind'] == 'lock128' and lock['outcome'] == 'locked', lock
    assert lock['winner'] in CAND_TAGS
    w = b_map[lock['winner']]
    assert float(w['J_bal']) == float(lock['J_bal'])
    assert float(w['J_bal']) < float(lock['v121_L25_J_bal_ref'])
    assert float(w['max_rms_pct']) <= 31.0 and float(w['work_s']) <= 260.0 and w.get('pass_all') is True
    assert float(w['bit_error']) == 0.0 and int(w['stored_bytes']) == L25_BUDGET
    b_rows = []
    for name in EVAL_MODELS:
        b = b_map[name]
        rc = b.get('rate_counts')
        if name in CAND_TAGS:
            mix = f"{rc['2.0']}/{rc['2.5']}/{rc['3.0']} ({b['gamma_tag']})"
        elif name == 'v121_L25':
            mix = f"{rc['2.0']}/{rc['2.5']}/{rc['3.0']} (v121)"
        else:
            mix = 'Mia v2 L25'
        status = ('LOCKED' if name == lock['winner'] else
                  ('PASS' if b.get('pass_all') else 'baseline/reference'))
        b_rows.append([name, mix, f(b['smoke_kl'], 6), f(b['code_math_kl'], 6), f(b['J_bal'], 6),
                       pct(b['smoke_top1'], 3), pct(b['code_math_top1'], 3),
                       f(b['smoke_ppl'], 4), f(b['code_math_ppl'], 4),
                       (comma(b['stored_bytes']) if b['stored_bytes'] is not None else '—'),
                       (pct(b['max_rms_pct'], 2) if b['max_rms_pct'] is not None else '—'),
                       (f(b['hidden_sqnr_db'], 4) if b['hidden_sqnr_db'] is not None else '—'),
                       (f(b['work_s'], 2) if b['work_s'] is not None else '—'),
                       (f(b['bit_error'], 1) if b['bit_error'] is not None else '—'),
                       status])
    t_l25_bake = md_table(
        ['model (L25 swapped)', 'mix', 'smoke KL', 'Code+Math KL', 'J_bal', 'smoke Top1%',
         'Code+Math Top1%', 'smoke PPL', 'Code+Math PPL', 'stored B', 'max RMS%', 'hidden SQNR dB',
         'work s', 'bit_error', 'status'],
        b_rows, 'Step 0.2 — L25 12GB bake-off on Mia-11 smoke (15,766 tokens) and 20-conv Code+Math Probe (15,678 tokens)')
    t_l25_lock = md_table(
        ['lock item', 'value'],
        [['hard rule', 'J_bal < v121 L25 AND max RMS <= 31.0% AND work <= 260 s/layer AND bit_error == 0'],
         ['P2 preference rule', 'prefer P2 if P4 J_bal gain < 0.00015 for > 40 s/layer extra wall'],
         ['v121 L25 J_bal / Code+Math KL', f"{f(lock['v121_L25_J_bal_ref'],6)} / {f(lock['v121_L25_code_math_kl'],6)}"],
         ['Mia v2-12GB L25 J_bal / Code+Math KL', f"{f(lock['Mia_v2_12GB_L25_J_bal_ref'],6)} / {f(lock['Mia_v2_12GB_L25_code_math_kl'],6)}"],
         ['argmin candidate / P2 preference applied', f"{lock['argmin_J_bal_candidate']} / {'yes' if lock['p2_preference_applied'] else 'no'}"],
         ['locked winner', f"{lock['winner']} ({lock['gamma_tag']})"],
         ['winner J_bal / smoke KL / Code+Math KL', f"{f(lock['J_bal'],6)} / {f(lock['smoke_kl'],6)} / {f(lock['code_math_kl'],6)}"],
         ['winner max RMS% / work s / stored bytes', f"{pct(lock['max_rms_pct'],2)} / {f(lock['work_s'],2)} / {comma(lock['stored_bytes'])}"],
         ['outcome', lock['outcome']]],
        'Step 0.2 — L25 hard lock')

    # ================= Step 1 v128 build/integrity =================
    ig = [r for r in integ if r.get('kind') == 'integrity_global128']
    assert len(ig) == 1
    ig = ig[0]
    leak = [r for r in integ if r.get('kind') == 'leakage128']
    assert len(leak) == 1
    leak = leak[0]
    ilay = [r for r in integ if r.get('kind') == 'integrity_layer128']
    assert len(ilay) == 40 and [r['layer'] for r in ilay] == list(range(40))
    blog = {int(r['layer']): r for r in build if r.get('kind') == 'build_layer128'}
    assert len(blog) == 40
    assert ig['layers_present'] == 40 and ig['bit_error_max'] == 0.0 and ig['bit_error_all_zero']
    expected_repack = 250 + 40 * (6 if lock['winner'] == 'C2_25_30_P2' else 4)
    assert ig['repack_equal_all'] and ig['repack_checks'] == expected_repack and ig['sidecar_bytes'] == 0
    assert ig['recipe_tag'] == lock['winner']
    assert ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['lm_head_pass'] and ig['engram_pass']
    assert int(ig['gpu_text_excl_lm_head_bytes']) <= EXCL_CEIL
    assert int(ig['gpu_text_incl_lm_head_bytes']) <= INCL_CEIL
    assert int(ig['engram_file_bytes']) <= ENG_CEIL
    assert int(ig['layer_stored_bytes']) <= BUDGET_SUM
    assert leak['manifest_zero_leakage'] is True and leak['prompt_hash_disjoint'] and leak['row_hash_disjoint']
    assert leak['normalized_64char_ngram_disjoint'] and leak['normalized_containment_checked'] == 448
    for r in ilay:
        assert r['bit_error_max'] == 0.0 and r['repack_equal'] is True
        assert int(r['carry_after']) >= 0
        assert r['cumulative_stored'] <= r['cumulative_mia']
        assert r['cal_hidden_sqnr_db'] > 0.0
    assert sum(int(r['stored_bytes']) for r in ilay) == int(ig['layer_stored_bytes'])
    assert sum(int(r['units']) for r in ilay) == int(ig['n_2_5_total']) + 2 * int(ig['n_3_0_total'])
    assert int(ig['n_2_0_total']) + int(ig['n_2_5_total']) + int(ig['n_3_0_total']) == 40 * 256
    if EXPECT_GAMMA[lock['winner']] == 'P2B16' and lock['winner'] != 'C2_25_30_P2':
        assert int(ig['n_3_0_total']) == 0
    elif lock['winner'] == 'C2_25_30_P2':
        assert int(ig['n_3_0_total']) == 2 * 40
    t_bytes = md_table(
        ['item', 'actual bytes', 'ceiling / budget', 'headroom', 'status'],
        [['GPU text excl lm_head', comma(ig['gpu_text_excl_lm_head_bytes']), comma(EXCL_CEIL),
          comma(EXCL_CEIL - ig['gpu_text_excl_lm_head_bytes']), 'PASS' if ig['gpu_text_excl_pass'] else 'FAIL'],
         ['GPU text incl lm_head', comma(ig['gpu_text_incl_lm_head_bytes']), comma(INCL_CEIL),
          comma(INCL_CEIL - ig['gpu_text_incl_lm_head_bytes']), 'PASS' if ig['gpu_text_incl_pass'] else 'FAIL'],
         ['lm_head INT6 (hardlink v121)', comma(ig['lm_head_bytes']), comma(LM_CEIL),
          comma(LM_CEIL - ig['lm_head_bytes']), 'PASS' if ig['lm_head_pass'] else 'FAIL'],
         ['Engram V2 full (hardlink exp124)', comma(ig['engram_file_bytes']), comma(ENG_CEIL),
          comma(ENG_CEIL - ig['engram_file_bytes']), 'PASS' if ig['engram_pass'] else 'FAIL'],
         ['40 layers stored vs Mia12 budgets', comma(ig['layer_stored_bytes']), comma(BUDGET_SUM),
          comma(BUDGET_SUM - ig['layer_stored_bytes']), 'PASS' if ig['layer_stored_bytes'] <= BUDGET_SUM else 'FAIL'],
         ['embed_tokens.bin (hardlink v121)', comma(ig['embed_bytes']), '—', '—', 'hardlinked'],
         ['fixed_text tensor bytes', comma(ig['fixed_text_bytes']), '—', '—', 'exact BF16 HC/router/norms']],
        'Step 1 — exact byte ceilings and shared assets (Mia 12GB)')
    build_wall_sum = sum(float(r['wall_s']) for r in blog.values())
    t_glob = md_table(
        ['item', 'value'],
        [['layers verified / bit_error', f"40/40; max {f(ig['bit_error_max'],1)} (all zero)"],
         ['repack checks / tensors checked', f"{ig['repack_checks']} / {comma(ig['tensors_checked'])}"],
         ['sidecar bytes', f"{ig['sidecar_bytes']}"],
         ['layer stored / budget / final slack', f"{comma(ig['layer_stored_bytes'])} / {comma(ig['layer_budget_sum'])} / {comma(ig['layer_final_slack'])} B"],
         ['expert bit-mix 2.0 / 2.5 / 2.75 / 3.0', f"{comma(ig['n_2_0_total'])} / {comma(ig['n_2_5_total'])} / {comma(ig['n_2_75_total'])} / {comma(ig['n_3_0_total'])}"],
         ['recipe / gamma', f"{ig['recipe_tag']} / {ig['gamma_tag']}"],
         ['build total wall sum / verify wall', f"{f(build_wall_sum,1)} s / {f(ig['verify_wall_s'],2)} s"],
         ['zero leakage vs MANIFEST', f"448 windows, 160 manifest convs; all flags true" if leak['manifest_zero_leakage'] else 'FAIL'],
         ['protected MD5s', f"v113 {V113_MD5[:12]}… / v95 {V95_MD5[:12]}… unchanged"],
         ['protected snapshots', 'v127/v125/v121/v118/v123 unchanged'],
         ['engine unchanged', 'exp126 engine/kernels byte-identical to 4a5f6d0']],
        'Step 1 — disk-reload integrity / bit-mix / leakage summary')
    t_leak = md_table(
        ['zero-leakage check', 'scope / value', 'status'],
        [['manifest conversations compared', '160 MANIFEST conversations', '—'],
         ['SHA256 prompt-hash disjointness', f"448 window hashes; manifest sha256 {leak['manifest_sha256'][:16]}…", 'PASS'],
         ['source-row SHA256 disjointness', f"{comma(leak['source_row_hashes_checked'])} unique source rows", 'PASS'],
         ['normalized 64-char substring/n-gram exclusion', f"{leak['normalized_64char_substring_checked']} windows checked vs all manifest text", 'PASS'],
         ['normalized containment exclusion', f"{leak['normalized_containment_checked']} windows checked", 'PASS'],
         ['cal_bal manifest file SHA256', leak['cal_manifest_sha256'], '—'],
         ['cal_bal reuse', leak['cal_reused_from'], 'PASS']],
        'Step 1 — zero calibration leakage against MANIFEST.json (re-asserted)')
    lrows = []
    for r in ilay:
        rc = r['rate_counts']; L = r['layer']
        lrows.append([L, r['type'], f"{rc['2.0']}/{rc['2.5']}/{rc['3.0']}", r['units'],
                      comma(r['stored_bytes']), comma(r['mia_layer_bytes']), comma(r['cumulative_stored']),
                      comma(r['cumulative_mia']), comma(r['carry_after']),
                      pct(r['mean_rms_pct'], 3), pct(r['max_rms_pct'], 3), f(r['cal_hidden_sqnr_db'], 3),
                      pct(r['cal_hidden_rms_pct'], 3), f(blog[L]['wall_s'], 1), f(blog[L]['expert_core_s'], 1),
                      f(r['bit_error_max'], 1)])
    t_layers = md_table(
        ['L', 'type', '2.0/2.5/3.0', 'units', 'stored B', 'Mia12 budget B', 'cum stored B',
         'cum Mia B', 'carry B', 'mean RMS%', 'max RMS%', 'hidden SQNR dB', 'hidden RMS%',
         'wall s', 'expert core s', 'bit_err'],
        lrows, 'Step 1 — 40-layer v128 byte / bit-mix / RMS / hidden-SQNR / wall table (cal_bal_qwen4 800,000 tokens)')

    # ================= Step 2 full Mia-11 showdown =================
    evr = [r for r in ev128rows if r.get('kind') == 'model_run' and r.get('model') == 'welq_v128' and r.get('mode') == 'full']
    assert len(evr) == 1, len(evr)
    evr = evr[0]
    assert evr['overall']['assistant_tokens'] == 116007
    refmap = {r['model']: r for r in refs if r.get('ref_kind') == 'full_mia11'}
    assert {'qwen4_bf16', 'mia_exl3_12gb', 'welq_v121'} <= set(refmap), set(refmap)
    ref_t = refmap['qwen4_bf16']; ref_m2 = refmap['mia_exl3_12gb']; ref_v121 = refmap['welq_v121']
    ref_ctx = next((r for r in refs if r.get('model') == 'v121_engram_v2'), None)
    ref_m3 = next((r for r in refs if r.get('model') == 'mia_v3_12gb'), None)
    # v3 unmeasured row expected
    o = evr['overall']; ot = ref_t['overall']; o2v = ref_m2['overall']; ov121 = ref_v121['overall']
    kl_t = float(ot['kl_nats_per_token']); top_t = float(ot['top1_agreement_pct']); ppl_t = float(ot['quant_ppl'])
    kl128 = float(o['kl_nats_per_token']); top128 = float(o['top1_agreement_pct']); ppl128 = float(o['quant_ppl'])
    kl2 = float(o2v['kl_nats_per_token']); top2 = float(o2v['top1_agreement_pct']); ppl2 = float(o2v['quant_ppl'])
    kl121 = float(ov121['kl_nats_per_token']); top121 = float(ov121['top1_agreement_pct']); ppl121 = float(ov121['quant_ppl'])
    assert abs(kl2 - 0.08826650093166705) < 1e-12 and abs(kl121 - 0.084708) < 5e-6
    doms = [d['domain'] for d in evr['per_domain']]
    assert len(doms) == 11
    d128 = {d['domain']: d for d in evr['per_domain']}
    d2 = {d['domain']: d for d in ref_m2['per_domain']}
    d121 = {d['domain']: d for d in ref_v121['per_domain']}
    dt = {d['domain']: d for d in ref_t['per_domain']}
    wins2 = sum(1 for dm in doms if d128[dm]['kl_nats_per_token'] < d2[dm]['kl_nats_per_token'])
    wins121 = sum(1 for dm in doms if d128[dm]['kl_nats_per_token'] < d121[dm]['kl_nats_per_token'])
    t_overall = md_table(
        ['model', 'tokens', 'KL nats/tok', 'Top-1 agree', 'quant PPL', 'ΔPPL% vs teacher', 'note'],
        [['BF16 teacher', comma(ot['assistant_tokens']), f(kl_t, 6), pct(top_t, 3), f(ppl_t, 4), '—', 'reference'],
         ['Mia v2-12GB', comma(o2v['assistant_tokens']), f(kl2, 6), pct(top2, 3), f(ppl2, 4),
          sgn(100.0 * (ppl2 / ppl_t - 1.0), 3) + '%', 'baseline'],
         ['Mia v3-12GB', '—', 'unmeasured', 'unmeasured', 'unmeasured', '—',
          f"disk skip: {m3chk['disk_free_gib']} GiB free < 40 GiB; ceilings match v2-12GB"],
         ['v121', comma(ov121['assistant_tokens']), f(kl121, 6), pct(top121, 3), f(ppl121, 4),
          sgn(100.0 * (ppl121 / ppl_t - 1.0), 3) + '%', 'prior 12GB WELQ'],
         ['v128', comma(o['assistant_tokens']), f(kl128, 6), pct(top128, 3), f(ppl128, 4),
          sgn(100.0 * (ppl128 / ppl_t - 1.0), 3) + '%', 'Phase 6C']],
        'Step 2 — full Mia-11 116,007-token Overall showdown')
    if ref_ctx is not None:
        oc = ref_ctx['overall']
        t_overall += ('\nContext only: v121 + WELQ-Engram-v2 full Mia-11 KL ' + f(oc['kl_nats_per_token'], 6) +
                      ' / Top-1 ' + pct(oc['top1_agreement_pct'], 3) + ' / PPL ' + f(oc['quant_ppl'], 4) +
                      ' (source `' + ref_ctx['source_file'] + '`).\n')
    cmp_rows = []
    for name, base_kl, base_top, base_ppl, wins in [
            ('BF16 teacher', kl_t, top_t, ppl_t, 11 if kl128 < kl_t else 0),
            ('Mia v2-12GB', kl2, top2, ppl2, wins2),
            ('v121', kl121, top121, ppl121, wins121)]:
        cmp_rows.append([name, f(base_kl, 6), f(kl128, 6), sgn(kl128 - base_kl, 6),
                         sgn(100.0 * (kl128 / base_kl - 1.0), 3) + '%' if base_kl > 0 else '—',
                         pct(base_top, 3), pct(top128, 3), sgn(top128 - base_top, 3),
                         f(base_ppl, 4), f(ppl128, 4), sgn(100.0 * (ppl128 / base_ppl - 1.0), 3) + '%',
                         f'{wins}/11'])
    cmp_rows.append(['Mia v3-12GB', 'unmeasured', f(kl128, 6), '—', '—', 'unmeasured', pct(top128, 3), '—',
                     'unmeasured', f(ppl128, 4), '—', 'unmeasured'])
    t_cmp = md_table(
        ['baseline', 'base KL', 'v128 KL', 'ΔKL nats', 'ΔKL%', 'base Top1', 'v128 Top1', 'ΔTop1 pp',
         'base PPL', 'v128 PPL', 'ΔPPL%', 'domain KL wins'],
        cmp_rows, 'Step 2 — v128 exact ΔKL% / ΔTop-1 pp / PPL / domain wins vs teacher, Mia v2-12GB, v121 (Mia v3-12GB unmeasured disk skip)')
    dom_rows = []
    for dom in doms:
        a = d128[dom]; b2 = d2[dom]; b121 = d121[dom]; bt = dt[dom]
        dom_rows.append([dom, comma(a['assistant_tokens']), f(bt['quant_ppl'], 4),
                         f(b2['kl_nats_per_token'], 6), f(b121['kl_nats_per_token'], 6),
                         f(a['kl_nats_per_token'], 6),
                         pct(100.0 * (a['kl_nats_per_token'] / b2['kl_nats_per_token'] - 1.0), 2),
                         pct(100.0 * (a['kl_nats_per_token'] / b121['kl_nats_per_token'] - 1.0), 2),
                         'W' if a['kl_nats_per_token'] < b2['kl_nats_per_token'] else 'L',
                         'W' if a['kl_nats_per_token'] < b121['kl_nats_per_token'] else 'L',
                         pct(a['top1_agreement_pct'], 3),
                         sgn(a['top1_agreement_pct'] - b2['top1_agreement_pct'], 3),
                         sgn(a['top1_agreement_pct'] - b121['top1_agreement_pct'], 3)])
    dom_rows.append(['**Overall**', comma(116007), f(ppl_t, 4), f(kl2, 6), f(kl121, 6), f(kl128, 6),
                     pct(100.0 * (kl128 / kl2 - 1.0), 2), pct(100.0 * (kl128 / kl121 - 1.0), 2),
                     'W' if kl128 < kl2 else 'L', 'W' if kl128 < kl121 else 'L',
                     pct(top128, 3), sgn(top128 - top2, 3), sgn(top128 - top121, 3)])
    t_domain = md_table(
        ['domain', 'tokens', 'teacher PPL', 'Mia v2 KL', 'v121 KL', 'v128 KL', 'v128 ΔKL% vs v2',
         'v128 ΔKL% vs v121', 'vs v2', 'vs v121', 'v128 Top1', 'ΔTop1 pp vs v2', 'ΔTop1 pp vs v121'],
        dom_rows, 'Step 2 — 11-domain Mia-11 KL / Top-1 showdown')
    # quality gates
    lower_v2 = 100.0 * (kl2 - kl128) / kl2
    lower_v121 = 100.0 * (kl121 - kl128) / kl121
    gate_kl_target = bool(kl128 <= 0.0760)
    gate_kl_v2 = bool(kl128 < kl2 and lower_v2 >= 13.9)
    gate_kl_v121 = bool(kl128 < kl121)
    gate_top1 = bool(top128 >= 93.6)
    gate_dom2 = bool(wins2 >= 10)
    target_dom2 = bool(wins2 == 11)
    quality_pass = bool(gate_kl_target and gate_kl_v2 and gate_kl_v121 and gate_top1 and gate_dom2)
    t_quality = md_table(
        ['quality criterion', 'v128', 'baseline / target', 'status'],
        [['Overall KL nats/tok', f(kl128, 6), '<= 0.0760', 'PASS' if gate_kl_target else 'FAIL'],
         ['KL lower than Mia v2-12GB', pct(lower_v2, 3), '>= 13.9% lower (v2 0.088267)', 'PASS' if gate_kl_v2 else 'FAIL'],
         ['KL lower than v121', pct(lower_v121, 3), f"< 0.084708 (v121; v128 {f(kl128,6)})", 'PASS' if gate_kl_v121 else 'FAIL'],
         ['Overall Top-1 agreement', pct(top128, 3), '>= 93.6%', 'PASS' if gate_top1 else 'FAIL'],
         ['domain KL wins vs Mia v2-12GB', f'{wins2}/11', '>= 10/11 (target 11/11)',
          ('PASS' if gate_dom2 else 'FAIL') + (' (target 11/11 met)' if target_dom2 else ' (target 11/11 missed)')],
         ['domain KL wins vs Mia v3-12GB', 'unmeasured', '>= 10/11 if evaluated', 'N/A: disk skip (<40 GiB)'],
         ['domain KL wins vs v121', f'{wins121}/11', 'reported', '—'],
         ['Phase 6C quality gate (measurable)', '—', 'KL <=0.0760, beats v121+v2, Top1 >=93.6%, wins >=10/11 vs v2',
          'PASS' if quality_pass else 'FAIL']],
        'Step 2 — Mia-11 release quality gate (honest; Mia v3-12GB unmeasured per disk rule)')

    # ================= Step 2 engine =================
    ep = [r for r in epar if r.get('kind') == 'parity_v128_engine128']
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
          'exact-FP32-decoded v128'] for r in ep],
        'Step 2 — unchanged exp126 engine vs exact-FP32-decoded v128 reference parity (2 x 64 = 128/128 tokens)')
    eb = [r for r in ebench if r.get('kind') == 'step2_engine_bench128']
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
        b_rows, 'Step 2 — unchanged exp126 engine live single-graph v128 decode (128 generated tokens, heated)')
    epref_rows = [r for r in epref if r.get('kind') == 'step2_prefill_parity128']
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
    epb = [r for r in epref if r.get('kind') == 'step2_prefill_bench128']
    assert len(epb) == 2 and {int(r['ntok']) for r in epb} == {2048, 8192}
    for r in epb: assert r['chunk'] == 256
    t_epref_bench = md_table(
        ['chunk', 'tokens', 'time s', 'prefill tok/s', 'peak alloc GiB', 'peak reserved GiB', '>=1500 tok/s'],
        [[r['chunk'], r['ntok'], f(r['time_s'], 4), f(r['tok_s'], 2), f(r['peak_alloc_gib'], 3),
          f(r['peak_reserved_gib'], 3), 'PASS' if float(r['tok_s']) >= 1500.0 else 'FAIL']
         for r in sorted(epb, key=lambda x: x['ntok'])],
        'Step 2 — chunk=256 prefill throughput at 2K/8K')
    kfiles = [r for r in kaud if r.get('kind') == 'resource_file_summary128']
    kfuncs = [r for r in kaud if r.get('kind') == 'resource128']
    kglob = [r for r in kaud if r.get('kind') == 'resource_global_summary128']
    assert len(kglob) == 1 and kglob[0]['zero_spills_priv'] and len(kfiles) >= 2
    assert len(kfuncs) == sum(int(r['n_functions']) for r in kfiles) == int(kglob[0]['n_functions']) == 431
    for r in kfiles: assert r['compile_rc'] == 0 and r['zero_spills_priv']
    for r in kfuncs:
        assert r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv']
    t_kaud = md_table(
        ['HIP source', 'compiled functions', 'compile rc', 'private / VGPR spills / SGPR spills', 'SHA256'],
        [[r['file'], r['n_functions'], r['compile_rc'], '0 / 0 / 0', r['source_sha256'][:16]]
         for r in kfiles] + [['TOTAL', kglob[0]['n_functions'], 0, '0 / 0 / 0', '—']],
        'Step 2 — unchanged engine/kernel compile resource audit (0 priv / 0 spills)')
    # release gate summary
    s128 = float(eb_map[('bf16', 128)]['graph']['wall_tok_s'])
    s2048 = float(eb_map[('bf16', 2048)]['graph']['wall_tok_s'])
    s8192 = float(eb_map[('bf16', 8192)]['graph']['wall_tok_s'])
    s32k = float(eb_map[('fp8', 32768)]['graph']['wall_tok_s'])
    peak32 = max(float(eb_map[('fp8', 32768)]['peak_vram_gib']),
                 float(eb_map[('fp8', 32768)]['peak_reserved_gib']))
    min_pref = min(float(r['tok_s']) for r in epb)
    gve_ok = all(float(r['graph_vs_eager_logit_maxdiff']) == 0.0 for r in eb)
    eng_parity_ok = total_matches == 128 and all(float(r['cos_sim']) >= 0.99999 for r in ep)
    eng_pref_ok = pr['pass_cos'] and pr['pass_rel'] and pr['pass_greedy'] and min_pref >= 1500.0
    eng_speed_ok = bool(s128 >= 121.0 and s2048 >= 117.0 and s32k >= 115.0 and peak32 <= 13.0)
    eng_target_126 = bool(peak32 <= 12.6)
    eng_audit_ok = bool(kglob[0]['zero_spills_priv'])
    eng_un = next(r for r in prot if r.get('kind') == 'engine_unchanged128')
    struct_prot_ok = bool(ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass'] and
                          ig['bit_error_all_zero'] and ig['repack_equal_all'] and ig['sidecar_bytes'] == 0 and
                          leak['manifest_zero_leakage'] and kglob[0]['zero_spills_priv'] and
                          eng_un['unchanged_vs_4a5f6d0'])
    structural_ok = bool(struct_prot_ok and eng_parity_ok and gve_ok and eng_speed_ok and eng_pref_ok)
    release_pass = bool(structural_ok and quality_pass)
    t_release = md_table(
        ['release criterion', 'actual', 'requirement', 'status'],
        [['byte ceilings <= Mia12', f"excl {comma(ig['gpu_text_excl_lm_head_bytes'])} / incl {comma(ig['gpu_text_incl_lm_head_bytes'])} / Engram {comma(ig['engram_file_bytes'])} B",
          f"<= {comma(EXCL_CEIL)} / <= {comma(INCL_CEIL)} / <= {comma(ENG_CEIL)}",
          'PASS' if (ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass']) else 'FAIL'],
         ['integrity 40/40 / bit_error / repack / sidecar',
          f"40/40; bit_error {f(ig['bit_error_max'],1)}; repack {ig['repack_checks']} packed groups; sidecar {ig['sidecar_bytes']} B",
          f"40/40, 0.0, {expected_repack} groups (all packed tensors), 0",
          'PASS' if (ig['bit_error_all_zero'] and ig['repack_equal_all'] and ig['repack_checks'] == expected_repack and ig['sidecar_bytes'] == 0) else 'FAIL'],
         ['zero leakage cal_bal', f"448 windows vs 160 manifest convs; {leak['cal_reused_from']}",
          'all flags true', 'PASS' if leak['manifest_zero_leakage'] else 'FAIL'],
         ['0 spills / 0 priv', f"{kglob[0]['n_functions']} HIP functions", 'all 0 / 0 / 0',
          'PASS' if eng_audit_ok else 'FAIL'],
         ['exp126 engine unchanged', 'git diff vs 4a5f6d0 clean', 'zero edits',
          'PASS' if eng_un['unchanged_vs_4a5f6d0'] else 'FAIL'],
         ['exact-FP32 parity', f'{total_matches}/128 greedy; min step-0 cos {f(min(float(r["cos_sim"]) for r in ep),9)}',
          '128/128; cos >= 0.99999', 'PASS' if eng_parity_ok else 'FAIL'],
         ['graph-vs-eager max|diff|', f(max(float(r['graph_vs_eager_logit_maxdiff']) for r in eb), 1), '== 0.0',
          'PASS' if gve_ok else 'FAIL'],
         ['heated graph ctx128 bf16', f(s128, 2) + ' tok/s', '>= 121 tok/s', 'PASS' if s128 >= 121 else 'FAIL'],
         ['heated graph ctx2048 bf16', f(s2048, 2) + ' tok/s', '>= 117 tok/s', 'PASS' if s2048 >= 117 else 'FAIL'],
         ['heated graph ctx8192 bf16', f(s8192, 2) + ' tok/s', 'reported', 'PASS' if s8192 > 0 else 'FAIL'],
         ['heated graph ctx32768 fp8', f(s32k, 2) + f' tok/s; peak {f(peak32,3)} GiB',
          '>= 115 tok/s; release <= 13.0 GiB (Step 2 target <= 12.6 GiB)',
          'PASS' if (s32k >= 115 and peak32 <= 13.0) else 'FAIL'],
         ['prefill chunk=256 2K/8K', f(min_pref, 1) + ' tok/s min', '>= 1,500 tok/s',
          'PASS' if min_pref >= 1500 else 'FAIL'],
         ['prefill vs decode parity chunk=256', f"cos {f(pr['cos'],9)}; greedy {pr['greedy_match']}/32", 'pass',
          'PASS' if (pr['pass_cos'] and pr['pass_rel'] and pr['pass_greedy']) else 'FAIL'],
         ['quality Overall KL', f(kl128, 6), '<= 0.0760', 'PASS' if gate_kl_target else 'FAIL'],
         ['quality KL vs Mia v2-12GB', pct(lower_v2, 3) + ' lower', '>= 13.9% lower',
          'PASS' if gate_kl_v2 else 'FAIL'],
         ['quality KL vs v121', pct(lower_v121, 3) + ' lower', '< 0.084708', 'PASS' if gate_kl_v121 else 'FAIL'],
         ['quality Top-1 agreement', pct(top128, 3), '>= 93.6%', 'PASS' if gate_top1 else 'FAIL'],
         ['quality domain KL wins vs v2', f'{wins2}/11', '>= 10/11 (target 11/11)',
          'PASS' if gate_dom2 else 'FAIL'],
         ['quality vs Mia v3-12GB', 'unmeasured (disk rule <40 GiB)', 'compare if evaluated', 'N/A'],
         ['OVERALL PHASE 6C RELEASE GATE', '—', 'all structural + engine + measurable quality gates',
          'PASS' if release_pass else 'FAIL']],
        'Step 2 — Phase 6C release gate summary (honest; Mia v3-12GB unmeasured per disk rule)')

    # ================= Render README =================
    out = []; A = out.append
    verdict = 'ALL-GREEN PASS' if release_pass else 'HONEST FAIL (see gate table)'
    A('# exp_opt128 — Phase 6C: 12GB backport of cal_bal_qwen4 fairness + 32-step TB_circ + WELQ-Engram-v2 (v128), full Mia-11 showdown and unchanged-engine validation')
    A('')
    A(f"**Status (honest):** v128 full 116,007-token Mia-11 KL **{f(kl128,6)}**, Top-1 **{pct(top128,3)}**, "
      f"PPL **{f(ppl128,4)}**; vs Mia v2-12GB {f(kl2,6)}/{pct(top2,3)}/{f(ppl2,4)} (KL lower by **{f(lower_v2,3)}%**, "
      f"ΔTop-1 {sgn(top128-top2,3)} pp, domain KL wins **{wins2}/11**) and vs v121 {f(kl121,6)}/{pct(top121,3)}/{f(ppl121,4)} "
      f"(KL lower by **{f(lower_v121,3)}%**, ΔTop-1 {sgn(top128-top121,3)} pp, domain KL wins **{wins121}/11**). "
      f"Mia v3-12GB was **not evaluated**: per the explicit Step 0.1 rule, download requires >= 40 GiB free disk and only "
      f"**{f(m3chk['disk_free_gib'],3)} GiB** was free; v3-12GB ceilings were verified byte-identical to v2-12GB. "
      f"L25 12GB hard lock: **{lock['winner']}** ({lock['gamma_tag']}, 2.0/2.5/3.0 = {EXPECT_COUNTS[lock['winner']]['2.0']}/{EXPECT_COUNTS[lock['winner']]['2.5']}/{EXPECT_COUNTS[lock['winner']]['3.0']} at L25) "
      f"at J_bal **{f(lock['J_bal'],6)}** vs v121 L25 {f(lock['v121_L25_J_bal_ref'],6)} and Mia v2-12GB L25 {f(lock['Mia_v2_12GB_L25_J_bal_ref'],6)}, "
      f"max RMS {pct(lock['max_rms_pct'],2)}, work {f(lock['work_s'],2)} s/layer, bit_error 0.0, exact {comma(lock['stored_bytes'])} B. "
      f"Integrity: 40/40 layers, `bit_error_max={f(ig['bit_error_max'],1)}`, {comma(ig['repack_checks'])} repack checks, sidecar 0, "
      f"GPU text excl lm_head {comma(ig['gpu_text_excl_lm_head_bytes'])} B <= {comma(EXCL_CEIL)}, incl {comma(ig['gpu_text_incl_lm_head_bytes'])} B <= {comma(INCL_CEIL)}, "
      f"Engram {comma(ig['engram_file_bytes'])} B <= {comma(ENG_CEIL)}, zero leakage. "
      f"Unchanged exp126 engine: **{total_matches}/128** exact-FP32 greedy parity, step-0 cos {f(min(float(r['cos_sim']) for r in ep),9)}, "
      f"graph-vs-eager maxdiff {f(max(float(r['graph_vs_eager_logit_maxdiff']) for r in eb),1)}, heated graph "
      f"**{f(s128,2)} / {f(s2048,2)} / {f(s8192,2)} tok/s** @ctx128/2048/8192 bf16 and **{f(s32k,2)} tok/s** @ctx32768 fp8 "
      f"(peak {f(peak32,3)} GiB; target <=12.6 GiB {'PASS' if eng_target_126 else 'FAIL'}), chunk=256 prefill "
      f"**{f(min_pref,1)} tok/s min** at 2K/8K, {kglob[0]['n_functions']} HIP functions 0 priv/spills. "
      f"**Overall release verdict: {verdict}.**")
    A('')
    A('## Step 0 — Mia v3-12GB disk check, L25 12GB fairness bake-off and hard lock')
    A('')
    A(t_v3)
    A(t_v2ref)
    A(t_l25_prep)
    A(t_l25_quant)
    A(t_l25_bake)
    A(t_l25_lock)
    A('## Step 1 — 40-layer v128 build, byte ceilings, integrity and zero leakage')
    A('')
    A(t_bytes)
    A(t_glob)
    A(t_leak)
    A(t_layers)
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
    A(f"- All Markdown tables above are generated programmatically by `exp_opt/exp_opt128/scripts/make_tables128.py` from "
      f"`exp_opt/exp_opt128/results/*.jsonl` only, with exact Markdown cell-parity parsing and assertions on `bit_error == 0.0`, "
      f"exact byte budgets `<= Mia 12GB`, zero calibration leakage, 0 spills/priv and protected MD5/snapshots/engine-unchanged.")
    A(f"- Honest baseline limitation: Mia v3-12GB was not downloaded or scored because free disk was {f(m3chk['disk_free_gib'],3)} GiB "
      f"(< 40 GiB threshold); no local copy existed. Its metadata ceilings match Mia v2-12GB, and the release comparison is "
      f"cleanly against the measured Mia v2-12GB full-eval baseline (KL {f(kl2,6)} / Top-1 {pct(top2,3)}). v3-12GB live speed and "
      f"KL remain unmeasured.")
    A(f"- Step 0.1 disk free at check: {comma(m3chk['disk_free_bytes'])} B; threshold {comma(m3chk['threshold_bytes'])} B.")
    A(f"- `cal_bal_qwen4` was reused from exp127 with SHA256 re-assertion against `MANIFEST.json`; model weights were quantized "
      f"on the 800,000-token equal 4-bucket calibration set with min-max fairness and `H_seq = 0.80 H_q + 0.20 H_t`.")
    A(f"- Repack count is structural: 410 packed-group checks = 250 spine WELQ tensors + 160 expert groups "
      f"(40 layers x 2 directions x 2 rate classes: 2.0 and 2.5 bpw; no 3.0-bpw group exists in C3). "
      f"exp127's 490 included 80 extra 3.0-bpw group checks; every packed tensor in v128 is repacked and equal.")
    A(f"- Honest gate outcome: quality release gate **{'PASS' if quality_pass else 'FAIL'}**; engine/structural gates "
      f"**{'PASS' if (struct_prot_ok and eng_parity_ok and gve_ok and eng_speed_ok and eng_pref_ok) else 'FAIL'}**; "
      f"Phase 6C overall release verdict **{verdict}**. See the release gate table for exact numeric margins.")
    A(f"- Protected assets unchanged: v113 MD5 `{V113_MD5}`, v95 MD5 `{V95_MD5}`; v127/v125/v121/v118/v123 snapshots "
      f"unchanged; `welq/engine/qwen4_engine.py` and engine kernels byte-identical to exp126 commit `4a5f6d0` (zero edits).")
    A('- Repro scripts: `step0_mia_v3_12gb128.py`, `step0_l25_prep128.py`, `step0_eval_l25_128.py`, `step0_lock128.py`, '
      '`build_layers128.py`, `finalize_ckpt128.py`, `eval_packed_v128.py`, `step2_engine_parity128.py`, '
      '`step2_engine_bench128.py`, `step2_prefill128.py`, `audit_kernels128.py`, `protected_md5_128.py`, '
      '`collect_refs128.py`, `make_tables128.py`, plus shared `common128.py`, `stream128.py`, `decode_v2_128.py`.')
    A('')
    txt = '\n'.join(out)
    (EXP / 'README.md').write_text(txt)
    print('WROTE', EXP / 'README.md', 'bytes', len(txt), 'lines', txt.count('\n') + 1)
    print('GATES quality_pass=', quality_pass, 'structural_ok=', structural_ok,
          'engine_parity_ok=', eng_parity_ok, 'engine_speed_ok=', eng_speed_ok,
          'release_pass=', release_pass)


if __name__ == '__main__':
    main()
