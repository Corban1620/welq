"""exp121: generate ALL exp_opt/exp_opt121/README.md Markdown tables programmatically from
exp_opt/exp_opt121/results/*.jsonl ONLY, with hard assertions on cell parity, bit_error==0,
exact byte budgets <= Mia 12GB ceilings, zero leakage, protected MD5s/snapshot,
kernel parity/spills, and exact 160-conv/116,007-token 11-domain parity."""
from __future__ import annotations
import sys, json, math, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt121'; RES = EXP / 'results'
MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
MIA_EXCL = 10896089104; MIA_INCL = 11278009364; MIA_ENGRAM = 10560240920; MIA_LM = 381920260
DOMAINS = ['Tools (Parallel)', 'Tools (Single)', 'Code Generation', 'Mathematics', 'Code Editing',
           'Tools (Multi-Step)', 'General Chat', 'Tools (No-Call)', 'Multi-Turn Chat',
           'Agentic Coding', 'Short Chat']

def load(name):
    p = RES / name
    assert p.exists(), p
    return [json.loads(l) for l in open(p) if l.strip()]

def md_table(headers, rows, title=None):
    rows = [[str(c) for c in r] for r in rows]
    headers = [str(h) for h in headers]
    def esc(c): return c.replace('|', '\\|')
    lines = []
    if title: lines.append(f'### {title}'); lines.append('')
    lines.append('| ' + ' | '.join(esc(h) for h in headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    for r in rows: lines.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    lines.append('')
    txt = '\n'.join(lines)
    parsed = [l for l in txt.splitlines() if l.startswith('| ')]
    assert len(parsed) == len(rows) + 2, (title, len(parsed), len(rows))
    assert [c.strip().replace('\\|', '|') for c in parsed[0].strip('|').split(' | ')] == headers
    for i, r in enumerate(rows):
        cs = [c.strip().replace('\\|', '|') for c in parsed[i + 2].strip('|').split(' | ')]
        assert cs == r, (i, cs, r)
    return txt

def f(x, d=6): return f'{float(x):,.{d}f}'
def p(x, d=2): return f'{float(x):.{d}f}'
def sgn(x, d=6): return f'{float(x):+.{d}f}'

def main():
    msha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    # ---------------- Step 0 ----------------
    gate = load('step0_gate121.jsonl')[0]
    topst = load('step0_top32_stats121.jsonl')
    q0 = load('step0_quant121.jsonl')
    # gate math assertions
    assert gate['winner'] in ('R1','R1b','R1c') and gate['eligible']
    for tag in ('R1','R1b','R1c'):
        r = gate['rows'][tag]
        assert abs(r['J_proxy'] - (0.91*r['smoke_kl'] + 0.09*r['agentic_kl'])) < 1e-12, tag
        assert r['agentic_kl'] > 0 and r['smoke_kl'] > 0
        q = r['quant']; assert q['bit_error_max'] == 0.0 and int(q['expert_bytes']) == 209717248
        assert int(q['stored_bytes']) == 246449560 and int(q['n_2_0']) + int(q['n_2_5']) + int(q['n_3_0']) == 256
        assert int(q['n_2_5']) + 2*int(q['n_3_0']) == 28
    assert abs(gate['v118_J_proxy'] - (0.91*gate['v118_smoke_kl'] + 0.09*gate['v118_agentic_kl'])) < 1e-12
    assert gate['rows'][gate['winner']]['J_proxy'] < gate['v118_J_proxy']
    assert gate['rows'][gate['winner']]['agentic_kl'] < gate['v118_agentic_kl']
    assert abs(gate['winner_n_prior'] - (2048.0 if gate['winner'] == 'R1' else 1024.0)) < 1e-6
    # top32 stats assertions
    cands = ('v118','R1','R2','Mia')
    for c in cands:
        dirs = [r for r in topst if r.get('candidate') == c and not r.get('summary_only')]
        sums = [r for r in topst if r.get('candidate') == c and r.get('summary_only')]
        assert len(dirs) == 2 and {r['direction'] for r in dirs} == {'gateup','down'} and len(sums) == 1, c
        assert len(sums[0]['top32']) == 32 and len(set(sums[0]['top32'])) == 32
        assert dirs[0]['ids'] == sums[0]['top32'] and all(r['mean_rms_pct'] > 0 for r in dirs)
        if c == 'Mia':
            assert sums[0]['n_2_0'] is None
        else:
            assert sums[0]['n_2_0'] + sums[0]['n_2_5'] + sums[0]['n_3_0'] == 32
    # ---------------- Step 1 ----------------
    build = load('step1_build121.jsonl')
    integ = load('step1_integrity121.jsonl')
    ilayers = [r for r in integ if r.get('kind') == 'integrity_layer121']
    ig = [r for r in integ if r.get('kind') == 'integrity_global121'][0]
    leak = load('step1_leakage121.jsonl')[0]
    prot = load('protected_md5_121.jsonl')
    parity = load('step1_kernel_parity121.jsonl')
    audit = load('step1_kernel_audit121.jsonl')
    assert len(build) == 10 and [r['layer'] for r in build] == list(range(20,30))
    assert all(r['bit_error'] == 0.0 and r['bit_error_max'] == 0.0 for r in build)
    assert all(r['bit_error_max'] == 0.0 for r in q0)
    assert {r['candidate'].split('_')[0] for r in q0} == {'R1b','R1c'}
    assert all(int(r['n_2_5']) + 2*int(r['n_3_0']) == 28 for r in q0)
    bonus_layers = sorted(r['layer'] for r in build if r['bonus_units'] > 0)
    assert bonus_layers == [22,25,27,28,29], bonus_layers
    assert all(r['extra_vs_v118'] == r['bonus_units'] * 196608 for r in build)
    assert sum(r['extra_vs_v118'] for r in build) == 10*196608 == 1966080
    assert all(r['n_2_0'] + r['n_2_5'] + r['n_3_0'] == 256 for r in build)
    assert len(ilayers) == 40 and ig['layers_present'] == 40 and ig['layers_expected'] == 40
    assert ig['bit_error_all_zero'] and ig['bit_error_max'] == 0.0 and ig['repack_equal_all']
    assert ig['sidecar_bytes'] == 0
    assert ig['gpu_text_excl_lm_head_bytes'] <= MIA_EXCL and ig['gpu_text_excl_pass']
    assert ig['gpu_text_incl_lm_head_bytes'] <= MIA_INCL and ig['gpu_text_incl_pass']
    assert ig['engram_file_bytes'] + ig['engram_lut_bytes'] <= MIA_ENGRAM and ig['engram_pass']
    assert ig['lm_head_bytes'] <= MIA_LM and ig['lm_head_pass']
    assert ig['l20_29_extra_bytes'] == 1966080 <= ig['l20_29_slack_budget'] == 1978384
    assert ig['l20_29_pass'] and ig['layer_final_slack'] == 12304
    assert ig['gpu_text_excl_lm_head_bytes'] == MIA_EXCL - 12304
    assert all(r['bit_error_max'] == 0.0 and r['repack_equal'] and r['coverage_ok'] for r in ilayers)
    assert leak['manifest_sha256'] == msha and leak['manifest_zero_leakage']
    assert leak['prompt_hash_disjoint'] and leak['row_hash_disjoint']
    assert leak['normalized_substring_checked'] and leak['word8_shingle_disjoint']
    assert leak['total_tokens'] == 1047890 and leak['n_windows'] == 512
    pm = {r.get('tag'): r for r in prot if r.get('kind') == 'protected_md5_121'}
    assert pm['v113']['unchanged'] and pm['v113']['md5'] == '92dadb945c5f714ed405a3332179406d'
    assert pm['v95']['unchanged'] and pm['v95']['md5'] == 'd61571d4b6bd044944ffb57624b7d65d'
    snap = [r for r in prot if r.get('kind') == 'protected_v118_snapshot_121'][0]
    assert snap['unchanged']
    psum = [r for r in parity if r.get('kind') == 'kernel_parity_summary121'][0]
    dense_par = [r for r in parity if r.get('kind') == 'kernel_dense_parity121']
    moe_par = [r for r in parity if r.get('kind') == 'kernel_moe_parity121']
    assert psum['dense_all_ok'] and psum['moe_all_ok'] and psum['spills_priv_ok']
    assert set(psum['layers']) == {25,29} and len(dense_par) > 0
    assert {r['layer'] for r in moe_par} == {25,29}
    assert all(r['parity_ok'] and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5 for r in dense_par + moe_par)
    aud_rows = [r for r in audit if r.get('kind') == 'resource121']
    aud_sum = [r for r in audit if r.get('kind') == 'resource_summary121']
    aud_glob = [r for r in audit if r.get('kind') == 'resource_global_summary121'][0]
    assert aud_glob['zero_spills_priv'] and len(aud_rows) > 0
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in aud_rows)
    assert len(aud_rows) == sum(r['n_functions'] for r in aud_sum)
    # ---------------- Step 2 ----------------
    refs = load('refs121.jsonl')
    bysrc = {}
    for r in refs:
        src = r.get('ref_source', '')
        bysrc.setdefault(src, []).append(r)
    def ref(src):
        for k, v in bysrc.items():
            if k.endswith(src): return v
        raise KeyError(src)
    teacher = ref('step2_teacher_full118.jsonl')[0]
    mia = ref('step2_mia_full118.jsonl')[0]
    v118 = ref('step2_welq_full118.jsonl')[0]
    v121 = [r for r in load('step2_welq_full121.jsonl') if r.get('mode') == 'full'][0]
    for name, rec in [('teacher',teacher),('mia',mia),('v118',v118),('v121',v121)]:
        assert rec['manifest_sha256'] == msha, (name, rec.get('manifest_sha256'))
        assert rec['overall']['assistant_tokens'] == 116007, (name, rec['overall'])
        assert len(rec['per_domain']) == 11 and [d['domain'] for d in rec['per_domain']] == DOMAINS
        assert sum(d['assistant_tokens'] for d in rec['per_domain']) == 116007
    # ---------------- tables ----------------
    tables = []
    # Table 1 top-32 diagnostic
    rows = []
    for c in cands:
        dirs = {r['direction']: r for r in topst if r.get('candidate') == c and not r.get('summary_only')}
        sm = [r for r in topst if r.get('candidate') == c and r.get('summary_only')][0]
        gu = dirs['gateup']; dn = dirs['down']
        nr = '—' if c == 'Mia' else p(gu.get('n_prior'), 0)
        mix = '—' if sm['n_2_0'] is None else f"{sm['n_2_0']}/{sm['n_2_5']}/{sm['n_3_0']}"
        rows.append([c, nr, p(gu['mean_rms_pct'], 3), p(dn['mean_rms_pct'], 3),
                     p((gu['mean_rms_pct']+dn['mean_rms_pct'])/2, 3),
                     f"{gu['mean_norm_ratio']:.5f}", f"{dn['mean_norm_ratio']:.5f}",
                     f"{(gu['mean_norm_ratio']+dn['mean_norm_ratio'])/2:.5f}", mix])
    tables.append(md_table(['candidate', 'n_prior', 'mean RMS gateup %', 'mean RMS down %',
                            'mean RMS combined %', 'norm ratio gateup', 'norm ratio down',
                            'norm ratio combined', 'top-32 n2.0/2.5/3.0'], rows,
                           'Step 0.1 — L25 top-32 Agentic-routed experts: v118 / R1 / R2 / Mia weight RMS% and H-weighted output norm ratio'))
    rows = []
    rows.append(['v118 control', '—', 'reference', p(gate['v118_agentic_kl'], 6), '0.000000',
                 p(gate['v118_smoke_kl'], 6), '0.000000', p(gate['v118_J_proxy'], 6), '0.000000',
                 '—', '—'])
    for tag in ('R1','R1b','R1c'):
        r = gate['rows'][tag]
        nm = tag + (' (winner)' if tag == gate['winner'] else '')
        rows.append([nm, p(r['n_prior'], 0), r['alloc'], p(r['agentic_kl'], 6), sgn(r['d_agentic_vs_v118']),
                     p(r['smoke_kl'], 6), sgn(r['d_smoke_vs_v118']), p(r['J_proxy'], 6), sgn(r['d_J_vs_v118']),
                     f"{r['n_2_0']}/{r['n_2_5']}/{r['n_3_0']}", f(r['quant']['bit_error_max'], 1)])
    tables.append(md_table(['candidate', 'n_prior', 'allocation', 'Agentic KL', 'ΔAgentic vs v118',
                            'Smoke KL', 'ΔSmoke vs v118', 'J_proxy (0.91S+0.09A)', 'ΔJ vs v118',
                            'L25 n2.0/2.5/3.0', 'bit_error'], rows,
                           'Step 0.2 — L25 refinement J_proxy selection (R1 / R1b / R1c)'))
    # Table 2 build layers
    rows = []
    for r in build:
        rows.append([r['layer'], r['type'], ('yes (+2)' if r['in_top5'] else 'no'),
                     f"{r['n_2_0']}/{r['n_2_5']}/{r['n_3_0']}", f"{r['expert_bytes']:,}",
                     f"{r['stored_bytes']:,}", f"{r['extra_vs_v118']:,}",
                     p(r['mean_rms_pct'], 2), p(r['max_rms_pct'], 2),
                     f"{r['hq_ht_gu_rel_rms']:.5f}/{r['hq_ht_dn_rel_rms']:.5f}",
                     f(r['bit_error'], 1), f(r['expert_core_s'], 1), f(r['wall_s'], 1)])
    rows.append(['SUM', '—', '5 layers', '—', f"{sum(r['expert_bytes'] for r in build):,}",
                 f"{sum(r['stored_bytes'] for r in build):,}", f"{sum(r['extra_vs_v118'] for r in build):,}",
                 '—', '—', '—', '0.0', f"{sum(r['expert_core_s'] for r in build):,}",
                 f"{sum(r['wall_s'] for r in build):,}"])
    tables.append(md_table(['layer', 'type', 'top-5 bonus', 'n2.0/2.5/3.0', 'expert bytes', 'stored bytes',
                            'extra vs v118 B', 'mean RMS %', 'max RMS %', 'Hq/Ht rel gu/dn',
                            'bit_error', 'expert core s', 'layer wall s'], rows,
                           'Step 1 — L20–L29 sequential V2-Col256 requantization per-layer bytes, bit-mix, RMS and wall-clock'))
    # Table 3 integrity bytes
    rows = [
        ['layers present', f"{ig['layers_present']}/40", '40/40', 'PASS' if ig['layers_present'] == 40 else 'FAIL'],
        ['bit_error_max all tensors', f(ig['bit_error_max'], 1), '0.0', 'PASS' if ig['bit_error_all_zero'] else 'FAIL'],
        ['word repack exact checks', f"{ig['repack_checks']} / {ig['tensors_checked']} tensors", 'all exact', 'PASS' if ig['repack_equal_all'] else 'FAIL'],
        ['forbidden sidecar bytes', f"{ig['sidecar_bytes']}", '0', 'PASS' if ig['sidecar_bytes'] == 0 else 'FAIL'],
        ['GPU text excl. lm_head bytes', f"{ig['gpu_text_excl_lm_head_bytes']:,} ({ig['gpu_text_excl_lm_head_gib']:.3f} GiB)", f"<= {MIA_EXCL:,}", 'PASS' if ig['gpu_text_excl_pass'] else 'FAIL'],
        ['GPU text incl. lm_head bytes', f"{ig['gpu_text_incl_lm_head_bytes']:,} ({ig['gpu_text_incl_lm_head_gib']:.3f} GiB)", f"<= {MIA_INCL:,}", 'PASS' if ig['gpu_text_incl_pass'] else 'FAIL'],
        ['Engram file + LUT bytes', f"{ig['engram_file_bytes'] + ig['engram_lut_bytes']:,}", f"<= {MIA_ENGRAM:,}", 'PASS' if ig['engram_pass'] else 'FAIL'],
        ['lm_head INT6 bytes', f"{ig['lm_head_bytes']:,}", f"<= {MIA_LM:,}", 'PASS' if ig['lm_head_pass'] else 'FAIL'],
        ['L20–L29 v118 stored bytes', f"{ig['l20_29_v118_stored_bytes']:,}", '—', '—'],
        ['L20–L29 v121 stored bytes', f"{ig['l20_29_new_stored_bytes']:,}", f"<= {ig['l20_29_v118_stored_bytes'] + ig['l20_29_slack_budget']:,}", 'PASS' if ig['l20_29_pass'] else 'FAIL'],
        ['L20–L29 extra bytes (10 units)', f"{ig['l20_29_extra_bytes']:,}", f"<= {ig['l20_29_slack_budget']:,}", 'PASS' if ig['l20_29_extra_bytes'] <= ig['l20_29_slack_budget'] else 'FAIL'],
        ['layer stored cumulative / Mia budgets', f"{ig['layer_stored_bytes']:,} / {ig['layer_budget_sum']:,}", f"slack {ig['layer_final_slack']:,} B", 'PASS' if ig['layer_final_slack'] >= 0 else 'FAIL'],
        ['total checkpoint file bytes', f"{ig['total_file_bytes_all']:,} ({ig['total_file_gib_all']:.3f} GiB)", '—', '—'],
        ['cal_long zero leakage', f"manifest {leak['manifest_sha256'][:12]}…; all 4 flags true", 'MANIFEST.json', 'PASS' if leak['manifest_zero_leakage'] else 'FAIL'],
        ['protected v113 MD5', pm['v113']['md5'], pm['v113']['expected_md5'], 'PASS' if pm['v113']['unchanged'] else 'FAIL'],
        ['protected v95 MD5', pm['v95']['md5'], pm['v95']['expected_md5'], 'PASS' if pm['v95']['unchanged'] else 'FAIL'],
        ['protected v118 snapshot', f"{snap['n_files']} files unchanged", 'exp119 snapshot', 'PASS' if snap['unchanged'] else 'FAIL'],
    ]
    tables.append(md_table(['integrity / budget check', 'measured (from results JSONL)', 'ceiling / expected', 'status'], rows,
                           'Step 1 — strict 40/40 disk-reload integrity, exact bytes and protected assets'))
    # Table 4 parity/audit compact
    rows = []
    for r in moe_par:
        rows.append([r['layer'], p(r['rate'], 1), r['n_experts_group'], f"{r['k']}/{r['L']}/{r['n_lut']}",
                     f(r['cos'], 9), f"{r['rel_L2']:.2e}", f"{r['maxdiff']:.2e}", str(r['parity_ok']).lower()])
    dmin = min(r['cos'] for r in dense_par); dmaxrel = max(r['rel_L2'] for r in dense_par)
    rows.append(['dense WELQ (L25+L29)', '—', len(dense_par), '—', f(dmin, 9), f"{dmaxrel:.2e}", '—', 'true'])
    for r in aud_sum:
        rows.append(['HIP audit ' + r['label'], '—', r['n_functions'], f"logn{r['logn']}", '—', '—', '—',
                     str(r['zero_spills_priv']).lower()])
    tables.append(md_table(['layer / target', 'rate bpw', 'experts/functions', 'k/L/n_lut', 'cos', 'rel_L2',
                            'maxdiff', 'parity/zero-spill'], rows,
                           'Step 1 — native gemv_col256.hip parity spot-check on reloaded L25 & L29 and zero-spill audit'))
    # Table 5 Step2 per domain
    t_by = {d['domain']: d for d in teacher['per_domain']}
    m_by = {d['domain']: d for d in mia['per_domain']}
    v18_by = {d['domain']: d for d in v118['per_domain']}
    v21_by = {d['domain']: d for d in v121['per_domain']}
    rows = []
    wins = 0
    for dom in DOMAINS:
        t = t_by[dom]; m = m_by[dom]; a = v18_by[dom]; b = v21_by[dom]
        red = 100.0 * (1.0 - b['kl_nats_per_token'] / m['kl_nats_per_token'])
        win = b['kl_nats_per_token'] < m['kl_nats_per_token']
        wins += int(win)
        rows.append([dom, b['assistant_tokens'], f(t['bf16_ppl'], 4), f(m['quant_ppl'], 4), f(a['quant_ppl'], 4),
                     f(b['quant_ppl'], 4), f(m['kl_nats_per_token'], 6), f(a['kl_nats_per_token'], 6),
                     f(b['kl_nats_per_token'], 6), sgn(b['kl_nats_per_token'] - a['kl_nats_per_token']),
                     f"{red:+.2f}", p(m['top1_agreement_pct'], 3), p(a['top1_agreement_pct'], 3),
                     p(b['top1_agreement_pct'], 3), sgn(b['top1_agreement_pct'] - m['top1_agreement_pct'], 3),
                     'yes' if win else 'no'])
    tov = teacher['overall']; mov = mia['overall']; aov = v118['overall']; bov = v121['overall']
    tot_red = 100.0 * (1.0 - bov['kl_nats_per_token'] / mov['kl_nats_per_token'])
    rows.append(['OVERALL', bov['assistant_tokens'], f(tov['bf16_ppl'], 4), f(mov['quant_ppl'], 4),
                 f(aov['quant_ppl'], 4), f(bov['quant_ppl'], 4), f(mov['kl_nats_per_token'], 6),
                 f(aov['kl_nats_per_token'], 6), f(bov['kl_nats_per_token'], 6),
                 sgn(bov['kl_nats_per_token'] - aov['kl_nats_per_token']), f"{tot_red:+.2f}",
                 p(mov['top1_agreement_pct'], 3), p(aov['top1_agreement_pct'], 3),
                 p(bov['top1_agreement_pct'], 3), sgn(bov['top1_agreement_pct'] - mov['top1_agreement_pct'], 3),
                 f"{wins}/11"])
    tables.append(md_table(['domain', 'tokens', 'BF16 PPL', 'Mia PPL', 'v118 PPL', 'v121 PPL',
                            'Mia KL', 'v118 KL', 'v121 KL', 'v121−v118 ΔKL', 'v121 vs Mia ΔKL % (red.)',
                            'Mia Top-1 %', 'v118 Top-1 %', 'v121 Top-1 %', 'ΔTop-1 pp vs Mia', 'v121 KL win'], rows,
                           'Step 2 — full 11-domain 160-conversation / 116,007-token Mia-11 head-to-head (BF16 vs Mia EXL3-v2-12GB vs v118 vs v121)'))
    # Table 6 overall summary + gates
    agentic_v118 = v18_by['Agentic Coding']['kl_nats_per_token']
    kl_pass_118 = bov['kl_nats_per_token'] < aov['kl_nats_per_token']
    kl_pass_mia = bov['kl_nats_per_token'] < mov['kl_nats_per_token']
    target_kl = bov['kl_nats_per_token'] <= 0.0847
    top1_pass = bov['top1_agreement_pct'] >= 93.2
    wins_pass = wins >= 9
    red4 = tot_red >= 4.0
    agentic_cut = v21_by['Agentic Coding']['kl_nats_per_token'] < agentic_v118
    rows = [
        ['v121 Overall KL < v118 Overall KL', f"{f(bov['kl_nats_per_token'],6)} < {f(aov['kl_nats_per_token'],6)}", 'PASS' if kl_pass_118 else 'FAIL'],
        ['v121 Overall KL < Mia EXL3-v2-12GB', f"{f(bov['kl_nats_per_token'],6)} < {f(mov['kl_nats_per_token'],6)}", 'PASS' if kl_pass_mia else 'FAIL'],
        ['v121 Overall KL <= 0.0847 target', f"{f(bov['kl_nats_per_token'],6)}", 'PASS' if target_kl else 'FAIL'],
        ['Overall KL reduction vs Mia >= 4%', f"{tot_red:+.2f}%", 'PASS' if red4 else 'FAIL'],
        ['Overall Top-1 >= 93.2%', p(bov['top1_agreement_pct'], 3) + '%', 'PASS' if top1_pass else 'FAIL'],
        ['domain KL wins vs Mia >= 9/11', f"{wins}/11", 'PASS' if wins_pass else 'FAIL'],
        ['Agentic Coding KL below v118', f"{f(v21_by['Agentic Coding']['kl_nats_per_token'],6)} < {f(agentic_v118,6)}", 'PASS' if agentic_cut else 'FAIL'],
        ['40/40 bit_error 0, zero sidecar, bytes <= Mia 12GB', f"40/40 / 0 / excl {ig['gpu_text_excl_lm_head_bytes']:,} B", 'PASS' if (ig['bit_error_all_zero'] and ig['sidecar_bytes']==0 and ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass']) else 'FAIL'],
    ]
    tables.append(md_table(['Phase 4H gate / check', 'v121 measured', 'status'], rows,
                           'Phase 4H — integrity/bytes and quality gate verdict (honest)'))
    # ---------------- README assembly ----------------
    build_sum = dict(wall=sum(r['wall_s'] for r in build), core=sum(r['expert_core_s'] for r in build),
                     mean_rms=sum(r['mean_rms_pct'] for r in build)/10.0)
    winner = gate['winner']; wr = gate['rows'][winner]
    q2_pass = all(x[2] == 'PASS' for x in rows[:7])
    lines = []
    lines.append('# exp_opt121 — Phase 4H: L20–L29 cal_long V2-Col256 requantization (v121) — quality-only checkpoint')
    lines.append('')
    lines.append(f'**Status (honest):** Step 0 J_proxy selection winner **{winner}** (n_prior={int(wr["n_prior"])}, '
                 f'alloc={wr["alloc"]}, J_proxy {f(wr["J_proxy"],6)} vs v118 {f(gate["v118_J_proxy"],6)}, '
                 f'Agentic {f(wr["agentic_kl"],6)} vs v118 {f(gate["v118_agentic_kl"],6)}). '
                 f'Step 1 v121 integrity/byte/kernel gates **PASS** (40/40 bit_error 0.0, zero sidecars, '
                 f'GPU text excl. lm_head {ig["gpu_text_excl_lm_head_bytes"]:,} B <= {MIA_EXCL:,} B). '
                 f'Step 2 full Mia-11: v121 KL **{f(bov["kl_nats_per_token"],6)}** / Top-1 **{p(bov["top1_agreement_pct"],3)}%** / '
                 f'PPL **{f(bov["quant_ppl"],4)}** vs v118 {f(aov["kl_nats_per_token"],6)} and Mia {f(mov["kl_nats_per_token"],6)}; '
                 f'quality gate **{"PASS" if q2_pass else "FAIL"}** (honest): v121 strictly beats both v118 and Mia on Overall KL '
                 f'({f(bov["kl_nats_per_token"],6)} < {f(aov["kl_nats_per_token"],6)} < {f(mov["kl_nats_per_token"],6)}; '
                 f'{wins}/11 domain KL wins, reduction vs Mia {tot_red:+.2f}%) and cuts Agentic Coding KL '
                 f'{f(v21_by["Agentic Coding"]["kl_nats_per_token"],6)} vs v118 {f(v18_by["Agentic Coding"]["kl_nats_per_token"],6)}, '
                 f'but misses the numeric targets: Overall KL <=0.0847 by {bov["kl_nats_per_token"]-0.0847:+.6f} and '
                 f'Overall Top-1 >=93.2% by {bov["top1_agreement_pct"]-93.2:+.3f} pp; PPL {f(bov["quant_ppl"],4)} vs '
                 f'v118 {f(aov["quant_ppl"],4)} / Mia {f(mov["quant_ppl"],4)}.')
    lines.append('')
    lines.append('All Markdown tables below are generated exclusively by `exp_opt/exp_opt121/scripts/make_tables121.py` from '
                 '`exp_opt/exp_opt121/results/*.jsonl` with hard assertions: exact cell parity, Step 0 benchmark `bit_error == 0.0`, '
                 'Step 1 40/40 `bit_error == 0.0`, repack exactness, exact byte ceilings `<= Mia 12GB`, zero sidecars, '
                 'zero leakage vs `welq/eval/MANIFEST.json`, protected MD5/snapshot unchanged, kernel parity and zero spills, '
                 'and exact 160-conversation/116,007-token 11-domain parity. `qwen4_engine.py` was not modified.')
    lines.append('')
    lines.append('## Step 0 — L25 top-32 diagnostics and J_proxy refinement selection')
    lines.append('')
    lines.append(tables[0]); lines.append(tables[1])
    lines.append(f'Selection rule: lock `R* = argmin_{{R1,R1b,R1c}} J_proxy` subject to `J_proxy(R*) < J_proxy(v118)` '
                 f'`and Agentic_KL(R*) < Agentic_KL(v118)`, with `J_proxy = 0.91*smoke_KL + 0.09*Agentic_KL`. '
                 f'Eligible candidates: {", ".join(gate["eligible"])}; winner **{winner}**. '
                 f'R1b has slightly lower J_proxy ({f(gate["rows"]["R1b"]["J_proxy"],6)}) but is ineligible because '
                 f'its Agentic KL is {f(gate["rows"]["R1b"]["agentic_kl"],6)} (+{gate["rows"]["R1b"]["d_agentic_vs_v118"]:.6f} vs v118); '
                 f'R1c J_proxy {f(gate["rows"]["R1c"]["J_proxy"],6)} exceeds v118 and its Agentic KL also regresses.')
    lines.append('')
    lines.append('## Step 1 — sequential cal_long V2-Col256 L20–L29 rebuild and integrity')
    lines.append('')
    lines.append(f'Build total wall {build_sum["wall"]:.1f} s (quant core {build_sum["core"]:.1f} s). '
                 f'v118 carry slack 1,978,384 B allocated as +2 extra 2.5-bpw experts on the top-5 worst Agentic layers '
                 f'({", ".join(str(x) for x in bonus_layers)}): 10 units = 1,966,080 B, final global slack 12,304 B. '
                 f'Checkpoint: `exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/` (40/40 layers; v118 untouched).')
    lines.append('')
    lines.append(tables[2]); lines.append(tables[3]); lines.append(tables[4])
    lines.append('## Step 2 — full 11-domain Mia-11 head-to-head')
    lines.append('')
    lines.append(f'v121 full eval wall {v121["wall_s"]:.1f} s, peak VRAM {v121["peak_vram_gib"]:.3f} GiB; '
                 f'cached BF16 teacher and Mia/v118 references reused from exp118 (160 conversations, 116,007 tokens).')
    lines.append('')
    lines.append(tables[5]); lines.append(tables[6])
    lines.append('## Reproduce')
    lines.append('')
    lines.append('Environment: `source exp_opt/exp_opt1/configs/baseline.env`, '
                 '`PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt121/scripts"`, '
                 '`WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. '
                 'Scripts: `step0_refine121.py`, `proof_ckpt121.py`, `gate121.py`, `make_v121_dir121.py`, '
                 '`build_layers121.py`, `finalize121.py`, `kernel_parity121.py`, `audit_kernels121.py`, '
                 '`run_step0_121.sh`, `run_step0_eval121.sh`, `run_step1_121.sh`, `run_step2_121.sh`, '
                 '`collect_refs121.py`, `make_tables121.py`.')
    lines.append('')
    out = '\n'.join(lines) + '\n'
    (EXP / 'README.md').write_text(out)
    print('wrote', EXP / 'README.md', 'bytes', len(out), 'tables', len(tables),
          'winner', winner, 'wins', wins, 'tot_red', round(tot_red,3), 'q2_pass', q2_pass)

if __name__ == '__main__': main()
