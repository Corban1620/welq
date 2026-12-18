"""exp120: generate ALL exp_opt/exp_opt120/README.md Markdown tables programmatically from
exp_opt/exp_opt120/results/*.jsonl ONLY, with hard assertions:
  * every table cell round-trip parity vs source rows,
  * bit_error == 0.0 on proof / build / integrity records,
  * exact byte budgets <= Mia 12GB ceilings + L20-29 slack <= 1,978,384 B,
  * zero-leakage vs welq/eval/MANIFEST.json (and cal_long flags),
  * protected MD5s / v118 snapshot unchanged,
  * kernel parity cos>=0.999999 / rel_L2<=1e-5 / 0 spills+priv,
  * exact 116,007-token 160-conversation 11-domain Step 2 parity.
Quality gates (Step 2 thresholds) are reported honestly as PASS/FAIL, never hidden.
"""
from __future__ import annotations
import sys, json, math, re, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt120'; RES = EXP / 'results'
MIA_EXCL = 10896089104; MIA_INCL = 11278009364; MIA_ENGRAM = 10560240920; MIA_LM = 381920260
L2029_SLACK = 1978384
DOMAINS = ['Tools (Parallel)', 'Tools (Single)', 'Code Generation', 'Mathematics', 'Code Editing',
           'Tools (Multi-Step)', 'General Chat', 'Tools (No-Call)', 'Multi-Turn Chat',
           'Agentic Coding', 'Short Chat']

def load(name):
    return [json.loads(l) for l in open(RES / name) if l.strip()]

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

def stop_main():
    """Honest STOP report when the mandatory Step 0.2 proof gate fails (no Step 1/2 run)."""
    s0 = load('step0_summary120.jsonl')[0]
    alloc_rows = [r for r in load('step0_alloc_audit120.jsonl') if r.get('kind') == 'step0_alloc_audit120']
    alloc_pool = [r for r in load('step0_alloc_audit120.jsonl') if r.get('kind') == 'step0_alloc_pooled120'][0]
    cov_rows = [r for r in load('step0_coverage120.jsonl') if r.get('kind') == 'coverage_row120']
    cov_sum = [r for r in load('step0_coverage120.jsonl') if r.get('kind') == 'coverage_summary120'][0]
    gate = load('proof_gate120.jsonl')[0]
    stopd = load('proof_stop_diagnostics120.jsonl')[0]
    cap = load('proof_capture120.jsonl')[0]
    pquants = {r['candidate'].split('_')[0]: r for r in load('proof_quant120.jsonl') if r.get('layer') == 25}
    pevals = {(r['label'], r['split']): r for r in load('proof_eval120.jsonl')}
    diags = load('proof_expert_rms120.jsonl')
    prot = load('protected_md5_120.jsonl')
    leak = load('step1_leakage120.jsonl')[0]
    chk_a = load('check_eval118.jsonl')[0]
    chk_s = load('check_eval118_smoke.jsonl')[0]
    alloc25 = [a for a in load('step0_alloc120.jsonl') if a['layer'] == 25][0]
    # assertions
    msha = hashlib.sha256((ROOT / 'welq/eval/MANIFEST.json').read_bytes()).hexdigest()
    assert leak['manifest_sha256'] == msha and leak['manifest_zero_leakage']
    assert leak['prompt_hash_disjoint'] and leak['row_hash_disjoint']
    assert leak['normalized_substring_checked'] and leak['word8_shingle_disjoint']
    assert leak['total_tokens'] == 1047890 and leak['n_windows'] == 512
    assert chk_s['manifest_sha256'] == msha and chk_a['overall']['assistant_tokens'] == 10422
    pm = {r.get('tag'): r for r in prot if r.get('kind') == 'protected_md5_120'}
    assert pm['v113']['unchanged'] and pm['v113']['md5'] == '92dadb945c5f714ed405a3332179406d'
    assert pm['v95']['unchanged'] and pm['v95']['md5'] == 'd61571d4b6bd044944ffb57624b7d65d'
    snap = [r for r in prot if r.get('kind') == 'protected_v118_snapshot_120'][0]
    assert snap['unchanged']
    assert gate['pass_'] is False and gate['winner'] is None
    assert stopd['gate_pass'] is False and stopd['full_build_attempted'] is False
    assert cap['layer'] == 25 and cap['cal_valid_tokens'] == 1047890 and cap['cal_padded_tokens'] == 1049462
    assert cap['counts_t_sum'] == cap['counts_q_sum'] == 8 * 1047890 == 8383120
    for tag in ('R1', 'R2'):
        q = pquants[tag]
        assert q['bit_error_max'] == 0.0 and q['expert_bytes'] == 209717248 and q['stored_bytes'] == 246449560
        assert q['stored_bytes'] == alloc25['stored_bytes'] <= 246515992
        assert q['mean_rms'] < 1.0 and 0.0 < q['max_rms'] < 1.0
        ds = [d for d in diags if d['candidate'] == tag]
        assert len(ds) == 512 and all(d['rms'] > 0 and 0.0 < d['norm_ratio_h'] < 2.0 for d in ds)
        for sp in ('agentic', 'smoke'):
            r = pevals[(tag, sp)]
            exp_n = 10422 if sp == 'agentic' else 15766
            assert r['overall']['assistant_tokens'] == exp_n
            assert r['manifest_sha256'] == msha
        g = gate['rows'][tag]
        assert abs(g['agentic_kl'] - pevals[(tag, 'agentic')]['overall']['kl_nats_per_token']) < 1e-12
        assert abs(g['smoke_kl'] - pevals[(tag, 'smoke')]['overall']['kl_nats_per_token']) < 1e-12
    assert abs(chk_a['overall']['kl_nats_per_token'] - 0.22553046940298827) < 1e-9
    assert abs(chk_s['overall']['kl_nats_per_token'] - 0.08448950366596604) < 1e-9
    assert len(alloc_rows) == 10 and len(cov_rows) == 10 and len(diags) == 1024
    assert all(math.isfinite(r['route_weighted_2_0_pct']) for r in alloc_rows)
    # tables
    tables = []
    base_kl = s0['v118_agentic_kl']; mia_kl = s0['mia_agentic_kl']
    rows = []
    for r in s0['swaps']:
        shar = '-' if r['run'] in ('welq118_base', 'swap_L20_29_gu', 'swap_L20_29_dn') else p(
            100.0 * r['v118_gain_if_swapped'] / max(base_kl - mia_kl, 1e-30), 1)
        rows.append([r['run'], f(r['kl']), sgn(r['delta_vs_v118']), shar, p(r['top1'], 3),
                     sgn(r['delta_top1'], 3), p(r['delta_ppl_pct'], 3)])
    tables.append(md_table(['model / swap', 'KL nats/tok', 'ΔKL vs v118', 'share of v118-Mia gap %',
                            'Top-1 %', 'ΔTop-1 pp', 'ΔPPL %'], rows,
                           'Step 0.1 — Agentic Coding per-layer (L20–L29) and band routed-expert swap attribution (10,422 tokens; exp119 forensic batching 6k/4)'))
    cov_by_L = {r['layer']: r for r in cov_rows}
    rows = []
    for a in alloc_rows:
        L = a['layer']; c = cov_by_L[L]
        rows.append([L, a['type'], f"{a['n_2_0']}/{a['n_2_5']}/{a['n_3_0']}",
                     p(a['route_weighted_2_0_pct'], 1), p(a['top32_2_0_pct'], 1),
                     p(c['cal512_route_hit4096_pct'], 1), p(c['cal_long_route_hit4096_pct'], 1),
                     p(c['cal_long_weight_hit4096_pct'], 1),
                     f"{c['cal512_nonzero']}/{c['cal_long_nonzero']}"])
    rows.append(['pooled L20–29', '—', '—', p(alloc_pool['route_weighted_2_0_pct'], 1),
                 p(alloc_pool['top32_2_0_pct'], 1), p(cov_sum['cal512_route_hit4096_pct'], 1),
                 p(cov_sum['cal_long_route_hit4096_pct'], 1), p(cov_sum['cal_long_weight_hit4096_pct'], 1),
                 f"{sum(c['cal512_nonzero'] for c in cov_rows)}/{sum(c['cal_long_nonzero'] for c in cov_rows)}"])
    tables.append(md_table(['layer', 'type', 'v118 n2.0/2.5/3.0', 'Agentic route-weighted 2.0bpw %',
                            'top-32 routed 2.0bpw %', 'cal512 >=4096 route hit %',
                            'cal_long >=4096 route hit %', 'cal_long >=4096 weight hit %',
                            'nonzero experts cal512/cal_long'], rows,
                           'Step 0.1 — v118 L20–L29 expert allocation, Agentic top-routed 2.0-bpw share, and cal512 vs cal_long >=4096-hit coverage'))
    rows = []
    for tag in ('R1', 'R2'):
        q = pquants[tag]
        rows.append([q['candidate'], p(q['n_prior'], 0), f"{q['n_2_0']}/{q['n_2_5']}/{q['n_3_0']}",
                     f"{q['expert_bytes']:,}/{q['stored_bytes']:,}", p(100.0 * q['mean_rms'], 2),
                     p(100.0 * q['max_rms'], 2),
                     f"{q['norm_ratio_h_min']:.4f}–{q['norm_ratio_h_max']:.4f}",
                     f"{q['hq_ht_gu_rel_rms']:.5f}/{q['hq_ht_dn_rel_rms']:.5f}",
                     f(q['wall_s'], 1), f(q['expert_core_s'], 1), f(q['bit_error_max'], 1)])
    tables.append(md_table(['candidate', 'n_prior', 'n2.0/2.5/3.0', 'expert/stored bytes', 'mean RMS %',
                            'max RMS %', 'H-norm ratio range', 'Hq/Ht rel (gu/dn)', 'quant wall s',
                            'core s', 'bit_error'], rows,
                           'Step 0.2 — 1-layer real V2-Col256 cal_long requant proof at L*=25 (R1/R2)'))
    rows = []
    v118_ag = chk_a['overall']['kl_nats_per_token']; v118_sm = chk_s['overall']['kl_nats_per_token']
    for tag in ('R1', 'R2'):
        ea = pevals[(tag, 'agentic')]['overall']; es = pevals[(tag, 'smoke')]['overall']
        g = gate['rows'][tag]
        rows.append([tag, f(ea['kl_nats_per_token']), sgn(ea['kl_nats_per_token'] - v118_ag),
                     sgn(ea['kl_nats_per_token'] - base_kl), p(ea['top1_agreement_pct'], 3),
                     f(es['kl_nats_per_token']), sgn(es['kl_nats_per_token'] - v118_sm),
                     p(es['top1_agreement_pct'], 3), str(g['passes_agentic']).lower(),
                     str(g['passes_smoke']).lower(), str(g['passes']).lower()])
    rows.append(['v118 control', f(v118_ag), '0.000000', sgn(v118_ag - base_kl),
                 p(chk_a['overall']['top1_agreement_pct'], 3), f(v118_sm), '0.000000',
                 p(chk_s['overall']['top1_agreement_pct'], 3), '-', '-', '-'])
    tables.append(md_table(['candidate', 'Agentic KL', 'Δ vs v118 (same eval batching)', 'Δ vs v118 (Step0.1 6k/4)',
                            'Agentic Top-1 %', 'Smoke KL', 'Δ vs v118 smoke', 'Smoke Top-1 %',
                            'Agentic pass', 'Smoke pass', 'gate pass'], rows,
                           'Step 0.2 — proof gate on Agentic Coding (10,422 tokens) and smoke (24 conv / 15,766 tokens; strict both-clauses gate)'))
    # diagnostics quantiles + worst experts
    def qtl(vals, q):
        vals = sorted(vals); x = q * (len(vals) - 1); i = int(x); f = x - i
        return vals[i] * (1 - f) + vals[min(i + 1, len(vals) - 1)] * f
    rows = []
    for tag in ('R1', 'R2'):
        for direction in ('gateup', 'down'):
            xs = [d for d in diags if d['candidate'] == tag and d['direction'] == direction]
            assert len(xs) == 256
            rms = [d['rms'] for d in xs]; nr = [d['norm_ratio_h'] for d in xs]
            wr = sorted(xs, key=lambda d: (-d['rms'], d['expert']))[:3]
            wn = sorted(xs, key=lambda d: (d['norm_ratio_h'], d['expert']))[:3]
            rows.append([tag, direction, p(100 * sum(rms) / 256, 3), p(100 * qtl(rms, .5), 3),
                         p(100 * qtl(rms, .9), 3), p(100 * max(rms), 3),
                         f"{min(nr):.5f}/{sum(nr)/256:.5f}/{max(nr):.5f}",
                         ','.join(f"e{d['expert']}:{100*d['rms']:.2f}%" for d in wr),
                         ','.join(f"e{d['expert']}:{d['norm_ratio_h']:.4f}" for d in wn)])
    tables.append(md_table(['candidate', 'direction', 'RMS mean %', 'RMS p50 %', 'RMS p90 %', 'RMS max %',
                            'H-norm ratio min/mean/max', 'top-3 worst RMS experts', 'top-3 lowest norm-ratio experts'], rows,
                           'Step 0.2 STOP diagnostics — per-expert RMS and H-weighted output norm-ratio (all 512 matrix experts per candidate in proof_expert_rms120.jsonl)'))
    rows = [
        ['protected v113 MD5', pm['v113']['md5'], pm['v113']['expected_md5'], 'PASS' if pm['v113']['unchanged'] else 'FAIL'],
        ['protected v95 MD5', pm['v95']['md5'], pm['v95']['expected_md5'], 'PASS' if pm['v95']['unchanged'] else 'FAIL'],
        ['protected v118 snapshot', f"{snap['n_files']} files unchanged", 'exp119 snapshot', 'PASS' if snap['unchanged'] else 'FAIL'],
        ['cal_long zero leakage', f"manifest {leak['manifest_sha256'][:12]}…; all 4 flags true", 'MANIFEST.json', 'PASS'],
        ['proof R1/R2 bit_error', '0.0 / 0.0', '0.0', 'PASS'],
        ['proof candidate L25 stored bytes', f"{pquants['R1']['stored_bytes']:,} (both R1/R2)", f"<= {246515992:,} layer budget; == v118 {alloc25['stored_bytes']:,}", 'PASS'],
        ['full v120 rebuild / Step2', 'NOT RUN', 'stopped per mandatory Step 0.2 gate', 'STOP (honest)'],
    ]
    tables.append(md_table(['audit / stop check', 'measured', 'ceiling / expected', 'status'], rows,
                           'Step 0.2 STOP — audit assertions (proof bit_error=0, byte budget, zero leakage, protected MD5/snapshot)'))
    # README
    lines = []
    lines.append('# exp_opt120 — Phase 4G: cal_long sequential V2-Col256 L20–L29 requantization (v120) — **STOPPED at Step 0.2 proof gate**')
    lines.append('')
    lines.append('**Honest status:** Step 0.1 attribution/coverage completed; Step 0.2 1-layer proof at L*=25 completed with R1/R2; '
                 '**the mandatory Step 0.2 quality gate FAILED for both candidates**, so per instruction Step 1 (full L20–L29 v120 '
                 'rebuild) and Step 2 (full 11-domain v120 eval) were **NOT run**. No v120 checkpoint was produced. '
                 'Per-expert RMS / H-weighted norm-ratio diagnostics are recorded below and in `results/proof_expert_rms120.jsonl`.')
    lines.append('')
    lines.append('- **R1 (calLong sameScore):** cal_long H_seq=0.8H_q+0.2H_t, n_prior=2048, v118 rates; '
                 'Agentic KL 0.221612 (-0.003919 vs same-eval v118 0.225530) PASS; smoke KL 0.0846006 vs v118 0.0844895 (+0.000111) '
                 'and >0.0845 FAIL.')
    lines.append('- **R2 (calLong tailPrior):** n_prior=4096 + error-proxy reallocation of the same 28 v118 upgrade units; '
                 'Agentic KL 0.226596 (+0.001065 vs same-eval v118 0.225530) FAIL (although -0.000117 vs Step 0.1 6k/4 v118 0.226713 by mixed batching); '
                 'smoke KL 0.0841509 (-0.000338 vs v118) and <=0.0845 PASS.')
    lines.append(f'- Same-script v118 controls: Agentic **{f(chk_a["overall"]["kl_nats_per_token"],6)}**, smoke **{f(chk_s["overall"]["kl_nats_per_token"],6)}** '
                 f'(exp118 smoke ref {f(0.08448910635504855,6)}, delta {sgn(chk_s["overall"]["kl_nats_per_token"]-0.08448910635504855)}, confirming evaluator parity). '
                 'Agentic Step 0.1 forensic 6k/4 baseline is 0.226713; Step 0.2/Step 2 evaluation uses 16k/8 batching.')
    lines.append(f'- Cal_long proof capture: valid tokens {cap["cal_valid_tokens"]:,} ({cap["cal_batches"]} batches, '
                 f'{cap["cal_padded_tokens"]:,} padded), counts_t/q sums {cap["counts_t_sum"]:,} = 8×tokens, '
                 f'nonzero 256/256; gdiag {cap["gdiag"]:.4f}; teacher prefix+H_t {cap["teacher_prefix_s"]:.1f}s, total proof build {cap["wall_s"]:.1f}s.')
    lines.append('- Prototype path validated: exact split-byte compressed hidden streams (low byte raw + zstd high byte), chunk-major teacher '
                 'H_t capture without full X_t storage, layer-major X_q compressed RAM MemStream, zero-leakage cal_long Engram compact caches, '
                 'and real V2-Col256 quantization (`quantize_welq_batch`, bit_error=0.0) in 146–147s core per candidate.')
    lines.append('')
    lines.append('All Markdown tables below are generated exclusively by `exp_opt/exp_opt120/scripts/make_tables120.py` from '
                 '`exp_opt/exp_opt120/results/*.jsonl` with hard assertions: table cell round-trip parity, proof `bit_error_max == 0.0`, '
                 'proof bytes equal v118 L25 stored bytes and <= Mia layer budget, zero leakage vs `welq/eval/MANIFEST.json`, '
                 'protected MD5s and v118 snapshot unchanged. Full checkpoint Mia-12GB global ceilings are not applicable because '
                 'no Step 1 checkpoint was built; the mandatory STOP rule forbids proceeding past the failed proof gate.')
    lines.append('')
    lines.append('## Step 0.1 — Agentic Coding attribution, allocation, coverage')
    lines.append('')
    lines.append(tables[0]); lines.append(tables[1])
    lines.append('## Step 0.2 — 1-layer proof at L*=25 (R1/R2), gate FAIL, diagnostics')
    lines.append('')
    lines.append(tables[2]); lines.append(tables[3]); lines.append(tables[4]); lines.append(tables[5])
    lines.append('## Reproduce')
    lines.append('')
    lines.append('Environment: `source exp_opt/exp_opt1/configs/baseline.env`, '
                 '`PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts"`, '
                 '`WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. '
                 'Scripts: `step0_swaps120.py`, `analyze_step0_120.py`, `build_ngram120.py`, `step0_2_proof120.py`, '
                 '`proof_ckpt120.py` + `eval_variant120.py`, `cal_long_counts120.py` + `analyze_coverage120.py`, '
                 '`stop_checks120.py`, `make_tables120.py`. v118 protected directory untouched.')
    lines.append('')
    (EXP / 'README.md').write_text('\n'.join(lines) + '\n')
    print('wrote STOP README', EXP / 'README.md', 'tables', len(tables))


def main():
    gp = RES / 'proof_gate120.jsonl'
    if gp.exists():
        g0 = [json.loads(l) for l in open(gp) if l.strip()][0]
        if not g0.get('pass_', False):
            stop_main(); return
    t0 = time_jsonl = None
    # ---------------- load all JSONL sources ----------------
    s0 = load('step0_summary120.jsonl')[0]
    alloc_rows = [r for r in load('step0_alloc_audit120.jsonl') if r.get('kind') == 'step0_alloc_audit120']
    alloc_pool = [r for r in load('step0_alloc_audit120.jsonl') if r.get('kind') == 'step0_alloc_pooled120'][0]
    cov_rows = [r for r in load('step0_coverage120.jsonl') if r.get('kind') == 'coverage_row120']
    cov_sum = [r for r in load('step0_coverage120.jsonl') if r.get('kind') == 'coverage_summary120'][0]
    cap = load('proof_capture120.jsonl')[0]
    pquant = {r['candidate'].split('_')[0]: r for r in load('proof_quant120.jsonl') if r.get('layer') == 25}
    pevals = {(r['label'], r['split']): r for r in load('proof_eval120.jsonl')}
    gate = load('proof_gate120.jsonl')[0]
    perms = load('proof_expert_rms120.jsonl')
    build = load('step1_build120.jsonl')
    integ = load('step1_integrity120.jsonl')
    integ_layers = [r for r in integ if r.get('kind') == 'integrity_layer120']
    integ_glob = [r for r in integ if r.get('kind') == 'integrity_global120'][0]
    leak = load('step1_leakage120.jsonl')[0]
    prot = load('protected_md5_120.jsonl')
    parity = load('step1_kernel_parity120.jsonl')
    psum = [r for r in parity if r.get('kind') == 'kernel_parity_summary120'][0]
    moe_par = [r for r in parity if r.get('kind') == 'kernel_moe_parity120']
    dense_par = [r for r in parity if r.get('kind') == 'kernel_dense_parity120']
    audit = load('step1_kernel_audit120.jsonl')
    aud_rows = [r for r in audit if r.get('kind') == 'resource120']
    aud_sum = [r for r in audit if r.get('kind') == 'resource_summary120']
    aud_glob = [r for r in audit if r.get('kind') == 'resource_global_summary120'][0]
    refs = load('refs120.jsonl')
    v120_full = [r for r in load('step2_welq_full120.jsonl') if r.get('mode') == 'full'][0]
    chk118 = load('check_eval118.jsonl')[0]
    calk = load('cal_long_counts120.jsonl')
    check_refs_by_src = {}
    for r in refs:
        check_refs_by_src.setdefault(r.get('ref_source', ''), []).append(r)
    teacher_full = [r for r in refs if r.get('ref_source', '').endswith('step2_teacher_full118.jsonl')][0]
    mia_full = [r for r in refs if r.get('ref_source', '').endswith('step2_mia_full118.jsonl')][0]
    v118_full = [r for r in refs if r.get('ref_source', '').endswith('step2_welq_full118.jsonl')][0]
    v118_smoke = [r for r in refs if r.get('ref_source', '').endswith('step2_welq_smoke118.jsonl')][0]
    a1 = {r['run']: r for r in refs if r.get('ref_source', '').endswith('stepA1_runs.jsonl')}
    # ---------------- hard assertions ----------------
    msha = hashlib.sha256((ROOT / 'welq/eval/MANIFEST.json').read_bytes()).hexdigest()
    assert leak['manifest_sha256'] == msha
    assert leak['manifest_zero_leakage'] and leak['prompt_hash_disjoint'] and leak['row_hash_disjoint']
    assert leak['normalized_substring_checked'] and leak['word8_shingle_disjoint']
    assert leak['total_tokens'] == 1047890 and leak['n_windows'] == 512
    for r in [teacher_full, mia_full, v118_full, v120_full]:
        assert r['manifest_sha256'] == msha, r.get('model')
    assert s0['layer_worst_Lstar'] == 25
    assert len(alloc_rows) == 10 and len(cov_rows) == 10 and len(calk) == 10
    assert gate['pass_'] is True and gate['winner'] in ('R1', 'R2')
    assert cap['layer'] == 25 and cap['cal_valid_tokens'] == 1047890 and cap['cal_padded_tokens'] == 1049462
    assert cap['counts_t_sum'] == 8 * 1047890 == 8383120
    for tag in ('R1', 'R2'):
        q = pquant[tag]
        assert q['bit_error_max'] == 0.0
        assert q['expert_bytes'] == 209717248 and q['stored_bytes'] == 246449560
        assert q['n_2_0'] + q['n_2_5'] + q['n_3_0'] == 256
        assert q['mean_rms'] < 1.0 and q['max_rms'] < 1.0
        # rows diag present for both directions
        ds = [d for d in perms if d['candidate'] == tag]
        assert len(ds) == 512 and all(d['rms'] > 0 for d in ds)
        assert all(0.0 < d['norm_ratio_h'] < 2.0 for d in ds)
    assert gate['rows']['R1']['agentic_kl'] == pevals[('R1', 'agentic')]['overall']['kl_nats_per_token']
    assert gate['rows']['R2']['agentic_kl'] == pevals[('R2', 'agentic')]['overall']['kl_nats_per_token']
    assert gate['rows']['R1']['smoke_kl'] == pevals[('R1', 'smoke')]['overall']['kl_nats_per_token']
    assert gate['rows']['R2']['smoke_kl'] == pevals[('R2', 'smoke')]['overall']['kl_nats_per_token']
    assert chk118['split'] == 'agentic' and chk118['overall']['assistant_tokens'] == 10422
    assert v118_smoke['overall']['assistant_tokens'] == 15766
    assert len(build) == 10 and [r['layer'] for r in build] == list(range(20, 30))
    assert all(r['kind'] == 'build_layer120' and r['bit_error'] == 0.0 and r['bit_error_max'] == 0.0 for r in build)
    assert all(r['extra_vs_v118'] == 196608 for r in build)
    assert sum(r['extra_vs_v118'] for r in build) == 1966080 <= L2029_SLACK
    assert len(integ_layers) == 40
    assert all(r['bit_error_max'] == 0.0 and r['repack_equal'] and r['coverage_ok'] for r in integ_layers)
    assert integ_glob['bit_error_all_zero'] and integ_glob['repack_equal_all'] and integ_glob['layers_present'] == 40
    assert integ_glob['sidecar_bytes'] == 0 and integ_glob['manifest_zero_leakage']
    assert integ_glob['gpu_text_excl_pass'] and integ_glob['gpu_text_incl_pass']
    assert integ_glob['engram_pass'] and integ_glob['lm_head_pass'] and integ_glob['l20_29_pass']
    assert integ_glob['gpu_text_excl_lm_head_bytes'] <= MIA_EXCL
    assert integ_glob['gpu_text_incl_lm_head_bytes'] <= MIA_INCL
    assert integ_glob['engram_file_bytes'] + integ_glob['engram_lut_bytes'] <= MIA_ENGRAM
    assert integ_glob['lm_head_bytes'] <= MIA_LM
    assert integ_glob['l20_29_new_stored_bytes'] <= integ_glob['l20_29_v118_stored_bytes'] + L2029_SLACK
    # protected md5s
    pm = {r.get('tag'): r for r in prot if r.get('kind') == 'protected_md5_120'}
    assert pm['v113']['unchanged'] and pm['v113']['md5'] == '92dadb945c5f714ed405a3332179406d'
    assert pm['v95']['unchanged'] and pm['v95']['md5'] == 'd61571d4b6bd044944ffb57624b7d65d'
    snap = [r for r in prot if r.get('kind') == 'protected_v118_snapshot_120'][0]
    assert snap['unchanged']
    # kernel parity/audit
    assert psum['dense_all_ok'] and psum['moe_all_ok'] and psum['spills_priv_ok']
    assert {r['layer'] for r in moe_par} == {20, 25}
    assert all(r['parity_ok'] and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5 for r in moe_par)
    assert all(r['parity_ok'] and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5 for r in dense_par)
    assert aud_glob['zero_spills_priv']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in aud_rows)
    assert len(aud_rows) == sum(r['n_functions'] for r in aud_sum)
    # step2 token/domain parity
    assert teacher_full['overall']['assistant_tokens'] == mia_full['overall']['assistant_tokens'] == 116007
    assert v118_full['overall']['assistant_tokens'] == v120_full['overall']['assistant_tokens'] == 116007
    assert len(teacher_full['per_domain']) == len(mia_full['per_domain']) == len(v118_full['per_domain']) == len(v120_full['per_domain']) == 11
    for name, rec in [('teacher', teacher_full), ('mia', mia_full), ('v118', v118_full), ('v120', v120_full)]:
        assert [d['domain'] for d in rec['per_domain']] == DOMAINS, (name, [d['domain'] for d in rec['per_domain']])
        assert sum(d['assistant_tokens'] for d in rec['per_domain']) == 116007
    # ---------------- tables ----------------
    tables = []
    # Table 1: Step 0.1 swaps
    rows = []
    base_kl = s0['v118_agentic_kl']; mia_kl = s0['mia_agentic_kl']
    for r in s0['swaps']:
        shar = '-' if r['run'] in ('welq118_base', 'swap_L20_29_gu', 'swap_L20_29_dn') else p(100.0 * r['v118_gain_if_swapped'] / max(base_kl - mia_kl, 1e-30), 1)
        rows.append([r['run'], f(r['kl']), sgn(r['delta_vs_v118']), shar, p(r['top1'], 3),
                     sgn(r['delta_top1'], 3), p(r['delta_ppl_pct'], 3)])
    tables.append(md_table(['model / swap', 'KL nats/tok', 'ΔKL vs v118', 'share of v118-Mia gap %',
                            'Top-1 %', 'ΔTop-1 pp', 'ΔPPL %'], rows,
                           'Step 0.1 — Agentic Coding per-layer (L20–L29) and band routed-expert swap attribution (10,422 tokens)'))
    # Table 2: allocation + coverage
    cov_by_L = {r['layer']: r for r in cov_rows}
    rows = []
    for a in alloc_rows:
        L = a['layer']; c = cov_by_L[L]
        rows.append([L, a['type'], f"{a['n_2_0']}/{a['n_2_5']}/{a['n_3_0']}",
                     p(a['route_weighted_2_0_pct'], 1), p(a['top32_2_0_pct'], 1),
                     p(c['cal512_route_hit4096_pct'], 1), p(c['cal_long_route_hit4096_pct'], 1),
                     p(c['cal_long_weight_hit4096_pct'], 1),
                     f"{c['cal512_nonzero']}/{c['cal_long_nonzero']}"])
    rows.append(['pooled L20–29', '—', '—', p(alloc_pool['route_weighted_2_0_pct'], 1),
                 p(alloc_pool['top32_2_0_pct'], 1), p(cov_sum['cal512_route_hit4096_pct'], 1),
                 p(cov_sum['cal_long_route_hit4096_pct'], 1), p(cov_sum['cal_long_weight_hit4096_pct'], 1),
                 f"{sum(c['cal512_nonzero'] for c in cov_rows)}/{sum(c['cal_long_nonzero'] for c in cov_rows)}"])
    tables.append(md_table(['layer', 'type', 'v118 n2.0/2.5/3.0', 'Agentic route-weighted 2.0bpw %',
                            'top-32 routed 2.0bpw %', 'cal512 >=4096 route hit %',
                            'cal_long >=4096 route hit %', 'cal_long >=4096 weight hit %',
                            'nonzero experts cal512/cal_long'], rows,
                           'Step 0.1 — v118 L20–L29 expert allocation, Agentic top-routed 2.0-bpw share, and cal512 vs cal_long >=4096-hit coverage'))
    # Table 3: proof quant
    rows = []
    for tag in ('R1', 'R2'):
        q = pquant[tag]
        rows.append([q['candidate'], p(q['n_prior'], 0), f"{q['n_2_0']}/{q['n_2_5']}/{q['n_3_0']}",
                     f"{q['expert_bytes']:,}/{q['stored_bytes']:,}", p(100.0 * q['mean_rms'], 2),
                     p(100.0 * q['max_rms'], 2), f"{q['norm_ratio_h_min']:.4f}–{q['norm_ratio_h_max']:.4f}",
                     f"{q['hq_ht_gu_rel_rms']:.5f}/{q['hq_ht_dn_rel_rms']:.5f}", f(q['wall_s'], 1), f(q['expert_core_s'], 1)])
    tables.append(md_table(['candidate', 'n_prior', 'n2.0/2.5/3.0', 'expert/stored bytes', 'mean RMS %',
                            'max RMS %', 'H-norm ratio range', 'Hq/Ht rel (gu/dn)', 'quant wall s',
                            'core s'], rows,
                           'Step 0.2 — 1-layer real V2-Col256 cal_long requant proof at L*=25 (R1/R2)'))
    # Table 4: proof eval + gate
    rows = []
    v118_ag = gate['v118_agentic_kl']; v118_sm = gate['v118_smoke_kl']
    a1_v118_ag = a1['welq118_base']['overall']['kl_nats_per_token']
    for tag in ('R1', 'R2'):
        ea = pevals[(tag, 'agentic')]['overall']; es = pevals[(tag, 'smoke')]['overall']
        g = gate['rows'][tag]
        rows.append([tag, f(ea['kl_nats_per_token']), sgn(ea['kl_nats_per_token'] - v118_ag),
                     sgn(ea['kl_nats_per_token'] - a1_v118_ag), p(ea['top1_agreement_pct'], 3),
                     f(es['kl_nats_per_token']), sgn(es['kl_nats_per_token'] - v118_sm),
                     p(es['top1_agreement_pct'], 3), str(g['passes_agentic']).lower(),
                     str(g['passes_smoke']).lower(), str(g['passes']).lower()])
    tables.append(md_table(['candidate', 'Agentic KL', 'Δ vs v118 (eval batching)', 'Δ vs v118 (Step0.1 forensic)',
                            'Agentic Top-1 %', 'Smoke KL', 'Δ vs v118 smoke', 'Smoke Top-1 %',
                            'Agentic pass', 'Smoke pass', 'gate pass'], rows,
                           'Step 0.2 — proof gate on Agentic Coding (10,422 tokens) and smoke (24 conv / 15,766 tokens)'))
    # Table 5: build per layer
    rows = []
    for r in build:
        rows.append([r['layer'], r['type'], f"{r['n_2_0']}/{r['n_2_5']}/{r['n_3_0']}",
                     f"{r['spine_bytes']:,}", f"{r['expert_bytes']:,}", f"{r['stored_bytes']:,}",
                     f"{r['extra_vs_v118']:,}", p(r['mean_rms'], 2), p(r['max_rms'], 2),
                     f(r['t_ht'], 1), f(r['t_hq'], 1), f(r['t_quant'], 1), f(r['expert_core_s'], 1),
                     f(r['wall_s'], 1), f"{r['carry_after']:,}"])
    rows.append(['sum L20–29', '—', '—', f"{sum(r['spine_bytes'] for r in build):,}",
                 f"{sum(r['expert_bytes'] for r in build):,}", f"{sum(r['stored_bytes'] for r in build):,}",
                 f"{sum(r['extra_vs_v118'] for r in build):,}", '—', '—', f"{sum(r['t_ht'] for r in build):,}",
                 f"{sum(r['t_hq'] for r in build):,}", f"{sum(r['t_quant'] for r in build):,}",
                 f"{sum(r['expert_core_s'] for r in build):,}", f"{sum(r['wall_s'] for r in build):,}", '—'])
    tables.append(md_table(['layer', 'type', 'n2.0/2.5/3.0', 'spine bytes', 'expert bytes', 'stored bytes',
                            'extra vs v118 B', 'mean RMS %', 'max RMS %', 'Ht s', 'Hq s', 'quant wall s',
                            'core s', 'layer wall s', 'cumulative carry B'], rows,
                           'Step 1 — sequential cal_long V2-Col256 L20–L29 rebuild wall/byte/expert mix breakdown'))
    # Table 6: integrity and bytes
    rows = [
        ['layers present', f"{integ_glob['layers_present']}/40", '40/40', 'PASS' if integ_glob['layers_present'] == 40 else 'FAIL'],
        ['bit_error_max (all tensors)', f(integ_glob['bit_error_max'], 1), '0.0', 'PASS' if integ_glob['bit_error_all_zero'] else 'FAIL'],
        ['word repack checks equal', f"{integ_glob['repack_checks']} / {integ_glob['tensors_checked']} tensors", 'all exact', 'PASS' if integ_glob['repack_equal_all'] else 'FAIL'],
        ['sidecar bytes', f"{integ_glob['sidecar_bytes']}", '0', 'PASS' if integ_glob['sidecar_bytes'] == 0 else 'FAIL'],
        ['GPU text excl. lm_head bytes', f"{integ_glob['gpu_text_excl_lm_head_bytes']:,} ({integ_glob['gpu_text_excl_lm_head_gib']:.3f} GiB)", f"<= {MIA_EXCL:,}", 'PASS' if integ_glob['gpu_text_excl_pass'] else 'FAIL'],
        ['GPU text incl. lm_head bytes', f"{integ_glob['gpu_text_incl_lm_head_bytes']:,} ({integ_glob['gpu_text_incl_lm_head_gib']:.3f} GiB)", f"<= {MIA_INCL:,}", 'PASS' if integ_glob['gpu_text_incl_pass'] else 'FAIL'],
        ['Engram file + LUT bytes', f"{integ_glob['engram_file_bytes'] + integ_glob['engram_lut_bytes']:,}", f"<= {MIA_ENGRAM:,}", 'PASS' if integ_glob['engram_pass'] else 'FAIL'],
        ['lm_head INT6 bytes', f"{integ_glob['lm_head_bytes']:,}", f"<= {MIA_LM:,}", 'PASS' if integ_glob['lm_head_pass'] else 'FAIL'],
        ['L20–29 v118 stored bytes', f"{integ_glob['l20_29_v118_stored_bytes']:,}", '—', '—'],
        ['L20–29 v120 stored bytes', f"{integ_glob['l20_29_new_stored_bytes']:,}", f"<= {integ_glob['l20_29_v118_stored_bytes'] + L2029_SLACK:,}", 'PASS' if integ_glob['l20_29_pass'] else 'FAIL'],
        ['L20–29 extra bytes (10 x 196,608)', f"{integ_glob['l20_29_extra_bytes']:,}", f"<= {L2029_SLACK:,}", 'PASS' if integ_glob['l20_29_extra_bytes'] <= L2029_SLACK else 'FAIL'],
        ['layer stored cumulative / Mia budget', f"{integ_glob['layer_stored_bytes']:,} / {integ_glob['layer_budget_sum']:,}", f"slack {integ_glob['layer_final_slack']:,} B", 'PASS' if integ_glob['layer_final_slack'] >= 0 else 'FAIL'],
        ['total checkpoint file bytes', f"{integ_glob['total_file_bytes_all']:,} ({integ_glob['total_file_gib_all']:.3f} GiB)", '—', '—'],
        ['strict integrity wall s', f(integ_glob['verify_wall_s'], 1), '—', '—'],
        ['cal_long zero leakage', f"manifest {leak['manifest_sha256'][:12]}… flags all true", 'MANIFEST.json', 'PASS' if leak['manifest_zero_leakage'] else 'FAIL'],
        ['protected v113 MD5', pm['v113']['md5'], pm['v113']['expected_md5'], 'PASS' if pm['v113']['unchanged'] else 'FAIL'],
        ['protected v95 MD5', pm['v95']['md5'], pm['v95']['expected_md5'], 'PASS' if pm['v95']['unchanged'] else 'FAIL'],
        ['protected v118 snapshot', f"{snap['n_files']} files unchanged", 'exp119 snapshot', 'PASS' if snap['unchanged'] else 'FAIL'],
    ]
    tables.append(md_table(['integrity / budget check', 'measured (from results JSONL)', 'ceiling / expected', 'status'], rows,
                           'Step 1 — strict 40/40 disk-reload integrity, exact bytes, zero sidecar, zero-leakage, protected MD5s'))
    # Table 7: kernel parity + audit summary
    rows = []
    for r in moe_par:
        rows.append([r['layer'], p(r['rate'], 1), r['n_experts_group'], ','.join(str(x) for x in r['selected_expert_ids']),
                     f"{r['k']}/{r['L']}/{r['n_lut']}", f"{r['W_gu']}/{r['W_down']}",
                     f(r['cos'], 9), f"{r['rel_L2']:.2e}", f"{r['maxdiff']:.2e}", str(r['parity_ok']).lower()])
    tables.append(md_table(['layer', 'rate bpw', 'group E', 'selected expert ids', 'k/L/n_lut', 'W gu/down',
                            'cos', 'rel_L2', 'maxdiff', 'parity_ok'], rows,
                           'Step 1 — fused Top-8 MoE HIP kernel parity spot-check on v120 L20/L25'))
    rows = []
    for r in aud_sum:
        ar = [x for x in aud_rows if x['label'] == r['label']]
        rows.append([r['label'], r['logn'], r['n_functions'], sum(x['priv'] for x in ar), sum(x['spillV'] for x in ar),
                     sum(x['spillS'] for x in ar), f"{min(x['vgpr'] for x in ar)}–{max(x['vgpr'] for x in ar)}",
                     str(r['zero_spills_priv']).lower()])
    tables.append(md_table(['compiled kernel family', 'logn', 'functions', 'priv total', 'VGPR spill total',
                            'SGPR spill total', 'VGPR range', 'zero spills/priv'], rows,
                           'Step 1 — gemv_col256 HIP kernel resource audit (0 priv / 0 VGPR spills / 0 SGPR spills)'))
    # Table 8: Step 2 overall
    t_ov = teacher_full['overall']; m_ov = mia_full['overall']; v18_ov = v118_full['overall']; v20_ov = v120_full['overall']
    rows = []
    rows.append(['BF16 teacher', t_ov['assistant_tokens'], f(t_ov['bf16_ppl'], 4), p(t_ov['delta_ppl_pct'], 3),
                 f(t_ov['kl_nats_per_token'], 6), p(t_ov['top1_agreement_pct'], 3), '-'])
    for name, ov in [('Mia EXL3-v2-12GB', m_ov), ('WELQ v118 (v118 spine, cal512)', v18_ov), ('WELQ v120 (L20–29 cal_long requant)', v20_ov)]:
        red = 100.0 * (1.0 - ov['kl_nats_per_token'] / m_ov['kl_nats_per_token'])
        rows.append([name, ov['assistant_tokens'], f(ov['quant_ppl'], 4), p(ov['delta_ppl_pct'], 3),
                     f(ov['kl_nats_per_token'], 6), p(ov['top1_agreement_pct'], 3), p(red, 3)])
    tables.append(md_table(['model', 'assistant tokens', 'PPL', 'ΔPPL vs BF16 %', 'KL nats/tok', 'Top-1 %',
                            'KL reduction vs Mia %'], rows,
                           'Step 2 — full Mia-11 evaluation (160 conversations / 116,007 Qwen4 assistant tokens): overall'))
    # Table 9: per-domain
    t_by = {d['domain']: d for d in teacher_full['per_domain']}
    m_by = {d['domain']: d for d in mia_full['per_domain']}
    v18_by = {d['domain']: d for d in v118_full['per_domain']}
    v20_by = {d['domain']: d for d in v120_full['per_domain']}
    rows = []
    for dom in DOMAINS:
        t = t_by[dom]; m = m_by[dom]; a = v18_by[dom]; b = v20_by[dom]
        rows.append([dom, b['assistant_tokens'], f(t['bf16_ppl'], 4), f(m['quant_ppl'], 4), f(m['kl_nats_per_token'], 6),
                     p(m['top1_agreement_pct'], 3), f(a['quant_ppl'], 4), f(a['kl_nats_per_token'], 6),
                     f(b['quant_ppl'], 4), f(b['kl_nats_per_token'], 6), p(b['top1_agreement_pct'], 3),
                     sgn(b['kl_nats_per_token'] - m['kl_nats_per_token']), sgn(b['kl_nats_per_token'] - a['kl_nats_per_token']),
                     'yes' if b['kl_nats_per_token'] < m['kl_nats_per_token'] else 'no'])
    wins = sum(1 for dom in DOMAINS if v20_by[dom]['kl_nats_per_token'] < m_by[dom]['kl_nats_per_token'])
    rows.append(['OVERALL', v20_ov['assistant_tokens'], f(t_ov['bf16_ppl'], 4), f(m_ov['quant_ppl'], 4),
                 f(m_ov['kl_nats_per_token'], 6), p(m_ov['top1_agreement_pct'], 3),
                 f(v18_ov['quant_ppl'], 4), f(v18_ov['kl_nats_per_token'], 6),
                 f(v20_ov['quant_ppl'], 4), f(v20_ov['kl_nats_per_token'], 6), p(v20_ov['top1_agreement_pct'], 3),
                 sgn(v20_ov['kl_nats_per_token'] - m_ov['kl_nats_per_token']),
                 sgn(v20_ov['kl_nats_per_token'] - v18_ov['kl_nats_per_token']),
                 f"{wins}/11"])
    tables.append(md_table(['domain', 'tokens', 'BF16 PPL', 'Mia PPL', 'Mia KL', 'Mia Top-1 %', 'v118 PPL',
                            'v118 KL', 'v120 PPL', 'v120 KL', 'v120 Top-1 %', 'ΔKL vs Mia', 'ΔKL vs v118',
                            'v120 KL win vs Mia'], rows,
                           'Step 2 — full Mia-11 per-domain table (BF16 / Mia / v118 / v120; 160 conv, 116,007 tokens, 11 domains)'))
    # Table 10: Step2 gates
    kl_red = 100.0 * (1.0 - v20_ov['kl_nats_per_token'] / m_ov['kl_nats_per_token'])
    gates = [
        ('Overall KL <= 0.0838', '<= 0.0838', f(v20_ov['kl_nats_per_token'], 6), 'PASS' if v20_ov['kl_nats_per_token'] <= 0.0838 else 'FAIL'),
        ('Overall KL reduction vs Mia', '>=5% (10% stretch)', p(kl_red, 3) + '%', 'PASS' if kl_red >= 5.0 else 'FAIL'),
        ('Overall Top-1 > Mia', f"> {m_ov['top1_agreement_pct']:.3f}%", p(v20_ov['top1_agreement_pct'], 3) + '%', 'PASS' if v20_ov['top1_agreement_pct'] > m_ov['top1_agreement_pct'] else 'FAIL'),
        ('Per-domain KL wins vs Mia', '>= 10/11', f'{wins}/11', 'PASS' if wins >= 10 else 'FAIL'),
        ('Overall KL lower than v118', f"< {v18_ov['kl_nats_per_token']:.6f}", f(v20_ov['kl_nats_per_token'], 6), 'PASS' if v20_ov['kl_nats_per_token'] < v18_ov['kl_nats_per_token'] else 'FAIL'),
    ]
    tables.append(md_table(['Step 2 quality gate', 'requirement', 'v120 measured', 'status'], [[a, b, c, d] for a, b, c, d in gates],
                           'Step 2 — Phase 4G quality gates (honest PASS/FAIL)'))
    # ---------------- README assembly ----------------
    winner = gate['winner']; wq = pquant[winner]
    build_sum = dict(stored=sum(r['stored_bytes'] for r in build), extra=sum(r['extra_vs_v118'] for r in build),
                     wall=sum(r['wall_s'] for r in build), core=sum(r['expert_core_s'] for r in build))
    gate2_pass = all(x[3] == 'PASS' for x in gates)
    lines = []
    lines.append('# exp_opt120 — Phase 4G: cal_long sequential V2-Col256 L20–L29 requantization (v120)')
    lines.append('')
    lines.append(f'**Status (honest):** Step 0.2 proof gate **PASS** (winner **{winner}**, n_prior={int(wq["n_prior"])}); '
                 f'Step 1 v120 integrity/byte/kernel gates **PASS**; Step 2 quality gates **{"PASS" if gate2_pass else "FAIL"}** '
                 f'(v120 KL {f(v20_ov["kl_nats_per_token"],6)} vs Mia {f(m_ov["kl_nats_per_token"],6)}, '
                 f'Top-1 {p(v20_ov["top1_agreement_pct"],3)}% vs {p(m_ov["top1_agreement_pct"],3)}%, {wins}/11 domain wins).')
    lines.append('')
    lines.append('All Markdown tables below are generated exclusively by `exp_opt/exp_opt120/scripts/make_tables120.py` from '
                 '`exp_opt/exp_opt120/results/*.jsonl` with hard assertions (cell parity, `bit_error == 0.0`, exact byte budgets '
                 '`<= Mia 12GB`, zero leakage vs `welq/eval/MANIFEST.json`, protected MD5s/snapshot unchanged, '
                 'kernel parity/0 spills+priv, exact 116,007-token/11-domain parity).')
    lines.append('')
    lines.append('## Method / pipeline')
    lines.append('')
    lines.append('- **Calibration set:** reuse the zero-leakage exp119 `cal_long_qwen4` (512 windows: 256 long 2052–4090 '
                 '+ 256 TriMix 1024; 1,047,890 valid tokens; prompt/row/normalized-substring/8-word-shingle disjoint from '
                 f'`welq/eval/MANIFEST.json` SHA256 `{msha}`). Batching: 87 length-sorted right-padded batches, 1,051,731 padded tokens.')
    lines.append('- **Streaming:** exact BF16 hidden streams stored losslessly as split bytes (low byte raw + high byte '
                 'zstd(level=1, threads=4), ~1.5x); teacher prefix computed chunk-major on GPU and written once; X_q propagated '
                 'layer-major through v118/v120 packed layers. No approximation in the hidden-state path.')
    lines.append('- **Step 0.1:** Agentic Coding (10,422 tokens) per-layer `swap_L20..29` and band `gate_up`/`down` swaps '
                 'against Mia (exp119 forensic batching 6,000/4; v118 KL 0.226713, Mia 0.197408). Worst layer L*=25 '
                 '(v118 excess KL 0.005610 nats/token).')
    lines.append('- **Step 0.2:** cal_long `H_seq = 0.8 H_q + 0.2 H_t` captured at L*=25; R1 (n_prior=2048, same v118 rates) '
                 'vs R2 (n_prior=4096, error-proxy allocation of the same total upgrade units), spine copied unchanged. '
                 'Gate baseline uses eval batching (16,000/8): v118 Agentic KL 0.225530, v118 smoke KL 0.084489. Table also '
                 'shows deltas vs Step 0.1 forensic v118 KL 0.226713 for transparency.')
    lines.append('- **Step 1:** sequential real `V2-Col256` expert requantization of L20–L29 (`welq.quant.moe_quant.quantize_welq_batch`, '
                 'P4aB16 full-H BCD, blend05, `n_prior` from proof winner, `bit_error == 0.0`), v118 spine unchanged, zero sidecars, '
                 'each layer +1 free 2.5-bpw upgrade (+196,608 B; 10 units = 1,966,080 B <= 1,978,384 B slack).')
    lines.append('- **Step 2:** full 160-conversation / 116,007-token Mia-11 eval reusing cached BF16 teacher logprobs and '
                 'exp118 Mia/v118 full references.')
    lines.append('')
    lines.append('## Step 0.1 — attribution, allocation, coverage')
    lines.append('')
    lines.append(tables[0]); lines.append(tables[1])
    lines.append('## Step 0.2 — 1-layer requant proof and gate')
    lines.append('')
    lines.append(tables[2]); lines.append(tables[3])
    lines.append(f'Proof gate result: **{"PASS" if gate["pass_"] else "FAIL"}**, winner **{gate["winner"]}** '
                 f'(`n_prior={gate["winner_n_prior"]}, alloc={gate["winner_alloc"]}`); capture diag: counts_t sum '
                 f'{cap["counts_t_sum"]}, counts_q sum {cap["counts_q_sum"]}, nonzero {cap["counts_t_nonzero"]}/{cap["counts_q_nonzero"]}, '
                 f'Hq/Ht rel RMS gate_up {cap["hq_ht_gu_rel_rms"]}, down {cap["hq_ht_dn_rel_rms"]}, gdiag {cap["gdiag"]:.4f}. '
                 f'Per-expert RMS/norm-ratio diagnostics are saved in `results/proof_expert_rms120.jsonl` ({len(perms)} rows).')
    lines.append('')
    lines.append('## Step 1 — v120 rebuild, integrity, kernels')
    lines.append('')
    lines.append(f'Build total L20–L29 stored bytes **{integ_glob["l20_29_new_stored_bytes"]:,}** vs v118 '
                 f'**{integ_glob["l20_29_v118_stored_bytes"]:,}**; extra **{integ_glob["l20_29_extra_bytes"]:,} B** <= 1,978,384 B; '
                 f'per-layer wall sum {build_sum["wall"]:.1f} s (quant core {build_sum["core"]:.1f} s).')
    lines.append('')
    lines.append(tables[4]); lines.append(tables[5]); lines.append(tables[6])
    lines.append('## Step 2 — full Mia-11 evaluation')
    lines.append('')
    lines.append(f'v120 full eval wall {v120_full["wall_s"]:.1f} s, peak VRAM {v120_full["peak_vram_gib"]:.3f} GiB; '
                 f'Mia reference wall {mia_full["wall_s"]:.1f} s; v118 reference wall {v118_full["wall_s"]:.1f} s.')
    lines.append('')
    lines.append(tables[7]); lines.append(tables[8]); lines.append(tables[9])
    lines.append('## Reproduce')
    lines.append('')
    lines.append('Environment: `source exp_opt/exp_opt1/configs/baseline.env`, '
                 '`PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts"`, '
                 '`WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119`. Key scripts: '
                 '`step0_swaps120.py`, `analyze_step0_120.py`, `build_ngram120.py`, `step0_2_proof120.py`, '
                 '`proof_ckpt120.py`, `eval_variant120.py`, `build_layers120.py`, `finalize120.py`, '
                 '`kernel_parity120.py`, `audit_kernels120.py`, `eval_packed119.py` (full v120 eval), '
                 '`analyze_coverage120.py`, `collect_refs120.py`, `make_tables120.py`.')
    lines.append('')
    lines.append('Checkpoint: `exp_opt/exp_opt120/work/welq_qwen4_35b_12gb_v120/` (40/40 layers; protected v118 dir untouched). '
                 'No checkpoint edits to `welq/engine/qwen4_engine.py` were made in exp120.')
    lines.append('')
    out = '\n'.join(lines) + '\n'
    (EXP / 'README.md').write_text(out)
    print('wrote', EXP / 'README.md', 'bytes', len(out), 'tables', len(tables),
          'step2_gates_pass', gate2_pass, 'wins', wins, 'v120_kl', v20_ov['kl_nats_per_token'])

if __name__ == '__main__':
    main()
