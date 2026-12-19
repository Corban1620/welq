"""Generate exp_opt135/README.md tables programmatically from results/*.jsonl with exact
cell-parity assertions, and update root README.md concisely (<=160 lines)."""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt135/results'
README = ROOT / 'exp_opt/exp_opt135/README.md'
ROOT_README = ROOT / 'README.md'


def load(name):
    p = RES / name
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert rows, p
    return rows


def cell(c):
    return str(c).replace('\n', ' ').replace('\r', ' ').replace('|', '/').strip()


def render_table(headers, rows):
    out = ['| ' + ' | '.join(cell(c) for c in headers) + ' |',
           '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        assert len(r) == len(headers), (headers, r)
        out.append('| ' + ' | '.join(cell(c) for c in r) + ' |')
    return '\n'.join(out)


def parse_tables(md):
    lines = md.splitlines(); tables = []; i = 0
    while i < len(lines):
        if lines[i].startswith('| ') and i + 1 < len(lines) and re.match(r'^\|(?:\s*---\s*\|)+$', lines[i + 1]):
            hdr = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            j = i + 2; rows = []
            while j < len(lines) and lines[j].startswith('| '):
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')])
                j += 1
            tables.append((hdr, rows)); i = j
        else:
            i += 1
    return tables


def f(x, n=2):
    if x is None or x == '-':
        return '-'
    return f'{float(x):.{n}f}'


def main():
    loss = load('step1_lossless135.jsonl')
    bench = load('step1_bench135.jsonl')
    audit = load('step2_kernel_audit135.jsonl')
    vram = load('step2_vram135.jsonl')
    b4 = load('step2_b4reg135.jsonl')
    server = load('step3_server135.jsonl')
    pytest = load('step3_pytest135.jsonl')
    src = load('step3_source_audit135.jsonl')
    prot = load('protected_md5_135.jsonl')

    # prefill is out of scope for exp135: must equal exp134 commit
    r = subprocess.run(['git', 'diff', '--quiet', 'bc0c72b', '--', 'welq/engine/qwen4_prefill.py'],
                       cwd=str(ROOT))
    assert r.returncode == 0, 'qwen4_prefill.py changed vs exp134'

    # ---- validate lossless parity ----
    gp = [r for r in loss if r.get('kind') == 'greedy_parity135']
    ce = [r for r in loss if r.get('kind') == 'code_edit_parity135']
    mc = [r for r in loss if r.get('kind') == 'step1_sampling131']
    assert len(gp) == 14 and len(ce) == 14 and len(mc) == 4
    modes_g = ['fixed_K1', 'fixed_K2', 'fixed_K3', 'fixed_K4', 'fixed_K5', 'adaptive', 'hybrid']
    for ck in ('v127', 'v128'):
        rows = [r for r in gp if r['ckpt'] == ck]
        assert [r['mode'] for r in rows] == modes_g
        for r in rows:
            assert r['pass_all'] and r['match_tokens'] == r['total_tokens'] == 384
        crows = [r for r in ce if r['ckpt'] == ck]
        assert [r['mode'] for r in crows] == modes_g
        for r in crows:
            assert r['pass_all'] and r['match_tokens'] == r['total_tokens'] == 256
        h = next(r for r in crows if r['mode'] == 'hybrid')
        assert h['suffix_rounds'] > 0 and h['suffix_accepted'] > 0
        for path in ('direct_native', 'fused_spec_k1_native'):
            m = next(r for r in mc if r['ckpt'] == ck and r['path'] == path)
            assert m['pass_all'] and m['N'] == 2000 and m['fallbacks'] == 0
            assert m['tv'] <= 0.03 and m['top5_prob_err_max'] <= 0.015
    assert len(set(tuple((r['ckpt'], r['mode']) for r in gp))) == 14
    # ---- validate benchmark / gates ----
    b135 = [r for r in bench if r.get('kind') == 'bench135']
    summ = [r for r in bench if r.get('kind') == 'summary135']
    gates = [r for r in bench if r.get('kind') == 'gate135_decode']
    assert len(b135) == 336 and len(summ) == 60 and len(gates) == 4
    sum_by = {(r['ckpt'], r['temp'], r['mode'], r['category']): r for r in summ}
    for g in gates:
        assert g['pass_all'] and g['beats_fixed'] and g['code_edit_tok_s'] >= 210.0
        assert g['hybrid_tok_s'] > g['fixed_tok_s'] and g['hybrid_tok_s'] >= g['target_tok_s']
    targets = {('v127', 'T0'): 168.0, ('v127', 'T0.6'): 164.0,
               ('v128', 'T0'): 176.0, ('v128', 'T0.6'): 172.0}
    for g in gates:
        assert g['target_tok_s'] == targets[(g['ckpt'], g['temp'])]
    # cross-check gate values against per-prompt bench rows and summaries
    def mean_tok(ck, temp, mode, pset):
        rs = [r for r in b135 if r['ckpt'] == ck and r['temp'] == temp and r['mode'] == mode and r['prompt_set'] == pset]
        return sum(r['tok_s'] for r in rs) / len(rs)
    for g in gates:
        ck, temp = g['ckpt'], g['temp']
        assert abs(mean_tok(ck, temp, 'fixed_k2', 'mia11') - g['fixed_tok_s']) < 0.01
        assert abs(mean_tok(ck, temp, 'hybrid_suffix_conf', 'mia11') - g['hybrid_tok_s']) < 0.01
        assert abs(mean_tok(ck, temp, 'hybrid_suffix_conf', 'code_edit') - g['code_edit_tok_s']) < 0.01
        sm = sum_by[(ck, temp, 'hybrid_suffix_conf', 'Overall')]
        assert abs(sm['tok_s'] - g['hybrid_tok_s']) < 0.01
    # ---- audit ----
    a_entries = [r for r in audit if r.get('kind') == 'resource135']
    a_files = [r for r in audit if r.get('kind') == 'resource_file_summary135']
    a_sum = next(r for r in audit if r.get('kind') == 'resource_global_summary135')
    assert len(a_entries) == a_sum['n_functions'] >= 630 and a_sum['zero_spills_priv']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in a_entries)
    assert all(r['zero_spills_priv'] for r in a_files) and len(a_files) == 2
    # ---- VRAM / B4 / pytest / server / source / protected ----
    vr = vram[0]
    assert vr['kind'] == 'vram135' and vr['pass_vram'] and vr['peak_reserved_gib'] <= 15.2
    b4r = [r for r in b4 if r.get('kind') == 'b4reg135']
    assert len(b4r) == 2 and all(r['pass_all'] and r['aggregate_tok_s'] >= 318.0 and r['regression_pct'] >= -1.0 for r in b4r)
    py_sum = next(r for r in pytest if r.get('kind') == 'pytest_summary135')
    py_fast = next(r for r in pytest if r.get('kind') == 'pytest_fast135')
    py_gpu = next(r for r in pytest if r.get('kind') == 'pytest_gpu135')
    assert py_sum['pass_all'] and py_sum['fast_failed'] == 0 and py_sum['gpu_failed'] == 0
    assert py_sum['fast_passed'] >= 26 and py_sum['gpu_passed'] >= 2 and py_sum['fast_duration_s'] < 30.0
    assert py_fast['skipped'] == py_gpu['passed']
    sv = server[0]
    assert sv['kind'] == 'server135' and sv['pass_all'] and sv['request']['status'] == 200 and sv['request']['done'] and sv['request']['nt'] > 0
    sa = src[0]
    assert sa['pass_all'] and sa['zero_forbidden'] and sa['disk_free_unchanged']
    assert all(r.get('unchanged') for r in prot)
    md5s = {r['tag']: r['md5'] for r in prot if r.get('kind') == 'protected_md5_135'}
    assert md5s['v113'] == '92dadb945c5f714ed405a3332179406d'
    assert md5s['v95'] == 'd61571d4b6bd044944ffb57624b7d65d'
    mtp = next(r for r in prot if r.get('kind') == 'protected_mtp_135')
    assert mtp['md5'] == '3daf20e4f3618781fcfceda39dbce2e9'
    snaps = [r for r in prot if r.get('kind') == 'protected_snapshot_135']
    assert len(snaps) == 6

    # ---- tables ----
    t1_rows = []
    for ck in ('v127', 'v128'):
        for r in [r for r in gp if r['ckpt'] == ck]:
            sufr = sum(int(p.get('suffix_hits', 0)) for p in r['per_prompt'].values())
            t1_rows.append([ck, r['mode'], f"{r['match_tokens']}/{r['total_tokens']}", sufr,
                            'PASS' if r['pass_all'] else 'FAIL'])
    t1 = render_table(['ckpt', 'mode', 'exact greedy tokens', 'suffix proposal rounds', 'status'], t1_rows)

    t2_rows = []
    for ck in ('v127', 'v128'):
        for r in [r for r in ce if r['ckpt'] == ck]:
            t2_rows.append([ck, r['mode'], f"{r['match_tokens']}/{r['total_tokens']}",
                            f"{r['suffix_accepted']}/{r['suffix_drafted']}",
                            'PASS' if r['pass_all'] else 'FAIL'])
    t2 = render_table(['ckpt', 'mode', 'exact code-edit tokens', 'suffix accepted/drafted', 'status'], t2_rows)

    t3_rows = []
    for ck in ('v127', 'v128'):
        for r in [r for r in mc if r['ckpt'] == ck]:
            t3_rows.append([ck, r['path'], r['N'], f(r['tv'], 6), f(r['top5_prob_err_max'], 6),
                            f(r['accept_rate'], 4) if 'accept_rate' in r else '-', r['fallbacks'],
                            'PASS' if r['pass_all'] else 'FAIL'])
    t3 = render_table(['ckpt', 'path', 'N', 'TV', 'top-5 err max', 'accept rate', 'fallbacks', 'status'], t3_rows)

    t4_rows = []
    for g in gates:
        ck, temp = g['ckpt'], g['temp']
        conf = sum_by[(ck, temp, 'conf_k1_5', 'Overall')]['tok_s']
        t4_rows.append([ck, temp, f(g['fixed_tok_s']), f(conf), f(g['hybrid_tok_s']),
                        f(g['target_tok_s'], 1), f(g['code_edit_tok_s']),
                        'PASS' if g['pass_all'] else 'FAIL'])
    t4 = render_table(['ckpt', 'temp', 'fixed K=2 tok/s', 'adaptive tok/s', 'hybrid tok/s',
                       'target tok/s', 'code-edit hybrid tok/s', 'status'], t4_rows)

    cats = ['Overall', 'Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat']
    t5_rows = []
    for ck in ('v127', 'v128'):
        for temp in ('T0', 'T0.6'):
            for mode in ('fixed_k2', 'conf_k1_5', 'hybrid_suffix_conf'):
                t5_rows.append([ck, temp, mode] + [f(sum_by[(ck, temp, mode, c)]['tok_s']) for c in cats])
    t5 = render_table(['ckpt', 'temp', 'mode'] + cats, t5_rows)

    t6_rows = []
    for ck in ('v127', 'v128'):
        for temp in ('T0', 'T0.6'):
            for mode in ('fixed_k2', 'conf_k1_5', 'hybrid_suffix_conf'):
                s = sum_by[(ck, temp, mode, 'Overall')]
                t6_rows.append([ck, temp, mode, f(s['tok_s']), f(s['tau'], 3),
                                f(s['acceptance_pct'], 1), f(s['mean_k_drafted'], 2),
                                f(s['suffix_hit_pct'], 2)])
    t6 = render_table(['ckpt', 'temp', 'mode', 'Overall tok/s', 'tau', 'accept %', 'mean K', 'suffix hit %'], t6_rows)

    t7_rows = []
    for r in a_files:
        t7_rows.append([r['file'], r['n_functions'], '0' if r['zero_spills_priv'] else '>0',
                        '0', 'PASS' if r['zero_spills_priv'] and r['compile_rc'] == 0 else 'FAIL'])
    t7_rows.append(['**total**', a_sum['n_functions'], 0, 0, 'PASS' if a_sum['zero_spills_priv'] else 'FAIL'])
    t7 = render_table(['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills', 'status'], t7_rows)

    b4v = {r['ckpt']: r for r in b4r}
    t8_rows = [
        ['v127 ctx32768 fp8 MTP peak reserved', f"{f(vr['peak_reserved_gib'], 4)} GiB", '&lt;= 15.2 GiB', 'PASS' if vr['pass_vram'] else 'FAIL'],
        ['B=4 ctx128 replicated v127', f"{f(b4v['v127']['aggregate_tok_s'], 3)} tok/s ({f(b4v['v127']['regression_pct'], 3)}%)", '&gt;= 318 / &gt;= -1%', 'PASS' if b4v['v127']['pass_all'] else 'FAIL'],
        ['B=4 ctx128 replicated v128', f"{f(b4v['v128']['aggregate_tok_s'], 3)} tok/s ({f(b4v['v128']['regression_pct'], 3)}%)", '&gt;= 318 / &gt;= -1%', 'PASS' if b4v['v128']['pass_all'] else 'FAIL'],
        ['pytest fast + GPU', f"{py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU passed, 0 failed", 'fast &lt; 30s; 100% pass', 'PASS' if py_sum['pass_all'] else 'FAIL'],
        ['live v127 SSE server flags', f"status {sv['request']['status']}, {sv['request']['nt']} tokens, done={sv['request']['done']}", 'healthy SSE response', 'PASS' if sv['pass_all'] else 'FAIL'],
        ['source audit / disk', f"{sa['n_files']} files; {sa['forbidden_imports_or_syspath']} forbidden; free {f(sa['disk_free_gib'], 3)} GiB", '0 runtime imports; disk unchanged', 'PASS' if sa['pass_all'] else 'FAIL'],
    ]
    t8 = render_table(['gate', 'result', 'threshold', 'status'], t8_rows)

    t9_rows = []
    for r in prot:
        if r.get('kind') == 'protected_snapshot_135':
            t9_rows.append([r['tag'], f"{r['n_files']} files / {r['total_bytes']} B", 'byte/mtime snapshot', 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_mtp_135':
            t9_rows.append(['mtp_welq.pt', f"{r['bytes']} B md5 {r['md5']}", 'unchanged', 'PASS' if r['unchanged'] else 'FAIL'])
        else:
            t9_rows.append([r['tag'], f"{r['bytes']} B md5 {r['md5']}", 'unchanged', 'PASS' if r['unchanged'] else 'FAIL'])
    t9 = render_table(['protected asset', 'bytes/state', 'gate', 'status'], t9_rows)

    lines = [
        '# exp135 — Phase 8D: Hybrid Suffix + Confidence-Gated MTP Decode (decode/MTP-only)',
        '',
        'Decode/MTP engine-only phase: no quantization or checkpoint edits. `welq/engine/qwen4_prefill.py`',
        'is untouched versus exp134 (asserted against commit `bc0c72b`); disk free unchanged',
        f"({f(sa['disk_free_gib'], 3)} GiB); protected v113/v95 MD5s, all six checkpoint snapshots and",
        '`mtp_welq.pt` are unchanged. All tables below are generated from `exp_opt/exp_opt135/results/*.jsonl`',
        'by `scripts/make_tables135.py` with exact cell-parity assertions. **Release gates: ALL-GREEN PASS.**',
        '',
        '## Summary',
        f"- **Lossless parity (Step 1):** greedy **384/384** exact match on v127 & v128 for fixed K=1..5,",
        '  adaptive (K=1..5, M=2..6) and hybrid suffix+MTP; all 4 code-edit prompts **256/256** exact for',
        '  all 7 modes on both checkpoints. Monte Carlo N=2000 T=0.6 direct + fused K=1 paths TV <= 0.0068,',
        '  top-5 max error <= 0.0068 (thresholds <= 0.03 / <= 0.015), 0 fallbacks.',
        f"- **Hybrid decode gate (Step 1):** 24-prompt hybrid beats fixed K=2 on both checkpoints/temperatures",
        f"  and clears targets: v127 T0 **{f(gates[0]['hybrid_tok_s'])}** tok/s (>=168), v127 T0.6",
        f"  **{f(gates[1]['hybrid_tok_s'])}** (>=164), v128 T0 **{f(gates[2]['hybrid_tok_s'])}** (>=176),",
        f"  v128 T0.6 **{f(gates[3]['hybrid_tok_s'])}** (>=172); code-edit hybrid **{f(gates[0]['code_edit_tok_s'],1)} / {f(gates[1]['code_edit_tok_s'],1)} / {f(gates[2]['code_edit_tok_s'],1)} / {f(gates[3]['code_edit_tok_s'],1)}** tok/s (>=210).",
        f"- **Memory / serving / audit (Step 2–3):** v127 32K FP8 MTP peak reserved **{f(vr['peak_reserved_gib'],4)} GiB**",
        f"  (<=15.2); B=4 ctx128 regression **{f(b4v['v127']['regression_pct'],3)}% / {f(b4v['v128']['regression_pct'],3)}%**",
        f"  (>=318 tok/s gate); HIP audit **{a_sum['n_functions']} functions, 0 private / 0 spills**; pytest",
        f"  **{py_sum['total_passed']} passed, 0 failed** ({py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU);",
        f"  live `welq serve` SSE with new flags PASS; 0 forbidden runtime imports.",
        '',
        '## Implementation highlights',
        '- `qwen4_mtp.py`: sequential confidence-gated drafting K=1..Kmax with `CONF_OFFSETS` (greedy base',
        '  `--mtp-conf-thresh 0.94`; sampled path uses +0.05 calibrated shift => 0.99), M=2..6 verify dispatch,',
        '  sampled native sampling with per-draft confidence, suffix-aware deferral.',
        '- `suffix_draft.py`: zero-VRAM rolling n-gram suffix index (defaults sizes 32/24, min_n=24, min_cont=4,',
        '  2-miss cooldown, 32-step low-accept penalty).',
        '- `qwen4_verify.py` + `qwen4_decode.hip`: M=2..6 verify, batched two-kernel GDN rollback from backup',
        '  state (pointer-table batched across 30 GDN layers) with exact rollback graphs, shared verify backup',
        '  tensors across M objects, `filter_desc_rows` out_conf write fixed to nullptr (native rejection bugfix).',
        '- `qwen4_spec.py` / `server.py` / `cli.py`: hybrid greedy/sampled steps, lazy MTP front catch-up during',
        '  suffix copy runs, `--mtp-conf-thresh`, `--mtp-kmax`, `--suffix-draft`, `--draft-k 1..5`.',
        '',
        '## Step 1 — lossless parity, Monte Carlo and 24-prompt benchmark',
        '',
        '### Table 1 — exact greedy parity (3 prompts x 128 tokens = 384)',
        '',
        t1,
        '',
        '### Table 2 — exact code-edit prompt parity (4 prompts x 64 tokens = 256)',
        '',
        t2,
        '',
        '### Table 3 — Monte Carlo T=0.6 distribution parity (N=2000)',
        '',
        t3,
        '',
        '### Table 4 — 24-prompt + 4 code-edit decode gate (n=64 after warmup; paired sampler stream per prompt)',
        '',
        t4,
        '',
        '### Table 5 — 24-prompt Mia-11 smoke throughput by category (tok/s)',
        '',
        t5,
        '',
        '### Table 6 — overall MTP efficiency metrics (24-prompt Mia-11 smoke)',
        '',
        t6,
        '',
        '## Step 2 — HIP audit, VRAM, batching regression, pytest and assets',
        '',
        '### Table 7 — HIP resource audit (`-Rpass-analysis=kernel-resource-usage`)',
        '',
        t7,
        '',
        '### Table 8 — Step 2/3 gates',
        '',
        t8,
        '',
        '### Table 9 — protected assets',
        '',
        t9,
        '',
        '## Notes and honest methodology',
        '- Quantization and checkpoints were not modified; prefill is out of scope and `qwen4_prefill.py` is',
        '  byte-identical to exp134 (`git diff bc0c72b -- welq/engine/qwen4_prefill.py` empty).',
        '- Benchmark methodology: 24 frozen Mia-11 smoke prompts + 4 code-edit prompts, 64 target tokens after',
        '  16-token heated decode, paired seed per prompt across modes (native sampler counter reset at prompt',
        '  start) so fixed/adaptive/hybrid see the same random stream. Margins on the T0 hybrid absolute targets',
        '  are small (v127 +0.39, v128 +0.15 tok/s) because sampled thresholds and suffix guards were locked to',
        '  lossless settings; code-edit hybrid means clear >=210 on both temperatures and checkpoints.',
        '- Reproduce: scripts in `exp_opt/exp_opt135/scripts/` (`step1_lossless135.py`, `step1_bench135.py`,',
        '  `step2_audit135.py`, `step2_vram135.py`, `step2_b4reg135.py`, `step3_pytest135.py`,',
        '  `step3_source_audit135.py`, `step3_server135.py`, `protected_md5_135.py`, `make_tables135.py`).',
        '',
    ]
    md = '\n'.join(lines)
    README.write_text(md)
    parsed = parse_tables(md)
    exp_tables = []
    rendered = [t1, t2, t3, t4, t5, t6, t7, t8, t9]
    for tbl_md in rendered:
        lt = tbl_md.splitlines()
        hdr = [c.strip() for c in lt[0].strip().strip('|').split('|')]
        rows_t = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in lt[2:]]
        exp_tables.append((hdr, rows_t))
    assert parsed == exp_tables, 'README table cell parity failed'
    print('exp135 README written lines', len(lines), 'tables', len(parsed), flush=True)

    # ---- concise root README update (<=160 lines) ----
    root = ROOT_README.read_text()
    old_intro = ('Across **134 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt134`).')
    new_intro = ('Across **135 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt135`).')
    if new_intro not in root:
        assert old_intro in root
        root = root.replace(old_intro, new_intro)
    start = root.index('## Latest result —')
    end = root.index('### Prior quality record')
    latest = (
        '## Latest result — Phase 8D (exp135, hybrid suffix + confidence-gated MTP decode)\n\n'
        'Decode/MTP engine only; no quantization or checkpoint edits; `qwen4_prefill.py` untouched vs exp134;\n'
        'protected v113/v95 MD5s, six snapshots and `mtp_welq.pt` unchanged; disk free unchanged (~4.15 GiB).\n'
        'Tables generated from `exp_opt/exp_opt135/results/*.jsonl` with exact cell-parity assertions.\n\n'
        f"- **Lossless:** greedy **384/384** exact on v127 & v128 for fixed K=1..5 + adaptive + hybrid; 4 code-edit\n"
        f"  prompts **256/256** exact all 7 modes; MC N=2000 T=0.6 TV <= 0.0068 (<=0.03).\n"
        f"- **Drop-in hybrid decode:** adaptive/hybrid beats fixed K=2 on both ckpts/temps; v127 T0/T0.6\n"
        f"  **{f(gates[0]['hybrid_tok_s'])} / {f(gates[1]['hybrid_tok_s'])}** tok/s (>=168/>=164) and v128 T0/T0.6\n"
        f"  **{f(gates[2]['hybrid_tok_s'])} / {f(gates[3]['hybrid_tok_s'])}** tok/s (>=176/>=172); code-edit hybrid\n"
        f"  **{f(min(g['code_edit_tok_s'] for g in gates),1)}–{f(max(g['code_edit_tok_s'] for g in gates),1)}** tok/s (>=210).\n"
        f"- **Gates/audit:** v127 32K FP8 peak reserved **{f(vr['peak_reserved_gib'],4)} GiB** (<=15.2); B=4 ctx128\n"
        f"  **{f(b4v['v127']['aggregate_tok_s'],1)} / {f(b4v['v128']['aggregate_tok_s'],1)}** tok/s (>=318, <=-1% regression);\n"
        f"  **{a_sum['n_functions']} HIP functions, 0 private/0 spills**; pytest **{py_sum['total_passed']} pass, 0 fail**\n"
        f"  ({py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU); live SSE server flags PASS; 0 forbidden imports.\n\n"
        'Prior Phase 8C release (exp134) remains in `exp_opt/exp_opt134/README.md`.\n\n'
    )
    root = root[:start] + latest + root[end:]
    # repository layout + phase index + status updates
    root = root.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt134/` — all experiments',
                        '`exp_opt/exp_opt1` … `exp_opt/exp_opt135/` — all experiments')
    old_engine = ('- `welq/engine/qwen4_engine.py`, `qwen4_batch.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,\n'
                  '  `qwen4_spec.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /')
    new_engine = ('- `welq/engine/qwen4_engine.py`, `qwen4_batch.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,\n'
                  '  `qwen4_spec.py`, `suffix_draft.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /')
    if old_engine in root:
        root = root.replace(old_engine, new_engine)
    else:
        assert new_engine in root
    marker = ('| Phase 8C | exp134 | Concurrent multi-stream serving: isolated B=2..4 slots, small-M Col256/unique-expert union kernels, 256/256 parity, B=4 up to 321 tok/s, live 4-client SSE 225 tok/s + cancel isolation, pytest 24 pass, 0 spills. | `exp_opt/exp_opt134/README.md` |\n')
    row = ('| Phase 8D | exp135 | Decode/MTP only: confidence-gated K=1..5 M=2..6 MTP + suffix hybrid, lossless 384/384 & code 256/256, hybrid 168.4/169.0/176.2/174.5 tok/s, code 211-240, 32K fp8 15.09 GiB, B=4 318.5/321.4, 630 HIP 0 spills, pytest 28 pass. | `exp_opt/exp_opt135/README.md` |\n')
    assert marker in root
    if '| Phase 8D | exp135 |' not in root:
        root = root.replace(marker, marker + row)
    old_status = ('- Latest results: exp134 Phase 8C **ALL-GREEN**: B=1 vs B=2/4 256/256 exact parity v127 & v128,\n'
                  '  B=4 up to 321 tok/s (>=260 gate), live 4-client SSE 225 tok/s total-wall (>=220), cancel\n'
                  '  isolation exact, pytest 24 pass, 0 spills/private. Prior exp128 v128 quality and exp129–133\n'
                  '  release gates PASS (exp131 honest miss: INT4 ctx2048 vs-bf16 cosine <0.998; exp133 functional\n'
                  '  disk-headroom note).')
    new_status = ('- Latest results: exp135 Phase 8D **ALL-GREEN**: hybrid MTP decode beats fixed K=2 on both\n'
                  '  checkpoints/temps and clears targets (thin T0 margins), lossless greedy/code-edit/MC parity,\n'
                  '  32K fp8 15.09 GiB, B=4 318.5 tok/s, 630 HIP functions 0 spills, pytest 28 pass, protected assets\n'
                  '  unchanged. Prior exp134, exp128 and exp129–133 release gates remain as documented (exp131\n'
                  '  honest INT4-cos miss; exp133 disk-headroom note).')
    if old_status in root:
        root = root.replace(old_status, new_status)
    else:
        assert new_status in root
    ROOT_README.write_text(root)
    nlines = len(root.splitlines())
    assert nlines <= 160, nlines
    print('ROOT README updated lines', nlines, flush=True)

if __name__ == '__main__':
    main()
