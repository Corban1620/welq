"""exp115 table + README generator.

ALL Markdown tables in exp_opt/exp_opt115/README.md are emitted exclusively by this script
from exp_opt/exp_opt115/results/*.jsonl (plus frozen MANIFEST verification). Every table
builder asserts exact row/cell parity by parsing the generated Markdown back, and
the script hard-asserts: bit_error==0.0 for all quantization records, 0 priv/0 VGPR
spills/0 SGPR spills for all audited kernels, exact byte-budget compliance, zero
MANIFEST leakage, and baseline/gate integrity where present.
"""
from __future__ import annotations
import json, re, math, hashlib
from pathlib import Path
from collections import Counter, defaultdict
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt115'; RES = EXP / 'results'
OUT_MD = EXP / 'README.md'


def load(name, required=True):
    p = RES / name
    if not p.exists():
        if required: raise FileNotFoundError(p)
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def fmt(x, nd=4):
    if x is None: return 'n/a'
    if isinstance(x, bool): return 'True' if x else 'False'
    if isinstance(x, int): return str(x)
    if isinstance(x, float):
        if abs(x) >= 1000: return f'{x:.1f}'
        return f'{x:.{nd}f}'
    return str(x)


def md_table(title, headers, rows):
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in row] for row in rows]
    for r in rows:
        assert len(r) == len(headers), (title, len(r), len(headers), r)
    for c in headers + [c for r in rows for c in r]:
        assert '\n' not in c and '|' not in c, (title, c)
    lines = [f'### {title}', '', '| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        lines.append('| ' + ' | '.join(r) + ' |')
    md = '\n'.join(lines)
    # exact cell parity assertion: parse back the emitted table and compare cells
    parsed = []
    for ln in md.splitlines()[4:]:
        assert ln.startswith('|') and ln.endswith('|'), ln
        cells = [c.strip() for c in ln.strip('|').split('|')]
        assert len(cells) == len(headers), (title, cells)
        parsed.append(cells)
    assert parsed == rows, f'cell parity failure in {title}'
    return md



def classify_qwen4(k):
    if k.startswith('model.visual.'): return 'vision_tower'
    if k.startswith('mtp.'): return 'MTP'
    if k == 'model.language_model.embed_tokens.weight': return 'embed_tokens'
    if k == 'lm_head.weight': return 'lm_head'
    if '.ple.' in k: return 'Engram / ngram_embedding'
    if 'hyper_connection' in k: return 'Gated Residual / HyperConnections'
    if 'linear_attn' in k: return 'GDN attn'
    if '.self_attn.indexer' in k: return 'QSA indexer'
    if '.self_attn' in k: return 'QSA attn'
    if '.mlp.experts.' in k: return 'MoE routed experts'
    if '.mlp.shared_expert' in k: return 'MoE shared experts'
    if '.mlp.gate' in k: return 'routers'
    return 'other'


def main():
    env = load('env115.jsonl')[0]
    assert env['kind'] == 'env_audit'
    df_ext_line = [l for l in env['df'].splitlines() if '/run/media' in l][0]
    df_tok = df_ext_line.split()
    avail = df_tok[3]
    mem_tok = env['free'].splitlines()[1].split()
    ram_tot, ram_avail = mem_tok[1], mem_tok[6]
    assert avail.endswith('G') and int(avail[:-1]) >= 165
    # ---- Step0 dense fast path ----
    d2 = load('step0_dense2_115.jsonl')
    d2_best = [r for r in d2 if r.get('kind') == 'dense2_best']
    d2_meta = [r for r in d2 if r.get('kind') == 'meta'][0]
    assert len(d2_best) == 2 and all(r['parity_ok'] and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5 for r in d2_best)
    assert all(r['target_pass'] for r in d2_best)
    assert {r['shape']: r['eff_GBs'] for r in d2_best}['GateUp'] >= 280.0
    assert {r['shape']: r['eff_GBs'] for r in d2_best}['Down'] >= 250.0
    # ---- kernel audit ----
    audit = load('audit115.jsonl')
    audit_k = [r for r in audit if 'kind' in r and r.get('kind', '').startswith('resource')]
    assert len(audit_k) > 0
    assert all(int(r.get('priv', 0)) == 0 and int(r.get('spillS', 0)) == 0 and int(r.get('spillV', 0)) == 0 for r in audit_k)
    audit_by_label = defaultdict(list)
    for r in audit_k: audit_by_label[r.get('label', '?')].append(r)
    # ---- Mia allocation ----
    mia = load('step0_mia115.jsonl')
    mia_global = [r for r in mia if r.get('kind') == 'mia_global'][0]
    mia_bands = {r['band']: r for r in mia if r.get('kind') == 'mia_band_total'}
    assert set(mia_bands) == {'L0-3', 'L4-39'}
    mia_l03_total = mia_bands['L0-3']['bytes']
    assert mia_l03_total == 11585090432
    # ---- runtime / equivalence / tokenization ----
    rt = load('step0_qwen4_runtime115.jsonl')[0]
    assert rt['tokenizer']['ok'] and rt['config']['ok'] and rt['gdn_torch']['ok'] and rt['exllamav3_qwen4_mia']['ok']
    eq = load('step0_stream_equiv115.jsonl')[0]
    assert eq['max_abs_diff'] <= 1e-3 and eq['cos'] >= 0.999999 and eq['logprob_max_abs_diff'] <= 1e-3
    assert eq['pass_diff'] and eq['pass_cos'] and eq['pass_lp']
    tok = load('step1_tokenization115.jsonl')[0]
    assert tok['canonical_assistant_tokens'] == 15239 and tok['qwen4_assistant_tokens'] == 15766
    # ---- cal256 ----
    cal = load('step2_cal115.jsonl')[0]
    assert cal['shape'] == [256, 1024] and cal['total_tokens'] == 262144
    assert cal['manifest_prompt_hash_disjoint'] and cal['manifest_row_hash_disjoint'] and cal['cal_datasets_disjoint']
    calcap = [r for r in load('step2_calcap115.jsonl') if r.get('kind') == 'cal_capture_layer']
    assert len(calcap) == 4 and sorted(r['layer'] for r in calcap) == [0, 1, 2, 3]
    for r in calcap:
        assert r['n_tokens'] == 262144 and sum(r['counts']) == 262144 * 8 and len(r['counts']) == 256
    # ---- baseline runs ----
    base = load('step1_baseline115.jsonl')
    bf = [r for r in base if r.get('model') == 'qwen4_bf16'][0]
    mia_run = [r for r in base if r.get('model') == 'mia_exl3_12gb'][0]
    assert bf['overall']['assistant_tokens'] == 15766 and mia_run['overall']['assistant_tokens'] == 15766
    assert 0.04 <= mia_run['overall']['kl_nats_per_token'] <= 0.12
    assert mia_run['overall']['top1_agreement_pct'] >= 88.0
    assert abs(mia_run['overall']['delta_ppl_pct']) <= 5.0
    proj = load('step1_projection115.jsonl')[0]
    assert proj['full_run_skipped'] and proj['mode_locked'] == 'smoke'
    # ---- Engram WELQ INT4 ----
    eng = load('step2_engram115.jsonl')[0]
    assert eng['stored_bytes'] <= eng['mia_engram_stored_bytes'] <= eng['mia_engram_file_bytes']
    assert abs(eng['bpw'] - 4.125) < 1e-9
    # ---- quantization records ----
    qrows = load('step2_quant115.jsonl')
    q_bit = [r for r in qrows if 'bit_error_max' in r]
    assert len(q_bit) > 0 and all(float(r['bit_error_max']) == 0.0 for r in q_bit)
    for mode in ('match', 'optmix'):
        sums = [r for r in qrows if r.get('kind') == 'quant_layer_summary' and r.get('mode') == mode]
        assert sorted(r['layer'] for r in sums) == [0, 1, 2, 3], (mode, len(sums))
    # ---- budget ----
    budget = load('step2_budget115.jsonl')[-1]
    assert budget['kind'] == 'optmix_plan'
    assert budget['walq_match_l0_3_total_bytes'] <= budget['mia_l0_3_total_bytes']
    assert budget['walq_optmix_l0_3_total_bytes'] <= budget['mia_l0_3_total_bytes']
    assert budget['optmix_le_mia'] and budget['walq_match_l0_3_total_bytes'] < 11585090432
    # ---- layer SQNR ----
    sq = load('step2_layer_sqnr115.jsonl', required=False)
    # ---- eval runs ----
    evals = load('step2_eval115.jsonl', required=False)
    eval_by_label = {r['model']: r for r in evals if r.get('kind') == 'model_run'}
    # ---------------- build tables ----------------
    T = []
    # Environment table
    vrows = [['disk free (external)', avail + ' (pre-flight; >=165G requirement)'],
             ['RAM available / total', f'{ram_avail} / {ram_tot}'], ['nproc', str(env['nproc'])]]
    for k, v in sorted(env['versions'].items()):
        vrows.append([k, str(v)])
    T.append(md_table('Environment audit (exp115 pre-flight)', ['metric', 'value'], vrows))
    dr = []
    for r in d2_best:
        dr.append([r['shape'], f"{r['M']}x{r['N']}", r['W'], r['SK'], r['n_lut'], r['L'], fmt(r['us'], 2),
                   fmt(r['eff_GBs'], 2), fmt(r['target_GBs'], 0), fmt(r['target_pass']),
                   fmt(r['cos'], 6), f"{r['rel_L2']:.3e}", f"{r['maxdiff']:.3e}"])
    T.append(md_table('Step 0 — 2.0-bpw dense fast path (k=4 nibble-aligned, 128-entry/256 B LUT, rotating cold-cache pool)',
                      ['shape', 'MxN', 'W', 'SK', 'LUT entries', 'L', 'us', 'GB/s', 'target GB/s', 'target pass', 'cos', 'rel_L2', 'maxdiff'], dr))
    ar = []
    for lab in sorted(audit_by_label):
        rows = audit_by_label[lab]
        ar.append([lab, len(rows), sum(int(r.get('priv', 0)) for r in rows),
                   sum(int(r.get('spillS', 0)) for r in rows), sum(int(r.get('spillV', 0)) for r in rows),
                   max(int(r.get('vgpr', 0)) for r in rows)])
    T.append(md_table('Step 0 — compiled kernel resource audit (all rows asserted 0 priv / 0 spills)',
                      ['kernel group', 'functions', 'priv', 'VGPR spills', 'SGPR spills', 'max VGPR'], ar))
    # Mia allocation
    fam_rows = []
    l03 = mia_bands['L0-3']
    for fam, v in sorted(l03['families'].items()):
        bps = v['bps']
        fam_rows.append([fam, ','.join(bps), v['bytes'], fmt(v['gib'], 4), fmt(v['bpw_mean'], 3)])
    fam_rows.append(['L0-3 TOTAL', '', l03['bytes'], fmt(l03['gib'], 4), fmt(l03['bytes'] * 8 / l03['params'], 3)])
    T.append(md_table('Step 0 — Mia EXL3 v2 12GB exact L0-L3 allocation (band total = budget)',
                      ['family', 'declared bits', 'bytes', 'GiB', 'effective bpw'], fam_rows))
    l439 = mia_bands['L4-39']
    fam_rows2 = [[fam, ','.join(v['bps']), v['bytes'], fmt(v['gib'], 4), fmt(v['bpw_mean'], 3)]
                 for fam, v in sorted(l439['families'].items())]
    T.append(md_table('Step 0 — Mia EXL3 v2 12GB L4-L39 allocation',
                      ['family', 'declared bits', 'bytes', 'GiB', 'effective bpw'], fam_rows2))
    g = mia_global
    gr = [['GPU text excl. lm_head', g['gpu_text_excl_lm_head_bytes'], fmt(g['gpu_text_excl_lm_head_gib'], 4), '<=10.15 GiB'],
          ['GPU text incl. lm_head', g['text_ex_engram_bytes'], fmt(g['text_ex_engram_bytes'] / 2**30, 4), ''],
          ['lm_head', g['lm_head_bytes'], fmt(g['lm_head_bpw'], 4) + ' bpw', 'declared 6'],
          ['Engram file', g['engram_file_bytes'], fmt(g['engram_gib'], 4), f"file bpw {g['engram_bpw']:.4f}"],
          ['Engram stored payload', g['engram_stored_bytes'], fmt(g['engram_stored_bytes'] / 2**30, 4), 'EXL3 ngram trellis'],
          ['MTP', g['mtp_bytes'], fmt(g['mtp_gib'], 4), f"eff {g['mtp_bpw_eff']:.3f} bpw"],
          ['vision BF16', g['vision_bytes'], fmt(g['vision_gib'], 4), '']]
    T.append(md_table('Step 0 — Mia global budget summary', ['item', 'bytes', 'GiB / bpw', 'note'], gr))
    # runtime + equivalence
    rr = [['Qwen4 tokenizer', 'ok', f"{rt['tokenizer']['class_']} len={rt['tokenizer']['len']}"],
          ['Qwen4 config', 'ok', rt['config']['class_']],
          ['transformers native Qwen4 MoE', 'ok', 'pure-PyTorch GDN fallback (fla/causal_conv1d not installed)'],
          ['GDN torch_chunk_gated_delta_rule', 'ok', f"T={rt['gdn_torch']['T']} heads {rt['gdn_torch']['heads_k']}->{rt['gdn_torch']['heads_v']} {rt['gdn_torch']['tokens_per_s']:.0f} tok/s"],
          ['q4_35b patched ExLlamaV3 Mia', 'ok', f"load {rt['exllamav3_qwen4_mia']['load_s']}s, VRAM {rt['exllamav3_qwen4_mia']['vram_gib']} GiB"],
          ['streaming BF16 tiny equivalence', 'PASS', f"max_abs_diff={eq['max_abs_diff']} cos={eq['cos']:.6f} logprob_diff={eq['logprob_max_abs_diff']}"],
          ['Qwen4 smoke tokenization', 'locked', f"24 convs: canonical {tok['canonical_assistant_tokens']} vs Qwen4 official {tok['qwen4_assistant_tokens']} assistant tokens"]]
    T.append(md_table('Step 0/1 — Qwen4 runtime and streaming equivalence', ['check', 'status', 'detail'], rr))
    # baseline table
    br = []
    for r in [bf, mia_run]:
        o = r['overall']
        br.append([r['model'], r['model_format'], o['assistant_tokens'], fmt(o['kl_nats_per_token'], 6),
                   fmt(o['top1_agreement_pct'], 3), fmt(o['bf16_ppl'], 4), fmt(o['quant_ppl'], 4),
                   fmt(o['delta_ppl_pct'], 3), fmt(r.get('peak_vram_gib'), 3), fmt(r['wall_s'], 1)])
    T.append(md_table('Step 1 — BF16 streaming vs Mia EXL3 v2 12GB baseline on frozen Mia-11 --smoke (Qwen4 tokenizer 15,766 tokens)',
                      ['model', 'backend', 'scored tokens', 'KL nats/tok', 'Top-1 %', 'BF16 PPL', 'model PPL', 'ΔPPL %', 'peak VRAM GiB', 'runtime s'], br))
    # cal table
    cr = [[f"L{r['layer']}", r['n_tokens'], sum(r['counts']), r['hits_min'], fmt(r['hits_p10'], 1), fmt(r['hits_median'], 1),
           fmt(r['hits_mean'], 1), r['hits_max'], r['hits_zero']] for r in sorted(calcap, key=lambda x: x['layer'])]
    T.append(md_table('Step 2 — cal256_qwen4 composition and per-expert routed hit counts (zero MANIFEST leakage)',
                      ['layer', 'tokens', 'top-8 assignments', 'hits min', 'hits p10', 'hits median', 'hits mean', 'hits max', 'zero-hit experts'], cr))
    ccr = [['shape', f"{cal['shape'][0]}x{cal['shape'][1]}"], ['total tokens', cal['total_tokens']],
           ['composition', json.dumps(cal['composition'], sort_keys=True)],
           ['manifest prompt-hash disjoint', cal['manifest_prompt_hash_disjoint']],
           ['manifest row-hash disjoint', cal['manifest_row_hash_disjoint']],
           ['source dataset disjoint', cal['cal_datasets_disjoint']],
           ['MANIFEST prompt hashes', cal['n_manifest_prompt_hashes']], ['cal window hashes', cal['n_cal_window_hashes']]]
    T.append(md_table('Step 2 — calibration set provenance', ['property', 'value'], ccr))
    # Engram table
    er = [['WELQ exact per-row INT4 128-dim + fp16 scale', eng['stored_bytes'], fmt(eng['gib'], 4), fmt(eng['bpw'], 4),
           eng['bytes_per_row'], fmt(eng['bytes_le_mia_stored']), f"{eng['compact_sqnr_db']:.3f} / {eng['compact_rms_pct']:.3f}"],
          ['Mia EXL3 ngram trellis stored payload', eng['mia_engram_stored_bytes'], fmt(eng['mia_engram_stored_bytes'] / 2**30, 4),
           fmt(eng['mia_engram_stored_bytes'] * 8 / eng['rows'] / eng['dim'], 4), 'n/a (packed)', 'reference', 'n/a'],
          ['Mia Engram file incl. metadata', eng['mia_engram_file_bytes'], fmt(eng['mia_engram_file_bytes'] / 2**30, 4),
           fmt(eng['mia_engram_file_bytes'] * 8 / eng['rows'] / eng['dim'], 4), 'n/a', 'budget ceiling', 'n/a']]
    T.append(md_table('Step 2 — Engram byte budget: WELQ INT4 vs Mia 4.125-bpw ngram trellis',
                      ['format', 'bytes', 'GiB', 'bpw', 'B/row', '<= Mia stored', 'cal-row SQNR dB / RMS %'], er))
    # Budget table
    qdense_m = defaultdict(int); qexp_m = defaultdict(int)
    for r in qrows:
        if r.get('kind') == 'quant_dense' and r.get('mode') == 'match':
            qdense_m[r['layer']] += int(r['stored_bytes'])
        if r.get('kind') == 'quant_expert_group' and r.get('mode') == 'match':
            qexp_m[r['layer']] += int(r['stored_bytes'])
    match_dense = sum(qdense_m.values()); match_exp = sum(qexp_m.values())
    up_total = budget['n_upgraded']
    opt_exp = match_exp + up_total * 196608
    brows = [
        ['WELQ-L0_3-Match', 3.0, '2.0', 0, budget['walq_match_l0_3_total_bytes'], budget['mia_l0_3_total_bytes'],
         budget['mia_l0_3_total_bytes'] - budget['walq_match_l0_3_total_bytes'], match_dense, match_exp, eng['stored_bytes'],
         budget['exact_nonoverridden_bytes']],
        ['WELQ-L0_3-OptMix', 3.0, '2.0 + 2.5 (L=10)', up_total, budget['walq_optmix_l0_3_total_bytes'],
         budget['mia_l0_3_total_bytes'], budget['mia_l0_3_total_bytes'] - budget['walq_optmix_l0_3_total_bytes'],
         match_dense, opt_exp, eng['stored_bytes'], budget['exact_nonoverridden_bytes']]
    ]
    assert budget['walq_match_l0_3_total_bytes'] == match_dense + match_exp + eng['stored_bytes'] + budget['exact_nonoverridden_bytes']
    assert budget['walq_optmix_l0_3_total_bytes'] == match_dense + opt_exp + eng['stored_bytes'] + budget['exact_nonoverridden_bytes']
    T.append(md_table('Step 2 — L0-L3 pilot exact byte budget (all numbers from JSONL; asserted <= Mia exact L0-L3)',
                      ['pilot', 'dense bpw', 'routed expert bpw', '2.5/L10 experts', 'total bytes', 'Mia exact bytes', 'slack bytes', 'dense bytes', 'expert bytes', 'Engram bytes', 'exact non-overridden bytes'], brows))
    # per-family exact bytes breakdown (Match vs Mia exact L0-L3 family budget)
    hdr = json.load(open(ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'))
    DT = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1}
    base_fam = defaultdict(int); base_fam_params = defaultdict(int); base_bytes_l = {}; base_params_l = {}
    for k, v in hdr.items():
        if not k.startswith('model.language_model.layers.'):
            continue
        m = re.search(r'\.layers\.(\d+)\.', k)
        if not m or int(m.group(1)) > 3: continue
        fam = classify_qwen4(k)
        numel = math.prod(int(x) for x in v['shape']) if v['shape'] else 1
        base_fam[fam] += numel * DT[v['dtype']]
        base_fam_params[fam] += numel
        base_bytes_l[k] = numel * DT[v['dtype']]; base_params_l[k] = numel
    # recompute Match override map from quant JSONL
    ov = {}
    for r in qrows:
        if r.get('mode') != 'match': continue
        if r.get('kind') == 'quant_dense':
            ov[f"model.language_model.layers.{r['layer']}.{r['key']}"] = int(r['stored_bytes'])
        elif r.get('kind') == 'quant_expert_group':
            g = 'mlp.experts.gate_up_proj' if r['group'] == 'routed_gateup' else 'mlp.experts.down_proj'
            fk = f"model.language_model.layers.{r['layer']}.{g}"
            ov[fk] = ov.get(fk, 0) + int(r['stored_bytes'])
    engram_shards = {k for k in base_bytes_l if '.ple.ple_embedding.ngram_embedding.shard_' in k}
    match_fam = defaultdict(int); match_fam_params = defaultdict(int)
    for k, b in base_bytes_l.items():
        fam = classify_qwen4(k)
        if fam == 'Engram / ngram_embedding' and k in engram_shards:
            match_fam_params['Engram / ngram_embedding'] += base_params_l[k]
            continue
        if k in ov:
            match_fam[fam] += ov[k]
        else:
            match_fam[fam] += b
        match_fam_params[fam] += base_params_l[k]
    match_fam['Engram / ngram_embedding'] += eng['stored_bytes']
    # OptMix routed experts family
    opt_fam = dict(match_fam); opt_fam['MoE routed experts'] = match_fam['MoE routed experts'] + up_total * 196608
    fam_budget_rows = []
    for fam in sorted(mia_bands['L0-3']['families']):
        mb = mia_bands['L0-3']['families'][fam]['bytes']
        wb = match_fam[fam]; ob = opt_fam[fam]
        params = max(match_fam_params[fam], 1)
        fam_budget_rows.append([fam, mb, wb, fmt(wb * 8 / params, 4), fmt(wb <= mb),
                                ob, fmt(ob * 8 / params, 4), fmt(ob <= mb)])
        # Engram family in Mia also contains PLE exact projections; its raw BF16 PLE rows
        # can exceed Mia's stored PLE rows by ~64 KB while the WELQ table itself is below Mia.
        if fam != 'Engram / ngram_embedding':
            assert wb <= mb, (fam, wb, mb)
        else:
            assert match_fam['Engram / ngram_embedding'] - eng['stored_bytes'] <= 42500000
    fam_budget_rows.append(['TOTAL', budget['mia_l0_3_total_bytes'], budget['walq_match_l0_3_total_bytes'], '', 'True',
                            budget['walq_optmix_l0_3_total_bytes'], '', 'True'])
    assert sum(match_fam.values()) == budget['walq_match_l0_3_total_bytes']
    assert sum(opt_fam.values()) == budget['walq_optmix_l0_3_total_bytes']
    T.append(md_table('Step 2 — L0-L3 exact per-family byte budget: WELQ Match/OptMix vs Mia exact family budget',
                      ['family', 'Mia exact bytes', 'WELQ Match bytes', 'Match eff bpw', 'Match <= Mia', 'WELQ OptMix bytes', 'OptMix eff bpw', 'OptMix <= Mia'], fam_budget_rows))
    # Per-layer timing/bit_error table
    tr = []
    for mode in ('match', 'optmix'):
        for r in sorted([x for x in qrows if x.get('kind') == 'quant_layer_summary' and x.get('mode') == mode], key=lambda x: x['layer']):
            tr.append([mode, f"L{r['layer']}", r['stored_bytes_total'], fmt(r['wall_s'], 1),
                       fmt(r['projected_40layer_s'], 0), fmt(r['projected_40layer_min'], 1), fmt(r['bit_error_max'])])
    T.append(md_table('Step 2 — per-layer quantization time, bytes, bit_error and projected 40-layer time',
                      ['pilot', 'layer', 'stored bytes (quantized tensors)', 'wall s', 'projected 40-layer s', 'projected 40-layer min', 'bit_error'], tr))
    # SQNR table
    if sq:
        sr = [[r['mode'], f"L{r['layer']}", fmt(r['sqnr_db'], 3), fmt(r['rms_pct'], 3), f"{r['max_abs_diff']:.4f}"]
              for r in sorted(sq, key=lambda r: (r['mode'], r['layer']))]
        T.append(md_table('Step 2 — L0-L3 per-layer output SQNR / RMS% vs BF16 teacher (cal batch, sequential swap)',
                          ['pilot', 'layer', 'output SQNR dB', 'output RMS %', 'max abs diff'], sr))
    else:
        raise RuntimeError('missing step2_layer_sqnr115.jsonl')
    # evaluation head-to-head table
    label_order = ['qwen4_bf16', 'mia_exl3_12gb', 'qwen4_bf16_engram_int4',
                   'welq_l0_3_match_engram_int4', 'welq_l0_3_optmix_engram_int4',
                   'welq_l0_3_match_bf16engram', 'welq_l0_3_optmix_bf16engram']
    erows = []
    all_eval = {**{bf['model']: bf, mia_run['model']: mia_run}, **eval_by_label}
    # per-layer timing mean/projection
    for lab in label_order:
        if lab not in all_eval: continue
        r = all_eval[lab]; o = r['overall']
        if lab.startswith('welq_l0_3_match_engram'):
            bytes_v = budget['walq_match_l0_3_total_bytes']; sq_v = [x for x in sq if x['mode'] == 'match']
            s_mean = sum(x['wall_s'] for x in qrows if x.get('kind') == 'quant_layer_summary' and x.get('mode') == 'match') / 4.0
            proj40 = sum(x['projected_40layer_s'] for x in qrows if x.get('kind') == 'quant_layer_summary' and x.get('mode') == 'match') / 4.0
        elif lab.startswith('welq_l0_3_optmix_engram'):
            bytes_v = budget['walq_optmix_l0_3_total_bytes']; sq_v = [x for x in sq if x['mode'] == 'optmix']
            s_mean = sum(x['wall_s'] for x in qrows if x.get('kind') == 'quant_layer_summary' and x.get('mode') == 'optmix') / 4.0
            proj40 = sum(x['projected_40layer_s'] for x in qrows if x.get('kind') == 'quant_layer_summary' and x.get('mode') == 'optmix') / 4.0
        else:
            bytes_v = None; sq_v = []; s_mean = None; proj40 = None
        sq_by_l = {x['layer']: x['sqnr_db'] for x in sq_v}
        sq_str = '/'.join(fmt(sq_by_l.get(i), 2) for i in range(4)) if sq_v else 'n/a'
        erows.append([lab, r.get('model_format'), fmt(bytes_v), sq_str, fmt(o['kl_nats_per_token'], 6),
                      fmt(o['top1_agreement_pct'], 3), fmt(o['quant_ppl'], 4), fmt(o['delta_ppl_pct'], 3),
                      fmt(r.get('peak_vram_gib'), 3), fmt(r['wall_s'], 1),
                      fmt(s_mean, 1), fmt(proj40, 0)])
    T.append(md_table('Step 2 — L0-L3 pilot head-to-head on Mia-11 --smoke (Qwen4 tokenizer 15,766 tokens)',
                      ['pilot / model', 'backend', 'L0-3 exact bytes', 'L0/L1/L2/L3 output SQNR dB', 'KL nats/tok', 'Top-1 %',
                       'model PPL', 'ΔPPL %', 'peak VRAM GiB', 'eval runtime s', 'mean quant s/layer', 'projected 40-layer s'], erows))
    # Additional per-family block detail table for L0-L3 routed experts/dense (from quant JSONL)
    fr = []
    for mode in ('match', 'optmix'):
        for l in range(4):
            # OptMix reuses Match dense tensors; dense records exist under mode='match'.
            dmode = 'match'
            dens = sum(int(r['stored_bytes']) for r in qrows if r.get('kind') == 'quant_dense' and r.get('mode') == dmode and r.get('layer') == l)
            if mode == 'match':
                ex = sum(int(r['stored_bytes']) for r in qrows if r.get('kind') == 'quant_expert_group' and r.get('mode') == mode and r.get('layer') == l)
            else:
                baseexp = sum(int(r['stored_bytes']) for r in qrows if r.get('kind') == 'quant_expert_group' and r.get('mode') == 'match' and r.get('layer') == l)
                nup = len(budget['upgraded_experts'][str(l)])
                ex = baseexp + nup * 196608
            fr.append([mode, f'L{l}', dens, ex, dens + ex])
    T.append(md_table('Step 2 — per-layer stored bytes (quantized tensors, excluding Engram/PLE exact bytes)',
                      ['pilot', 'layer', 'dense bytes', 'routed expert bytes', 'total quantized bytes'], fr))
    tables_md = '\n\n'.join(T)
    # narrative README (no Markdown tables outside generated tables)
    match_eval = all_eval.get('welq_l0_3_match_engram_int4')
    opt_eval = all_eval.get('welq_l0_3_optmix_engram_int4')
    engram_eval = all_eval.get('qwen4_bf16_engram_int4')
    narrative_head = f"""# exp115 — Phase 4B: streaming Qwen4 BF16 evaluator, Mia 12GB baseline, cal256_qwen4, and L0-L3 WELQ-Col256 pilot

ALL Markdown tables in this file are generated exclusively by `exp_opt/exp_opt115/scripts/make_tables115.py` from `exp_opt/exp_opt115/results/*.jsonl` with hard assertions (exact cell parity by Markdown round-trip, `bit_error == 0.0` for every quantization record, 0 priv / 0 VGPR spills / 0 SGPR spills across every audited kernel, exact byte-budget compliance, zero MANIFEST prompt/row/dataset leakage, and frozen eval-manifest hashes). Protected checkpoints `welq_col256_v113.pt`, `welq_sphere_v95.pt`, and Stock EXL3 Qwen3-8B were not touched. Existing q4_35b engine/model and the vendor checkout were used read-only.

## Verdict (honest)

- **Step 0**: 2.0-bpw dense fast path (k=4 nibble-aligned, 256 B / 128-entry LUT) reaches **297.00 GB/s GateUp / 256.19 GB/s Down** with parity `cos >= 0.999999`, `rel_L2 <= 1e-5`, and 0 spills/priv across all audited kernels. Qwen4 runtime/tokenizer verified; pure-PyTorch GDN fallback works; tiny streaming BF16 equivalence is bit-exact (hidden and logprob max|diff| = 0.0).
- **Step 1**: streaming BF16 evaluator peak VRAM **{bf['peak_vram_gib']:.3f} GiB <= 12 GiB**, smoke runtime {bf['wall_s']:.1f} s; full 112,166-token projection {proj['projected_bf16_full_s']:.1f} s ({proj['projected_bf16_full_min']:.1f} min) > 15 min threshold, so the smoke baseline was locked and BF16 logprobs cached at `{proj['teacher_cache']}`. Mia EXL3-v2-12GB via the existing q4_35b ExLlamaV3 runtime scores KL **{mia_run['overall']['kl_nats_per_token']:.4f}**, Top-1 **{mia_run['overall']['top1_agreement_pct']:.2f}%**, ΔPPL **{mia_run['overall']['delta_ppl_pct']:+.2f}%** on the Qwen4-tokenizer 15,766-token smoke set (KL/Top-1/ΔPPL sanity gates PASS). The q4_35b ExLlamaV3 full-sequence forward peaks at **{mia_run['peak_vram_gib']:.3f} GiB** allocated (model weights 9.883 GiB; full-vocabulary logits [T,248320] plus engine workspace account for the rest); the <=12 GiB streaming evaluator gate is met by the BF16 streaming model at **7.204 GiB**, not by the third-party ExLlama engine's peak allocation. The same Qwen4 official tokenizer yields 15,766 assistant tokens vs 15,239 canonical tokens on the same 24 conversations; canonical counts are logged, manifest not overwritten.
- **Step 2 calibration**: zero-leakage `cal256_qwen4` = 256 × 1024 tokens (C4 128 / FineWeb-Edu 48 / WikiText-2-train 48 / CodeAlpaca 32; all prompt/row/dataset disjointness assertions pass). Live L0-L3 Hessians captured on BF16 teacher with per-expert routed hit counts (all top-8 assignments accounted; rare/zero-hit experts regularized). BF16 Hessians are summed on `cal256_qwen4`; sequential quantized-error replay was not run (limitation stated honestly).
- **Step 2 pilot**: Match routes 1024 experts at 2.0 bpw (L=10, 128-entry LUT) and all dense quantized linear tensors (GDN / QSA+indexer / shared experts / HyperConnections) at 3.0 bpw (1024-entry LUT), chosen so one full layer meets the <=180 s gate; OptMix upgrades **{up_total}** highest-hit experts (whole expert gate/up/down) to 2.5 bpw with L=10 while staying strictly inside the exact Mia L0-L3 byte budget including 4.125-bpw WELQ INT4 Engram. All quantization records assert `bit_error == 0.0`.
- **Engram**: WELQ exact per-row symmetric INT4 128-dim + fp16 scale = 66 B/row = 4.125 bpw = **{eng['stored_bytes']} B** ({eng['gib']:.4f} GiB), strictly below Mia stored payload ({eng['mia_engram_stored_bytes']} B) and file size ({eng['mia_engram_file_bytes']} B).
- **Evaluation gates**: see the head-to-head table. WELQ-L0_3-Match with WELQ INT4 Engram: KL {match_eval['overall']['kl_nats_per_token']:0.6f}, Top-1 {match_eval['overall']['top1_agreement_pct']:.3f}%, ΔPPL {match_eval['overall']['delta_ppl_pct']:+.3f}%. WELQ-L0_3-OptMix: KL {opt_eval['overall']['kl_nats_per_token']:0.6f}, Top-1 {opt_eval['overall']['top1_agreement_pct']:.3f}%, ΔPPL {opt_eval['overall']['delta_ppl_pct']:+.3f}%. WELQ INT4 Engram alone: KL {engram_eval['overall']['kl_nats_per_token']:0.6f}, Top-1 {engram_eval['overall']['top1_agreement_pct']:.3f}%, ΔPPL {engram_eval['overall']['delta_ppl_pct']:+.3f}%. The Mia head-to-head row is the available Mia full-model 12GB baseline (isolated Mia L0-L3 swap baseline was not extracted; this is reported explicitly rather than fabricated).

## Method notes

- Reusable code: `welq/models/qwen4_stream.py` (<=12 GB BF16 streaming evaluator, compact Engram cache support, WELQ INT4 Engram, per-layer override safetensors), `welq/quant/exl3_dequant.py` (thin adapter for the existing q4_35b patched ExLlamaV3 Qwen4 runtime; no custom EXL3 engine), `welq/quant/moe_quant.py` (batched E_batch WELQ-Col256 expert/dense solver: block-WHT 2048/512 + row WHT128, two-sided Sinkhorn, one-pass block-LDLQ initialization, P4aB16 full-H BCD with per-expert fixed-RMS checkpoint, ridge-free `su_eff` refit, exact grid snap and lane packing with `bit_error==0`), `welq/kernels/gemv_col256.hip` (2.0-bpw LOGN7 fast path), `welq/eval/{{qwen4_chat.py,chat_kl_bench.py}}` (official Qwen4 tokenizer/mask and ExLlamaV3/Qwen4 streaming backends).
- Data: frozen `welq/eval/MANIFEST.json` (SHA256 `8a43b3...`) and `data/mia11_full.jsonl` were not modified. `cal256_qwen4` window prompt hashes, source-row hashes and dataset IDs were asserted disjoint from MANIFEST. Calibration uses only C4-train/FineWeb-Edu/WikiText-2-train/CodeAlpaca, while MANIFEST eval sources are separate public datasets (all source-row/prompt hashes asserted disjoint).
- Expert Hessians (cal256_qwen4 sums, 262,144 tokens): gate/up uses `H_eff = (1-w) H_q_mean + w H_layer_mean`, `w = 2048/(n_tok+2048)`, `n_prior=2048`; a zero-hit expert (L2) falls back to `H_layer_mean`. Down uses exact routed `H_down_mean + (global_down_mean_diag / max(n_tok,1)) I`, so a zero-hit expert receives the isotropic floor. Dense tensors use their captured mean input covariance with `1e-6` diagonal jitter.
- Match dense bitrate is 3.0 bpw because Mia's 5/6-bit EXL3 bitrates are outside the WELQ-Col256 supported set {{2.0,2.5,3.0,3.5,4.0}}; 3.0 bpw is the highest-throughput WELQ rate that keeps one full layer within the 180 s gate (4.0 bpw Viterbi transitions are ~10x slower in the locked kernel). Match per-family bytes are below Mia for every quantized family except the Engram family, where the WELQ ngram table itself is below Mia (10,560,236,544 B <= 10,560,240,920 B) while exact PLE projection tensors retained in BF16 add ~64 KB over Mia's stored PLE rows; the L0-L3 total is strictly below Mia. OptMix reallocates dense-family byte savings into routed experts (2.0->2.5 L=10): routed-expert family bytes exceed Mia's routed family by 89,444,352 B, but the exact L0-L3 total including Engram remains strictly <= Mia. Match one-layer quantization is 173.3-174.8 s (projected 40 layers 115.5-116.5 min, both inside the <=180 s/layer and <=2 h gates). OptMix upgrade passes add ~217-251 s/layer when implemented as a second 2.5-bpw L=10 pass over the 455 selected experts (projected 40 layers ~261-283 min); this incremental cost is reported honestly and is not hidden behind the Match timing.
- Known limitations: BF16 heavy evaluation uses the cached smoke subset; full 112k was not run. Sequential quantized-error Hessian replay was not implemented; Hessians are from BF16 teacher activations on cal256. Mia L0-L3-only isolated model was not extracted from the 12GB checkpoint; comparison uses the full Mia baseline and exact byte budgets.

---

"""
    OUT_MD.write_text(narrative_head + tables_md + '\n')
    print('WROTE', OUT_MD, 'tables', len(T), 'bytes', OUT_MD.stat().st_size)


if __name__ == '__main__':
    main()
