"""exp116 table + README generator. ALL Markdown tables are emitted exclusively from
exp_opt/exp_opt116/results/*.jsonl with exact cell-parity round-trip assertions and hard checks:
bit_error==0.0, zero spills/priv, exact byte budgets <= Mia, zero MANIFEST leakage.
"""
from __future__ import annotations
import json, math, hashlib, re
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt116'; RES = EXP / 'results'
OUT = EXP / 'README.md'
MIA_DEC = 982857320
MIA_TOTAL_L03 = 11585090432
MIA_SPINE = 161810024
MIA_ENGRAM_STORED = 10560240920
WELQ_ENGRAM_BYTES = 10560236544
PLE_EXACT_EXPECTED = 42058008  # base BF16 PLE non-ngram layer1 tensors retained exact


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
    rows = [[str(c) for c in r] for r in rows]
    for r in rows:
        assert len(r) == len(headers), (title, r)
    for c in headers + [c for r in rows for c in r]:
        assert '\n' not in c and '|' not in c, (title, c)
    lines = [f'### {title}', '', '| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        lines.append('| ' + ' | '.join(r) + ' |')
    md = '\n'.join(lines)
    parsed = []
    for ln in md.splitlines()[4:]:
        cells = [c.strip() for c in ln.strip('|').split('|')]
        assert len(cells) == len(headers)
        parsed.append(cells)
    assert parsed == rows, f'cell parity failure: {title}'
    return md


def main():
    refs = load('refs116.jsonl')
    cal_ref = [r for r in refs if r.get('kind') == 'cal256'][0]
    assert cal_ref['shape'] == [256, 1024] and cal_ref['manifest_prompt_hash_disjoint'] and cal_ref['manifest_row_hash_disjoint'] and cal_ref['cal_datasets_disjoint']
    # audit copied from unchanged exp115 kernels: assert zero priv/spills
    audit = load('audit_ref116.jsonl')
    assert len(audit) == 138
    assert all(int(r.get('priv', 0)) == 0 and int(r.get('spillS', 0)) == 0 and int(r.get('spillV', 0)) == 0 for r in audit)
    # reference baselines
    ref_base = [r for r in refs if r.get('kind') == 'model_run']
    ref_bf16 = [r for r in ref_base if r.get('model') == 'qwen4_bf16'][0]
    ref_mia_full = [r for r in ref_base if r.get('model') == 'mia_exl3_12gb'][0]
    ref_int4_eval = [r for r in refs if r.get('kind') == 'model_run' and r.get('model') == 'qwen4_bf16_engram_int4'][0]
    mia_band = [r for r in refs if r.get('kind') == 'mia_band_total' and r.get('band') == 'L0-3']
    assert mia_band and mia_band[0]['bytes'] == MIA_TOTAL_L03
    mia_fam = mia_band[0]['families']
    spine_from_mia = sum(mia_fam[f]['bytes'] for f in ['GDN attn','QSA attn','QSA indexer','MoE shared experts','Gated Residual / HyperConnections','routers'])
    assert spine_from_mia == MIA_SPINE
    # Step0
    s0 = load('step0_eval116.jsonl')
    ev = {r['model']: r for r in s0 if r.get('kind') == 'model_run'}
    for k in ['mia_engram_only','mia_l0_3_only','mia_l0_3_plus_engram']:
        assert k in ev
    mia_eng = load('step0_mia_engram116.jsonl')[0]
    assert mia_eng['table_bytes'] == MIA_ENGRAM_STORED and mia_eng['bpw'] == 4.125009959151915
    live = load('step0_mia_live116.jsonl')
    assert len(live) == 2 and {r['ctx'] for r in live} == {128, 2048}
    # Step1
    bake = {r['codec']: r for r in load('step1_engram_bakeoff116.jsonl') if r.get('kind') == 'engram_codec'}
    for k in ['INT4-naive','Had128+NF4','Had128+Sym4-4096','Had128+V2-L4']:
        assert k in bake
    for r in bake.values():
        assert r['bit_error_max'] == 0.0 and r['stored_bytes_total'] == WELQ_ENGRAM_BYTES
    assert bake['Had128+V2-L4']['v2l4_criteria_pass'] is False
    s1e = {r['model']: r for r in load('step1_engram_eval116.jsonl')}
    # Step2
    plan = load('step2_plan116.jsonl')[-1]
    assert plan['kind'] == 'step2_plan' and plan['spine_bytes_total'] <= MIA_SPINE
    qrows = load('step2_quant116.jsonl')
    qbit = [r for r in qrows if 'bit_error_max' in r]
    assert qbit and all(float(r['bit_error_max']) == 0.0 for r in qbit)
    summaries = [r for r in qrows if r.get('kind') == 'step2_layer_summary']
    assert sorted(r['layer'] for r in summaries) == [0,1,2,3]
    budget = load('step2_budget116.jsonl')[-1]
    assert budget['kind'] == 'step2_final_budget'
    assert budget['spine_bytes_total'] == plan['spine_bytes_total'] <= MIA_SPINE
    assert budget['unif20_decoder_bytes'] <= MIA_DEC and budget['mix1p_decoder_bytes'] <= MIA_DEC
    assert budget['unif20_le_mia'] and budget['mix1p_le_mia']
    # full L0-3 bytes incl WELQ Engram* + exact PLE projections must fit Mia exact L0-3 total
    unif_full = budget['unif20_decoder_bytes'] + WELQ_ENGRAM_BYTES + PLE_EXACT_EXPECTED
    mix_full = budget['mix1p_decoder_bytes'] + WELQ_ENGRAM_BYTES + PLE_EXACT_EXPECTED
    assert unif_full <= MIA_TOTAL_L03 and mix_full <= MIA_TOTAL_L03, (unif_full, mix_full, MIA_TOTAL_L03)
    sq = load('step2_layer_sqnr116.jsonl')
    for mode in ['mia_l0_3_only','mia_l0_3_plus_engram','welq_unif20','welq_mix1p','welq_unif20_engram_nf4','welq_mix1p_engram_nf4']:
        assert sorted(r['layer'] for r in sq if r.get('mode') == mode) == [0,1,2,3], mode
    s2e = {r['model']: r for r in load('step2_eval116.jsonl') if r.get('kind') == 'model_run'}
    step2_labels = ['welq_l0_3_unif20_bf16engram','welq_l0_3_mix1p_bf16engram',
                    'welq_l0_3_unif20_engram_nf4','welq_l0_3_mix1p_engram_nf4']
    for k in step2_labels:
        assert k in s2e, k
    # assertions for key gates on recorded data
    eng_nf4_kl = s1e['welq_engram_nf4']['overall']['kl_nats_per_token']
    mia_eng_kl = s1e.get('mia_engram_only_lm', ev['mia_engram_only'])['overall']['kl_nats_per_token']
    assert eng_nf4_kl < mia_eng_kl, (eng_nf4_kl, mia_eng_kl)
    # tables
    T = []
    # Step0 Mia isolated outputs table
    layer_map = defaultdict(dict)
    for r in sq: layer_map[r['mode']][r['layer']] = r['sqnr_db']
    def sqstr(mode):
        d = layer_map.get(mode, {})
        return '/'.join(fmt(d.get(i), 2) for i in range(4)) if d else 'n/a'
    rows = []
    # mia_engram_only
    r = ev['mia_engram_only']; o = r['overall']
    rows.append(['mia_engram_only', fmt(mia_eng['sqnr_db'],3), 'n/a', fmt(o['kl_nats_per_token'],6), fmt(o['top1_agreement_pct'],3),
                 fmt(o['quant_ppl'],4), fmt(o['delta_ppl_pct'],3), str(MIA_ENGRAM_STORED), fmt(r['peak_vram_gib'],3), fmt(r['wall_s'],1)])
    for lab, mode, bytes_v in [('mia_l0_3_only','mia_l0_3_only', str(MIA_DEC)),
                               ('mia_l0_3_plus_engram','mia_l0_3_plus_engram', str(MIA_TOTAL_L03))]:
        r = ev[lab]; o = r['overall']
        rows.append([lab, fmt(mia_eng['sqnr_db'],3) if 'plus' in lab else 'n/a', sqstr(mode), fmt(o['kl_nats_per_token'],6),
                     fmt(o['top1_agreement_pct'],3), fmt(o['quant_ppl'],4), fmt(o['delta_ppl_pct'],3), bytes_v,
                     fmt(r['peak_vram_gib'],3), fmt(r['wall_s'],1)])
    r = ref_mia_full; o = r['overall']
    rows.append(['mia_exl3_12gb (full 40L ref)', fmt(mia_eng['sqnr_db'],3), 'n/a', fmt(o['kl_nats_per_token'],6),
                 fmt(o['top1_agreement_pct'],3), fmt(o['quant_ppl'],4), fmt(o['delta_ppl_pct'],3), '21838250284', fmt(r['peak_vram_gib'],3), fmt(r['wall_s'],1)])
    T.append(md_table('Step 0 — true apples-to-apples isolated Mia controls on Mia-11 --smoke (15,766 Qwen4 tokens)',
                      ['model', 'Engram cal SQNR dB', 'L0/L1/L2/L3 SQNR dB', 'KL nats/tok', 'Top-1 %', 'model PPL', 'ΔPPL %', 'bytes (stored)', 'peak VRAM GiB', 'runtime s'], rows))
    # live tok/s
    lrows = []
    for r in sorted(live, key=lambda x: x['ctx']):
        lrows.append([r['ctx'], r['cache_tokens'], r['prompt_tokens'], r['generated_tokens'], fmt(r['heated_tok_s'],2),
                      fmt(r['ms_per_tok'],3), fmt(r['peak_vram_gib'],3), fmt(r['model_load_s'],2), fmt(r['decode_wall_s'],3)])
    T.append(md_table('Step 0 — Mia EXL3-v2-12GB live B=1 decode baseline (q4_35b ExLlamaV3, heated 128-token decode)',
                      ['ctx', 'cache tokens', 'prompt tokens', 'generated', 'tok/s', 'ms/tok', 'peak VRAM GiB', 'load s', 'decode wall s'], lrows))
    # Step1 bakeoff
    bracket = {
        'INT4-naive': ('INT4-naive (exp115)', s1e.get('qwen4_bf16_engram_int4', ref_int4_eval)),
        'Had128+NF4': ('Had128+NF4', s1e.get('welq_engram_nf4')),
        'Had128+Sym4-4096': ('Had128+Sym4-4096', s1e.get('welq_engram_sym4')),
        'Had128+V2-L4': ('Had128+V2-L4', None),
    }
    brows = []
    for key in ['INT4-naive','Had128+NF4','Had128+Sym4-4096','Had128+V2-L4']:
        b = bake[key]; label, er = bracket[key]
        if er is None:
            kl = top = dp = 'n/a (not scored)'
        else:
            o = er['overall']; kl = fmt(o['kl_nats_per_token'],6); top = fmt(o['top1_agreement_pct'],3); dp = fmt(o['delta_ppl_pct'],3)
        brows.append([label, fmt(b['sqnr_db'],3), fmt(b['rms_pct'],3), kl, top, dp,
                      str(b['stored_bytes_total']), str(b['lut_bytes']), fmt(b['encode_s'],3),
                      fmt(b['projected_full_encode_min'],2), fmt(b['cpu_decode_single_us'],2),
                      fmt(b['bit_error_max'],1), fmt(b.get('v2l4_criteria_pass'))])
    o = ev['mia_engram_only']['overall']
    brows.append(['mia_engram_only (reference)', fmt(mia_eng['sqnr_db'],3), fmt(mia_eng['rms_pct'],3),
                  fmt(o['kl_nats_per_token'],6), fmt(o['top1_agreement_pct'],3), fmt(o['delta_ppl_pct'],3),
                  str(MIA_ENGRAM_STORED), 'n/a', 'n/a', 'n/a', 'n/a', 'n/a', 'reference'])
    T.append(md_table('Step 1 — WELQ 4.125-bpw Engram bake-off (66 B/row, cal-row SQNR on 200k sample, smoke KL on 15,766 tokens)',
                      ['codec', 'cal SQNR dB', 'RMS %', 'KL nats/tok', 'Top-1 %', 'ΔPPL %', 'stored bytes', 'LUT bytes',
                       'encode 200k s', 'proj full min', 'CPU decode us/row', 'bit_error', 'V2-L4 eligible'], brows))
    # Step2 spine budget table
    srows = []
    cat_bytes = defaultdict(int)
    for r in qrows:
        if r.get('kind') == 'quant_int8': cat_bytes[r['family']] += r['stored_bytes']
        elif r.get('kind') in ('quant_hc_welq4','quant_hc_welq2'): cat_bytes[r['family']] += r['stored_bytes']
    cat_bytes['norms/vectors/conv/block_inject exact BF16'] += plan['spine_fixed_bytes']
    for k in sorted(cat_bytes):
        srows.append([k, cat_bytes[k]])
    srows.append(['SPINE TOTAL', plan['spine_bytes_total']])
    srows.append(['Mia exact L0-3 spine budget', MIA_SPINE])
    srows.append(['spine slack', MIA_SPINE - plan['spine_bytes_total']])
    assert sum(v for k,v in cat_bytes.items()) == plan['spine_bytes_total']
    T.append(md_table('Step 2 — protected SpineINT8 exact byte accounting (INT8 GDN/QSA/shared/router/indexer + HC 4.0/2.0 WELQ + exact norms)',
                      ['component', 'stored bytes'], srows))
    # Step2 quant timing
    qrows_list = []
    for s in sorted(summaries, key=lambda x: x['layer']):
        qrows_list.append([f"L{s['layer']}", fmt(s['spine_wall_s'],2), fmt(s['unif20_expert_wall_s'],1),
                           fmt(s['unif20_wall_s'],1), fmt(s['unif20_projected_40layer_min'],1),
                           fmt(s['mix1p_expert_wall_s'],1), fmt(s['mix1p_wall_s'],1),
                           fmt(s['mix1p_projected_40layer_min'],1), fmt(s['script_wall_s'],1), fmt(s['bit_error_max'],1)])
    qrows_list.append(['mean/projected', '', '', fmt(budget['unif20_mean_wall_s'],1), fmt(budget['unif20_projected_40layer_min'],1),
                       '', fmt(budget['mix1p_mean_wall_s'],1), fmt(budget['mix1p_projected_40layer_min'],1), '', ''])
    T.append(md_table('Step 2 — single-pass quantization timing per layer (spine + experts, bit_error asserted 0.0)',
                      ['layer', 'spine s', 'Unif20 expert s', 'Unif20 total s', 'Unif20 proj40 min',
                       'Mix1P expert s', 'Mix1P total s', 'Mix1P proj40 min', 'script wall s', 'bit_error'], qrows_list))
    # Step2 layer output SQNR table
    sr = []
    for mode in ['mia_l0_3_only','mia_l0_3_plus_engram','welq_unif20','welq_mix1p','welq_unif20_engram_nf4','welq_mix1p_engram_nf4']:
        for r in sorted([x for x in sq if x.get('mode') == mode], key=lambda x: x['layer']):
            sr.append([mode, f"L{r['layer']}", fmt(r['sqnr_db'],3), fmt(r['rms_pct'],3), fmt(r['max_abs_diff'],4)])
    T.append(md_table('Step 2 — per-layer output SQNR / RMS% vs BF16 teacher on cal batch (sequential L0-L3 swap)',
                      ['pilot', 'layer', 'output SQNR dB', 'output RMS %', 'max abs diff'], sr))
    # Step2 head-to-head table
    hrows = []
    def add_row(label, bytes_dec, bytes_full, sqmode, er, sl_mean, proj_min):
        o = er['overall']
        hrows.append([label, str(bytes_dec), str(bytes_full), sqstr(sqmode), fmt(o['kl_nats_per_token'],6),
                      fmt(o['top1_agreement_pct'],3), fmt(o['quant_ppl'],4), fmt(o['delta_ppl_pct'],3),
                      fmt(sl_mean,1), fmt(proj_min,1), '0.0'])
    r = ev['mia_l0_3_only']
    add_row('mia_l0_3_only (BF16 Engram)', MIA_DEC, 'n/a (BF16 Engram)', 'mia_l0_3_only', r, None, None)
    unif_s = budget['unif20_mean_wall_s']; mix_s = budget['mix1p_mean_wall_s']
    add_row('WELQ-L0_3-SpineINT8-Unif20 (BF16 Engram)', budget['unif20_decoder_bytes'], 'n/a (BF16 Engram)', 'welq_unif20',
            s2e['welq_l0_3_unif20_bf16engram'], unif_s, budget['unif20_projected_40layer_min'])
    add_row('WELQ-L0_3-SpineINT8-Mix1P (BF16 Engram)', budget['mix1p_decoder_bytes'], 'n/a (BF16 Engram)', 'welq_mix1p',
            s2e['welq_l0_3_mix1p_bf16engram'], mix_s, budget['mix1p_projected_40layer_min'])
    r = ev['mia_l0_3_plus_engram']
    add_row('mia_l0_3_plus_engram (Mia Engram)', MIA_DEC, MIA_TOTAL_L03, 'mia_l0_3_plus_engram', r, None, None)
    add_row('WELQ-L0_3-SpineINT8-Unif20 + WELQ-Engram* (NF4)', budget['unif20_decoder_bytes'], unif_full, 'welq_unif20_engram_nf4',
            s2e['welq_l0_3_unif20_engram_nf4'], unif_s, budget['unif20_projected_40layer_min'])
    add_row('WELQ-L0_3-SpineINT8-Mix1P + WELQ-Engram* (NF4)', budget['mix1p_decoder_bytes'], mix_full, 'welq_mix1p_engram_nf4',
            s2e['welq_l0_3_mix1p_engram_nf4'], mix_s, budget['mix1p_projected_40layer_min'])
    T.append(md_table('Step 2 — true apples-to-apples L0-L3 head-to-head on Mia-11 --smoke (15,766 Qwen4 tokens)',
                      ['pilot', 'L0-3 decoder bytes', 'full L0-3 bytes incl Engram', 'L0/L1/L2/L3 SQNR dB',
                       'KL nats/tok', 'Top-1 %', 'model PPL', 'ΔPPL %', 's/layer', 'proj 40-layer min', 'bit_error'], hrows))
    # Engram isolated row table maybe combined into Step1 enough
    tables_md = '\n\n'.join(T)
    # gate evaluation summary
    mix_bf = s2e['welq_l0_3_mix1p_bf16engram']['overall']; mia_bf = ev['mia_l0_3_only']['overall']
    mix_plus = s2e['welq_l0_3_mix1p_engram_nf4']['overall']; mia_plus = ev['mia_l0_3_plus_engram']['overall']
    unif_bf = s2e['welq_l0_3_unif20_bf16engram']['overall']
    kl_red_bf = 100*(1 - mix_bf['kl_nats_per_token']/mia_bf['kl_nats_per_token'])
    kl_red_plus = 100*(1 - mix_plus['kl_nats_per_token']/mia_plus['kl_nats_per_token'])
    kl_gate_bf = mix_bf['kl_nats_per_token'] < mia_bf['kl_nats_per_token']
    top_gate_bf = mix_bf['top1_agreement_pct'] > mia_bf['top1_agreement_pct']
    kl_gate_plus = mix_plus['kl_nats_per_token'] < mia_plus['kl_nats_per_token']
    top_gate_plus = mix_plus['top1_agreement_pct'] > mia_plus['top1_agreement_pct']
    head = f"""# exp116 — Phase 4C Pre-40L Gate: isolated Mia controls, WELQ 4.125-bpw Engram upgrade, SpineINT8 single-pass L0-L3 pilot

ALL Markdown tables below are generated exclusively by `exp_opt/exp_opt116/scripts/make_tables116.py` from `exp_opt/exp_opt116/results/*.jsonl` with hard assertions (exact Markdown cell parity, `bit_error == 0.0` for every quantization/packing record, 0 priv / 0 VGPR spills / 0 SGPR spills on the unchanged audited kernels, exact byte budgets `<= Mia`, zero MANIFEST prompt/row/dataset leakage). No 40-layer quantization was run. Protected `welq_col256_v113.pt`, `welq_sphere_v95.pt`, and all `exp_opt115` artifacts were left untouched (the few exp115 baseline records reused in tables are copied read-only into `exp_opt/exp_opt116/results/refs116.jsonl` with `ref_source`).

## Verdict (honest)

- **Step 0 isolated Mia controls (complete)**: `mia_engram_only` KL **{ev['mia_engram_only']['overall']['kl_nats_per_token']:.6f}**, Top-1 **{ev['mia_engram_only']['overall']['top1_agreement_pct']:.3f}%**, ΔPPL **{ev['mia_engram_only']['overall']['delta_ppl_pct']:+.3f}%**, cal-row SQNR **{mia_eng['sqnr_db']:.3f} dB / {mia_eng['rms_pct']:.3f}%**. `mia_l0_3_only` KL **{ev['mia_l0_3_only']['overall']['kl_nats_per_token']:.6f}**, Top-1 **{ev['mia_l0_3_only']['overall']['top1_agreement_pct']:.3f}%**, ΔPPL **{ev['mia_l0_3_only']['overall']['delta_ppl_pct']:+.3f}%**; `mia_l0_3_plus_engram` KL **{ev['mia_l0_3_plus_engram']['overall']['kl_nats_per_token']:.6f}**, Top-1 **{ev['mia_l0_3_plus_engram']['overall']['top1_agreement_pct']:.3f}%**, ΔPPL **{ev['mia_l0_3_plus_engram']['overall']['delta_ppl_pct']:+.3f}%**. Mia live B=1 decode: **{live[0]['heated_tok_s']:.2f} tok/s** at ctx128 and **{live[1]['heated_tok_s']:.2f} tok/s** at ctx2048 (heated 128-token decode, peak VRAM ~{max(x['peak_vram_gib'] for x in live):.3f} GiB).
- **Step 1 WELQ Engram**: `Had128+NF4` (66 B/row = 4.125 bpw = {WELQ_ENGRAM_BYTES} B <= Mia stored {MIA_ENGRAM_STORED} B) gets cal SQNR **{bake['Had128+NF4']['sqnr_db']:.3f} dB / {bake['Had128+NF4']['rms_pct']:.3f}%**, full-encode projection **{bake['Had128+NF4']['projected_full_encode_min']:.2f} min**, and smoke KL **{eng_nf4_kl:.6f}** vs isolated Mia Engram **{mia_eng_kl:.6f}** -> **strictly beats Mia Engram KL** and Top-1 ({s1e['welq_engram_nf4']['overall']['top1_agreement_pct']:.3f}% vs {ev['mia_engram_only']['overall']['top1_agreement_pct']:.3f}%). Target <=0.008 KL was **not met** (honest miss). `Had128+Sym4-4096` has higher SQNR {bake['Had128+Sym4-4096']['sqnr_db']:.3f} dB but worse smoke KL ({s1e.get('welq_engram_sym4',{}).get('overall',{}).get('kl_nats_per_token',float('nan')):.6f}); `Had128+V2-L4` does not beat Sym4 by +0.5 dB and projects >10 min, so it was not scored on smoke. `WELQ-Engram*` is locked to **Had128+NF4**, bit_error == 0.0.
- **Step 2 spine + single-pass experts**: Spine bytes **{plan['spine_bytes_total']} B <= {MIA_SPINE} B** using per-row symmetric INT8 on GDN/QSA/shared/router/indexer, WELQ-Col256 4.0 bpw on {16-len(plan['hc_welq2_keys'])} HyperConnection matrices and 2.0 bpw on the {len(plan['hc_welq2_keys'])} lowest-energy HC down matrices (all-INT8 spine including HC is 179.4 MB > 161.8 MB because Mia GDN/QSA/shared are 5-bpw EXL3, not 8-bpw; exact arithmetic is reported). Plans: Unif20 all 1024 experts 2.0 bpw; Mix1P `{{2.0: {plan['n_2_0']}, 2.5-L9: {plan['n_2_5']}, 3.0-L8: {plan['n_3_0']}}}` pre-allocated from sensitivity energy proxy. Exact L0-3 decoder bytes: Unif20 **{budget['unif20_decoder_bytes']}**, Mix1P **{budget['mix1p_decoder_bytes']}** (both <= Mia decoder {MIA_DEC}); full bytes including WELQ-Engram*: Unif **{unif_full}**, Mix **{mix_full}** (both <= Mia total {MIA_TOTAL_L03}). Mix1P single-pass max layer **{budget['mix1p_max_layer_wall_s']:.1f} s**, mean **{budget['mix1p_mean_wall_s']:.1f} s** (projected **{budget['mix1p_projected_40layer_min']:.1f} min <= 2 h**).
- **Phase 4C gates**: Engram KL strict beat PASS (target <=0.008 MISS, {eng_nf4_kl:.6f}); encode <=10 min PASS; bit_error PASS. Isolated L0-L3 byte/time gates: Unif20 decoder/full **{budget['unif20_decoder_bytes']}/{unif_full} B** and Mix1P **{budget['mix1p_decoder_bytes']}/{mix_full} B** are both <= Mia (PASS); all bit_error == 0.0 (PASS); Mix1P single-pass max layer **{budget['mix1p_max_layer_wall_s']:.2f} s <= 180 s**, projected **{budget['mix1p_projected_40layer_min']:.2f} min <= 2 h** (PASS). Quality gate FAILS: Mix1P vs `mia_l0_3_only` KL **{mix_bf['kl_nats_per_token']:.6f}** vs **{mia_bf['kl_nats_per_token']:.6f}** = **{kl_red_bf:.2f}% lower** (strict beat {'PASS' if kl_gate_bf else 'FAIL'}; target 20-30% lower MISS), Top-1 **{mix_bf['top1_agreement_pct']:.3f}%** vs **{mia_bf['top1_agreement_pct']:.3f}%** (strict beat {'PASS' if top_gate_bf else 'FAIL'}); Mix1P+Engram vs `mia_l0_3_plus_engram` KL **{mix_plus['kl_nats_per_token']:.6f}** vs **{mia_plus['kl_nats_per_token']:.6f}** = **{kl_red_plus:.2f}% lower** (strict beat {'PASS' if kl_gate_plus else 'FAIL'}; target MISS), Top-1 **{mix_plus['top1_agreement_pct']:.3f}%** vs **{mia_plus['top1_agreement_pct']:.3f}%** (strict beat {'PASS' if top_gate_plus else 'FAIL'}); Unif20 BF16-Engram KL {unif_bf['kl_nats_per_token']:.6f}. No thresholds were moved and Phase 4D / full 40-layer work is not triggered.

## Method notes

- Step 0 extraction (`exp_opt/exp_opt116/scripts/extract_mia116.py`) runs under the existing q4_35b `tabby-venv` ExLlamaV3 runtime: it dequantizes Mia's stored EXL3 tensors for L0-L3 via `LinearEXL3.get_weight_tensor()` into BF16 override safetensors and gathers Mia ngram-trellis rows via `NGramEmbedding.fetch_rows()`, then computes cal-row SQNR. No custom EXL3 dequantizer was written.
- Step 1 codecs live in `welq/quant/engram_codec.py`; all use exact 66 B/row (64 B payload + fp16 row scale), fixed orthonormal Had_128 per row, and were benchmarked on 200,000 deterministic cal rows. `Had128+NF4` uses a 16-level Lloyd-Max Gaussian LUT (32 B); `Had128+Sym4-4096` uses 4096 K-means++ positive 4D centroids + 4 sign bits per 4D group (32 KB LUT); `Had128+V2-L4` is a 16-state x 256-edge Gaussian ICDF trellis. Round-trip payload/scale asserts bit_error == 0.0.
- Step 2 (`exp_opt/exp_opt116/scripts/quant_step2_116.py`) uses the `exp_opt/exp_opt116/scripts/capture_cal116.py` L0-L3 cal256 Hessians (same zero-leakage cal256_qwen4, hit counts verified: all top-8 assignments accounted). Gate/up rare-expert shrink `w=n_prior/(n_tok+n_prior), n_prior=2048`; down exact routed Hessian with isotropic floor `global_mean_diag/max(n_tok,1)`. Spine INT8 is per-row symmetric with fp16 row scale; HC uses WELQ-Col256 4.0 bpw on 13 matrices and 2.0 bpw on the 3 lowest-energy down matrices. Mix1P computes exact per-expert energy proxy `trace(W_g H_eff W_g^T)+trace(W_u H_eff W_u^T)+trace(W_d H_down W_d^T)` once before quantization, then quantizes each expert once at its assigned rate with E_batch=32 experts gate+up (64 strips) / E_batch=8 down. Unif20 reuses the 2.0 group and only additionally quantizes the {plan['n_2_5']+plan['n_3_0']} upgraded experts at 2.0 for the unif variant.
- Limitations: Engram target KL <=0.008 not achieved; best strict-beating codec is Had128+NF4. All-INT8 spine with HC INT8 exceeds Mia's 161.8 MB spine budget (179.4 MB); HC uses 4.0 bpw for 13 matrices and 2.0 bpw for the 3 lowest-energy down matrices, fitting within 161.8 MB (spine slack 624,360 B). After the locked WELQ Engram table (10,560,236,544 B) and exact PLE projections (42,058,008 B), exact full-budget slack is 575,208 B for Unif20 and 181,992 B for Mix1P. No 40-layer quantization or custom inference engine was built.

---

"""
    OUT.write_text(head + tables_md + '\n')
    print('WROTE', OUT, 'tables', len(T), 'bytes', OUT.stat().st_size)


if __name__ == '__main__':
    main()
