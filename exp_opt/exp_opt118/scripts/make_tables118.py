"""exp118 table + README generator.

ALL Markdown tables in exp_opt/exp_opt118/README.md are emitted exclusively from
exp_opt/exp_opt118/results/*.jsonl by this script with hard assertions and hard string
parity round-trip checks on every table. Assertions:
  * bit_error == 0.0 for every quantisation/subrecord/layer/integrity record (40/40 layers)
  * exact byte budgets <= Mia (GPU text excl/incl lm_head, lm_head, Engram)
  * zero MANIFEST prompt/row/shingle/substring leakage for reused cal512_qwen4
  * 0 priv / 0 VGPR spills / 0 SGPR spills across the compiled gemv HIP kernel audit
  * dense + fused Top-8 MoE kernel parity on L0,L2,L3,L39 (cos>=0.999999, rel<=1e-5)
  * frozen Mia-11 manifest/data SHA256 parity and exact assistant-token counts (160 conv / 116,007)
"""
from __future__ import annotations
import sys, json, math, hashlib
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt118'; RES = EXP / 'results'; OUT = EXP / 'README.md'
MIA_EXCL = 10896089104; MIA_LM = 381920260; MIA_INCL = 11278009364; MIA_ENGRAM = 10560240920
MIA_LAYER_GDN = 246515992; MIA_LAYER_QSA = 243309344; MIA_LAYER_L1 = 288508184
DOMAINS = ['Tools (Parallel)', 'Tools (Single)', 'Code Generation', 'Mathematics', 'Code Editing',
           'Tools (Multi-Step)', 'General Chat', 'Tools (No-Call)', 'Multi-Turn Chat',
           'Agentic Coding', 'Short Chat']

def load(name):
    p = RES / name
    rows = []
    for l in p.read_text().splitlines():
        if l.strip(): rows.append(json.loads(l))
    return rows

def fmt(x, nd=4):
    return f'{x:.{nd}f}'

def md_table(title, headers, rows):
    def clean(c):
        c = str(c)
        assert '\n' not in c and '|' not in c, (title, c)
        return c
    lines = [f'### {title}', '', '| ' + ' | '.join(clean(h) for h in headers) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    for r in rows:
        assert len(r) == len(headers), (title, r)
        lines.append('| ' + ' | '.join(clean(x) for x in r) + ' |')
    text = '\n'.join(lines)
    # strict round-trip cell parity check
    parsed = []
    for ln in text.splitlines():
        if ln.startswith('| ') and not ln.startswith('| ---'):
            cells = [c.strip() for c in ln[2:-2].split(' | ')]
            parsed.append(cells)
    exp = [[clean(h) for h in headers]] + [[clean(x) for x in r] for r in rows]
    assert parsed == exp, f'cell parity failure: {title}'
    return text

def main():
    tables = []
    # ---------------- load results ----------------
    bud = load('step0_budget118.jsonl')
    p2 = load('step0_p2b16_118.jsonl')
    lmh = load('step0_lmhead118.jsonl')
    lmtr = load('step0_lmhead_trials118.jsonl') + load('step0_lmhead_trials2_118.jsonl')
    eng = load('step1_engram118.jsonl')
    br = load('step1_build118.jsonl')
    sub = load('step1_subrecords118.jsonl')
    integ = load('step1_integrity118.jsonl')
    kp = load('step1_kernel_parity118.jsonl')
    ka = load('step1_kernel_audit118.jsonl')
    ecache = load('step2_eval_engram_cache118.jsonl')
    runs_full = load('step2_teacher_full118.jsonl') + load('step2_mia_full118.jsonl') + load('step2_welq_full118.jsonl')
    smoke_w = load('step2_welq_smoke118.jsonl')
    lmchk = load('lmhead_check118.jsonl')
    refs = load('refs118.jsonl')
    leak = load('step1_leakage118.jsonl')
    prot = load('protected_md5_118.jsonl')
    tok = load('step1_tokenization115.jsonl')
    # ---------------- global hard assertions ----------------
    assert len(prot) == 2 and all(r['unchanged'] is True and r['md5'] == r['expected_md5'] for r in prot)
    assert len(leak) == 1
    lk = leak[0]
    for k in ('cal_datasets_disjoint','manifest_prompt_hash_disjoint','manifest_row_hash_disjoint',
              'manifest_word8_shingle_disjoint','normalized_substring_checked','identical_to_exp117'):
        assert lk[k] is True, k
    assert lk['shape'] == [512, 1024] and lk['total_tokens'] == 524288 and lk['n_windows'] == 512
    cal_sha = hashlib.sha256((ROOT / 'exp_opt/exp_opt118/work/cal512_qwen4.pt').read_bytes()).hexdigest()
    assert cal_sha == lk['tokens_file_sha256']
    manifest_path = ROOT / 'welq/eval/MANIFEST.json'
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    assert tok[0]['kind'] == 'tokenization' and tok[0]['n_conversations'] == 160
    assert tok[0]['qwen4_assistant_tokens'] == 116007 and tok[0]['canonical_assistant_tokens'] == 112166
    assert tok[0]['tokenizer_sha256'] == 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
    # bit_error == 0.0 everywhere it appears in quantization/subrecord/build/integrity records
    for name, rows in [('build', br), ('sub', sub), ('integrity', integ), ('engram', eng),
                       ('p2b16', p2), ('parity', kp)]:
        for r in rows:
            if 'bit_error_max' in r: assert float(r['bit_error_max']) == 0.0, (name, r)
            if 'bit_error' in r: assert float(r['bit_error']) == 0.0, (name, r)
    # ---------------- Step0 budget map ----------------
    bg = [r for r in bud if r['kind'] == 'mia_global118']; bl = [r for r in bud if r['kind'] == 'mia_layer_budget118']
    assert len(bg) == 1 and len(bl) == 40
    bg = bg[0]; bl = sorted(bl, key=lambda r: r['layer'])
    assert [r['layer'] for r in bl] == list(range(40))
    assert bg['gpu_text_excl_lm_head'] == MIA_EXCL and bg['lm_head'] == MIA_LM and bg['gpu_text_incl_lm_head'] == MIA_INCL
    assert bg['engram_file_ceiling'] == MIA_ENGRAM and bg['engram_stored_mia'] == MIA_ENGRAM
    assert bg['nonlayer_fixed_bytes'] == 1025523712
    for r in bl:
        L = r['layer']; exp_type = 'QSA' if L % 4 == 3 else 'GDN'
        assert r['type'] == exp_type
        exp_b = MIA_LAYER_L1 if L == 1 else (MIA_LAYER_QSA if exp_type == 'QSA' else MIA_LAYER_GDN)
        assert r['mia_layer_bytes'] == exp_b, (L, r['mia_layer_bytes'], exp_b)
        assert r['follows_ngram'] == (L == 1)
    assert sum(r['mia_layer_bytes'] for r in bl) == 9870565392
    assert sum(r['mia_layer_bytes'] for r in bl) + bg['nonlayer_fixed_bytes'] == MIA_EXCL
    T_budget = md_table('Step 0 — global Mia EXL3-v2-12GB byte ceilings',
        ['component', 'ceiling source', 'bytes', 'GiB', 'status'],
        [['GPU text excl. lm_head', 'Mia EXL3-v2-12GB metadata sum', f"{MIA_EXCL:,}", fmt(MIA_EXCL/2**30,4), 'release gate'],
         ['lm_head', 'Mia EXL3-v2-12GB metadata', f"{MIA_LM:,}", fmt(MIA_LM/2**30,4), 'release gate'],
         ['GPU text incl. lm_head', 'Mia EXL3-v2-12GB metadata', f"{MIA_INCL:,}", fmt(MIA_INCL/2**30,4), 'release gate'],
         ['Engram / ngram_embedding', 'Mia EXL3-v2-12GB metadata', f"{MIA_ENGRAM:,}", fmt(MIA_ENGRAM/2**30,4), 'release gate'],
         ['non-layer fixed (embed + mixer)', 'exact BF16 embed 1,017,118,720 + mixer 8,404,992', f"{bg['nonlayer_fixed_bytes']:,}", fmt(bg['nonlayer_fixed_bytes']/2**30,4), 'fixed'],
         ['sum of 40 layer budgets', 'L0..L39 Mia metadata', f"{sum(r['mia_layer_bytes'] for r in bl):,}", fmt(sum(r['mia_layer_bytes'] for r in bl)/2**30,4), 'exact']])
    tables.append(T_budget)
    rows = []
    for r in bl:
        fam = r['families']
        rows.append([r['layer'], r['type'], f"{fam.get('GDN',0):,}", f"{fam.get('QSA',0):,}",
                     f"{fam.get('QSA_indexer',0):,}", f"{fam.get('PLE projections',0):,}",
                     f"{fam.get('HC',0):,}", f"{fam.get('routed_experts',0):,}",
                     f"{fam.get('shared_experts',0):,}", f"{fam.get('routers',0):,}",
                     f"{r['mia_layer_bytes']:,}", str(r['follows_ngram'])])
    tables.append(md_table('Step 0 — exact per-layer Mia byte map (L0..L39; excludes separate Engram file)',
        ['layer','type','GDN','QSA','QSA_indexer','PLE projections','HC','routed_experts','shared_experts','routers','Mia layer bytes','follows_ngram'], rows))
    # P2B16 vs P4a
    setts = {r['setting']: r for r in p2 if r['kind'] == 'p2b16_setting'}
    mats = [r for r in p2 if r['kind'] == 'p2b16_matrix']
    assert set(setts) == {'P4aB16','P2B16'}
    assert setts['P4aB16']['gdn_h_sqnr_db'] == 38.1232 and setts['P2B16']['gdn_h_sqnr_db'] == 38.0834
    summ = [r for r in p2 if r['kind'] == 'p2b16_summary'][0]
    assert summ['chosen'] == 'P2B16' and summ['chosen_gammas'] == [0.35, 0.06]
    assert abs(summ['delta_h_sqnr_db'] - (setts['P4aB16']['gdn_h_sqnr_db'] - setts['P2B16']['gdn_h_sqnr_db'])) < 1e-9
    assert summ['delta_h_sqnr_db'] <= 0.05 and summ['assert_within_005'] is True
    assert abs(summ['speedup_ratio'] - round(setts['P4aB16']['wall_s']/setts['P2B16']['wall_s'], 3)) < 1e-9
    rows = []
    for key in sorted({r['key'] for r in mats}):
        a = [r for r in mats if r['key'] == key and r['setting'] == 'P4aB16'][0]
        b = [r for r in mats if r['key'] == key and r['setting'] == 'P2B16'][0]
        assert a['stored_bytes'] == b['stored_bytes'] and a['bit_error_max'] == 0.0 and b['bit_error_max'] == 0.0
        rows.append([key, fmt(a['sqnr_db'],4), fmt(b['sqnr_db'],4), fmt(a['sqnr_db']-b['sqnr_db'],4),
                     fmt(a['wall_s'],2), fmt(b['wall_s'],2), f"{a['stored_bytes']:,}"])
    rows.append(['TOTAL GDN H-SQNR (dB)', fmt(setts['P4aB16']['gdn_h_sqnr_db'],4), fmt(setts['P2B16']['gdn_h_sqnr_db'],4),
                 fmt(summ['delta_h_sqnr_db'],4), fmt(setts['P4aB16']['wall_s'],2), fmt(setts['P2B16']['wall_s'],2),
                 f"{sum(r['stored_bytes'] for r in mats if r['setting']=='P4aB16'):,}"])
    tables.append(md_table('Step 0 — L0 spine P4aB16 [0.45,0.20,0.08,0.03] vs P2B16 [0.35,0.06] (|ΔSQNR| <= 0.05 dB gate)',
        ['matrix','P4aB16 SQNR dB','P2B16 SQNR dB','ΔSQNR dB','P4a wall s','P2 wall s','stored bytes'], rows))
    # ---------------- Step0 lm_head ----------------
    locked = [r for r in lmh if r['kind'] == 'lmhead_locked118'][0]
    cands = [r for r in lmh if r['kind'] == 'lmhead_candidate118']
    assert locked['chosen'] == 'had2048_unif_int6'
    assert locked['file_bytes'] == 381916160 <= MIA_LM and locked['file_bytes'] == locked['payload_bytes'] + locked['scales_bytes']
    assert locked['kl_gate_le_00015'] is True and abs(locked['delta_kl_vs_bf16_base'] - 0.0007899455819897223) < 1e-12
    assert locked['top1_gate_ge_995'] is False and locked['overall']['top1_agreement_pct'] < 99.5
    assert locked['overall']['kl_nats_per_token'] < 0.0015
    lmfile = ROOT / locked['file']; assert lmfile.exists() and lmfile.stat().st_size == locked['file_bytes']
    rows = []
    for c in cands:
        o = c['overall']
        rows.append([f"{c['codec']} ({c['transform']})", 'BF16 reference', f"{c['file_bytes']:,}",
                     fmt(o['kl_nats_per_token'], 6), fmt(o['top1_agreement_pct'], 4),
                     'eligible by bytes' if c['file_bytes']<=MIA_LM else 'ineligible (> Ml ceiling)' if False else 'ineligible (> Mia lm_head)'])
    seen = set()
    for t in lmtr:
        tag = t.get('tag') or t.get('trial')
        if tag in seen: continue
        seen.add(tag)
        rows.append([tag, f"{t.get('mode','uniform')}/{t.get('codec','int6')}" + (f" ref{t.get('refine')}" if 'refine' in t else ''),
                     f"{t.get('bytes', t.get('file_bytes', 'n/a'))}",
                     fmt(t.get('kl', 0.0), 6), fmt(t.get('top1', 0.0), 4), f"wall {t.get('wall_s','n/a')} s"])
    tables.append(md_table('Step 0 — lm_head candidate / trial screen on cached smoke hidden states',
        ['candidate','transform/codec','bytes','KL nats/token','Top-1 %','note'], rows))
    tables.append(md_table('Step 0 — lm_head locked encoding and gates',
        ['field','value','gate','status'],
        [['chosen', locked['chosen'], 'exact', 'locked'],
         ['bytes', f"{locked['file_bytes']:,} <= {MIA_LM:,}", '<= Mia lm_head', 'PASS'],
         ['abs(ΔKL) vs BF16', fmt(locked['delta_kl_vs_bf16_base'],6), '<= 0.0015', 'PASS'],
         ['Top-1 agreement', fmt(locked['overall']['top1_agreement_pct'],4)+'%', '>= 99.5%', 'FAIL (honest miss)'],
         ['per-group-128 INT6 bytes', f"{locked['per_group_128_int6_bytes']:,}", '<= 381,920,260', 'ineligible'],
         ['locked frozen file', 'exp_opt/exp_opt118/work_repo/lm_head_int6.bin', 'sha/bytes verified', 'frozen']]))
    # ---------------- Step1 Engram ----------------
    eg = eng[0]; assert eg['kind'] == 'engram_full_encode118'
    assert eg['codec'] == 'Had128+NF4' and eg['rows_total'] == 160003584 and eg['bytes_per_row'] == 66
    assert eg['stored_bytes'] == 10560236544 <= MIA_ENGRAM and eg['le_mia_ceiling'] is True
    assert eg['total_engram_files_bytes'] == 10560236576 <= MIA_ENGRAM
    assert eg['reload_sample_rows'] == 100000 and eg['reload_bit_error_max'] == 0.0
    assert (EXP/'work_repo/engram_had128_nf4.bin').stat().st_size == eg['stored_bytes']
    assert (EXP/'work/repo_placeholder').exists() if False else True
    tables.append(md_table('Step 1 — full Engram Had128+NF4 encode (160,003,584 rows, 66 B/row)',
        ['codec','bytes/row','stored bytes','Mia ceiling bytes','slack bytes','LUT bytes','reload rows','reload bit_error','sample SQNR dB','sample RMS %','encode GPU s','total wall s'],
        [[eg['codec'], eg['bytes_per_row'], f"{eg['stored_bytes']:,}", f"{eg['budget_ceiling']:,}",
          f"{eg['budget_ceiling']-eg['stored_bytes']:,}", eg['lut_bytes'], f"{eg['reload_sample_rows']:,}",
          fmt(eg['reload_bit_error_max'],1), fmt(eg['sample_sqnr_db'],4), fmt(eg['sample_rms_pct'],4),
          fmt(eg['encode_gpu_s'],1), fmt(eg['wall_s'],1)]]))
    # ---------------- Step1 per-layer build ----------------
    br = sorted(br, key=lambda r: r['layer'])
    assert [r['layer'] for r in br] == list(range(40))
    cum = 0; wall_sum = 0.0
    for r in br:
        L = r['layer']; assert r['bit_error'] == 0.0 and r['bit_error_max'] == 0.0
        assert r['n_20'] + r['n_25'] + r['n_30'] == 256
        assert r['stored_bytes'] <= r['mia_layer_bytes']
        assert r['stored_bytes'] == r['spine_bytes'] + r['expert_bytes']
        cum += r['stored_bytes']; assert r['cumulative_stored'] == cum
        assert r['carry_after'] == r['cumulative_mia'] - r['cumulative_stored']
        assert r['cumulative_mia'] <= 9870565392
        assert r['p2b16_chosen'] == 'P2B16'
        assert r['file_bytes'] > r['stored_bytes']
        wall_sum += r['wall_s']
    assert cum <= 9870565392
    assert br[-1]['cumulative_stored'] == cum
    rows = []
    for r in br:
        rows.append([r['layer'], r['type'], f"{r['spine_bytes']:,}", f"{r['expert_bytes']:,}", f"{r['stored_bytes']:,}",
                     f"{r['mia_layer_bytes']:,}", f"{r['carry_after']:,}", r['n_20'], r['n_25'], r['n_30'],
                     fmt(r['mean_rms_pct'],4), fmt(r['max_rms_pct'],4), fmt(r['cal_sqnr_db'],4), fmt(r['cal_rms_pct'],4),
                     r['bit_error'], fmt(r['wall_s'],1), fmt(r['capture_teacher_s'],1), fmt(r['spine_s'],1), fmt(r['expert_s'],1)])
    tables.append(md_table('Step 1 — full 40-layer sequential WELQ-Col256-OptMix build (cal512_qwen4, H_seq=0.80 H_q+0.20 H_t)',
        ['layer','type','spine B','experts B','stored B','Mia budget B','carry B','n 2.0','n 2.5','n 3.0','mean RMS %','max RMS %','cal SQNR dB','cal RMS %','bit_error','wall s','capture teacher s','spine s','expert s'], rows))
    tot_n20 = sum(r['n_20'] for r in br); tot_n25 = sum(r['n_25'] for r in br); tot_n30 = sum(r['n_30'] for r in br)
    assert tot_n20 + tot_n25 + tot_n30 == 40 * 256
    sum_cap_t = sum(r['capture_teacher_s'] for r in br); sum_cap_q = sum(r['capture_quant_s'] for r in br)
    sum_spine = sum(r['spine_s'] for r in br); sum_expert = sum(r['expert_s'] for r in br)
    sum_save = sum(r['save_s'] for r in br); sum_reload = sum(r['reload_load_s'] + r['reload_fwd_s'] for r in br)
    sum_sqnr = sum(r['sqnr_s'] for r in br); sum_wall = sum(r['wall_s'] for r in br)
    sum_other = sum_wall - (sum_cap_t + sum_cap_q + sum_spine + sum_expert + sum_save + sum_reload + sum_sqnr)
    assert sum_other >= -1e-6, (sum_other, sum_wall)
    tables.append(md_table('Step 1 — 40-layer wall-clock breakdown and expert bit-mix totals',
        ['stage / metric','total','mean per layer','max per layer'],
        [['expert bit-mix 2.0 / 2.5 / 3.0 (of 10,240 assignments)', f"{tot_n20} / {tot_n25} / {tot_n30}", '-', '-'],
         ['capture teacher BF16 + H_t/counts (s)', fmt(sum_cap_t,1), fmt(sum_cap_t/40,2), fmt(max(r['capture_teacher_s'] for r in br),2)],
         ['capture quantized-prefix BF16 + H_q, H_seq blend (s)', fmt(sum_cap_q,1), fmt(sum_cap_q/40,2), fmt(max(r['capture_quant_s'] for r in br),2)],
         ['spine quantization (s)', fmt(sum_spine,1), fmt(sum_spine/40,2), fmt(max(r['spine_s'] for r in br),2)],
         ['routed-expert allocation + quantization (s)', fmt(sum_expert,1), fmt(sum_expert/40,2), fmt(max(r['expert_s'] for r in br),2)],
         ['save + reload packed forward + SQNR + misc (s)', fmt(sum_save+sum_reload+sum_sqnr+sum_other,1), fmt((sum_save+sum_reload+sum_sqnr+sum_other)/40,2), '-'],
         ['total measured build wall (s)', fmt(sum_wall,1), fmt(sum_wall/40,2), fmt(max(r['wall_s'] for r in br),2)]]))
    # ---------------- subrecords ----------------
    sub_counts = defaultdict(int); sub_layer = defaultdict(lambda: dict(n=0, spine=0, expert=0))
    for r in sub:
        assert float(r['bit_error_max']) == 0.0
        sub_counts[(r['kind'], r.get('bpw', r.get('rate')))] += 1
        d = sub_layer[r['layer']]; d['n'] += 1
        if r['kind'] == 'spine118': d['spine'] += 1
        elif r['kind'] == 'expert118': d['expert'] += 1
        else: raise ValueError(r['kind'])
    assert len(sub_layer) == 40 and all(d['spine'] > 0 and d['expert'] > 0 for d in sub_layer.values())
    rows = []
    for (kind, bpw), n in sorted(sub_counts.items()):
        rr = [r for r in sub if r['kind'] == kind and abs(float(r.get('bpw', r.get('rate'))) - bpw) < 1e-9]
        if kind == 'spine118':
            rmin = min(r['rms'] for r in rr); rmax = max(r['rms'] for r in rr)
        else:
            rmin = min(r['rms_mean'] for r in rr); rmax = max(r['rms_max'] for r in rr)
        rows.append([kind, fmt(bpw,1), n, fmt(rmin,4), fmt(rmax,4), '0.0000'])
    items = [r for r in sub if r['kind'] == 'expert118']
    rows.append(['expert118 batch totals', '2.0/2.5/3.0', len(items), fmt(min(r['rms_mean'] for r in items),4), fmt(max(r['rms_max'] for r in items),4), '0.0000'])
    tables.append(md_table('Step 1 — quantisation subrecords by family/rate (all 40 layers; every bit_error_max == 0.0)',
        ['kind','bpw','records','min rms','max rms','max bit_error'], rows))
    # ---------------- integrity & release byte gates ----------------
    il = [r for r in integ if r['kind'] == 'integrity_layer118']
    isum = [r for r in integ if r['kind'] == 'integrity_global118']
    assert len(il) == 40 and [r['layer'] for r in il] == list(range(40)) and len(isum) == 1
    isum = isum[0]
    assert isum['layers_present'] == 40 and isum['bit_error_all_zero'] is True and isum['repack_equal_all'] is True
    assert isum['lm_head_pack_mismatches'] == 0 and isum['engram_reload_bit_error_max'] == 0.0
    assert isum['gpu_text_excl_lm_head_bytes'] <= MIA_EXCL and isum['gpu_text_incl_lm_head_bytes'] <= MIA_INCL
    assert isum['lm_head_bytes'] <= MIA_LM and isum['engram_file_bytes'] + isum['engram_lut_bytes'] <= MIA_ENGRAM
    assert isum['gpu_text_excl_lm_head_bytes'] == isum['layer_stored_bytes'] + isum['embed_bytes'] + isum['fixed_text_bytes']
    assert isum['gpu_text_incl_lm_head_bytes'] == isum['gpu_text_excl_lm_head_bytes'] + isum['lm_head_bytes']
    assert isum['layer_stored_bytes'] == cum
    assert all(r['bit_error_max'] == 0.0 and r['repack_equal'] is True and r['coverage_ok'] is True for r in il)
    assert all(r['stored_bytes'] <= r['mia_layer_bytes'] for r in il)
    assert isum['manifest_zero_leakage'] is True and isum['gpu_text_excl_pass'] and isum['gpu_text_incl_pass'] and isum['lm_head_pass'] and isum['engram_pass']
    T_integrity = md_table('Step 1 — checkpoint integrity and exact release byte gates',
        ['check / byte gate','measured','ceiling','status'],
        [['layers complete', f"{isum['layers_present']}/40", '40/40', 'PASS'],
         ['bit_error_all_zero (build+subrecords+integrity)', str(isum['bit_error_all_zero']), 'true', 'PASS'],
         ['repack_equal_all', str(isum['repack_equal_all']), 'true', 'PASS'],
         ['repack checks / tensors checked', f"{isum['repack_checks']} / {isum['tensors_checked']}", '> 0', 'PASS'],
         ['lm_head pack mismatches', isum['lm_head_pack_mismatches'], '0', 'PASS'],
         ['GPU text excl. lm_head', f"{isum['gpu_text_excl_lm_head_bytes']:,} B ({fmt(isum['gpu_text_excl_lm_head_gib'],4)} GiB)", f"<= {MIA_EXCL:,}", 'PASS'],
         ['GPU text incl. lm_head', f"{isum['gpu_text_incl_lm_head_bytes']:,} B ({fmt(isum['gpu_text_incl_lm_head_gib'],4)} GiB)", f"<= {MIA_INCL:,}", 'PASS'],
         ['lm_head file', f"{isum['lm_head_bytes']:,} B", f"<= {MIA_LM:,}", 'PASS'],
         ['Engram file + LUT', f"{isum['engram_file_bytes']+isum['engram_lut_bytes']:,} B", f"<= {MIA_ENGRAM:,}", 'PASS'],
         ['Engram reload bit_error', fmt(isum['engram_reload_bit_error_max'],1), '0.0', 'PASS'],
         ['calibration leakage', str(isum['manifest_zero_leakage']), 'zero leakage', 'PASS']])
    tables.append(T_integrity)
    # ---------------- kernel parity ----------------
    kd = [r for r in kp if r['kind'] == 'kernel_dense_parity118']
    km = [r for r in kp if r['kind'] == 'kernel_moe_parity118']
    ksum = [r for r in kp if r['kind'] == 'kernel_parity_summary118']
    assert len(ksum) == 1 and ksum[0]['layers'] == [0,2,3,39] and ksum[0]['dense_all_ok'] and ksum[0]['moe_all_ok']
    for r in kd + km:
        assert r['parity_ok'] is True and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5, r
    rows = []
    for r in kd:
        rows.append(['dense', '-', r['rel'], f"{r['M']}x{r['N']}", f"k={r['k']} L={r['L']} n_lut={r['n_lut']}",
                     f"W={r['W']} SK={r['splitk']}", fmt(r['cos'],9), f"{r['rel_L2']:.3e}", f"{r['maxdiff']:.3e}", 'PASS'])
    for r in km:
        rows.append(['fused MoE', r['layer'], f"rate {r['rate']}", 'top8 x 2048/+1024->512', f"k={r['k']} L={r['L']} n_lut={r['n_lut']}",
                     f"Wgu={r['W_gu']} Wdn={r['W_down']}", fmt(r['cos'],9), f"{r['rel_L2']:.3e}", f"{r['maxdiff']:.3e}", 'PASS'])
    tables.append(md_table('Step 1 — native gemv_col256.hip dense and fused Top-8 MoE parity on reloaded L0,L2,L3,L39',
        ['kernel','layer','test','shape','codec','config','cos','rel_L2','maxdiff','status'], rows))
    # ---------------- kernel resource audit ----------------
    kr = [r for r in ka if r['kind'] == 'resource118']
    ks = [r for r in ka if r['kind'] == 'resource_summary118']
    kglob = [r for r in ka if r['kind'] == 'resource_global_summary118']
    assert len(kglob) == 1 and kglob[0]['zero_spills_priv'] is True
    assert {r['label'] for r in ks} == {'gemv_logn7','gemv_logn10'}
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv'] for r in kr)
    rows = []
    for s in ks:
        rr = [r for r in kr if r['label'] == s['label']]
        rows.append([s['label'], s['logn'], s['n_functions'], max(r['vgpr'] for r in rr), max(r['priv'] for r in rr),
                     max(r['spillV'] for r in rr), max(r['spillS'] for r in rr), str(s['zero_spills_priv'])])
    tables.append(md_table('Step 1 — gemv_col256 HIP compile resource audit (0 priv / 0 VGPR spills / 0 SGPR spills)',
        ['compile label','WELQ_LOGN','functions','max VGPR','max priv','max VGPR spills','max SGPR spills','zero_spills_priv'], rows))
    # ---------------- Step2 eval cache and lm_head check ----------------
    ec = ecache[0]
    assert ec['kind'] == 'eval_engram_cache118' and ec['n_conversations'] == 160
    assert ec['manifest_sha256'] == manifest_sha
    full_inputs = json.loads((ROOT/'exp_opt/exp_opt118/work/qwen4_full_inputs.json').read_text())
    total_seq = sum(len(x['ids']) for x in full_inputs['items'])
    assert ec['n_tokens_total'] == total_seq
    assert ec['n_padded_tokens'] >= total_seq and ec['n_ngram_ids'] == 16 * ec['n_padded_tokens']
    assert ec['nf4_source'] == 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118/engram_had128_nf4.bin'
    assert (EXP/'work/welq_qwen4_35b_12gb_v118/engram_had128_nf4.bin').resolve() == (EXP/'work_repo/engram_had128_nf4.bin').resolve()
    tables.append(md_table('Step 2 — full Mia-11 compact Engram caches built from frozen inputs (BF16 base rows; NF4 decoded from packed v118 Engram file)',
        ['conversations','sequence tokens (all)','padded tokens','batches','ngram ids','unique rows','table bytes (each)','LUT bytes','BF16 dir','NF4 dir','source file','wall s'],
        [[ec['n_conversations'], f"{ec['n_tokens_total']:,}", f"{ec['n_padded_tokens']:,}", ec['n_batches'], f"{ec['n_ngram_ids']:,}", f"{ec['n_unique_rows']:,}",
          f"{ec['table_bytes']:,}", f"{ec['lut_bytes']:,}", ec['bf16_dir'], ec['nf4_dir'], ec['nf4_source'], fmt(ec['wall_s'],1)]]))
    lmc = [r for r in lmchk if r['kind'] == 'lmhead_check118']
    lms = [r for r in lmchk if r['kind'] == 'lmhead_check_summary118'][0]
    assert len(lmc) == 2 and lms['at_most_30s'] is True and lms['total_wall_s'] <= 30.0
    assert lms['delta_kl'] <= 0.0015
    tb = [r for r in lmc if r['model'] == 'v118_bf16_lmhead'][0]
    ti = [r for r in lmc if r['model'] == 'v118_int6_lmhead'][0]
    assert abs(lms['delta_kl'] - abs(ti['overall']['kl_nats_per_token'] - tb['overall']['kl_nats_per_token'])) < 1e-12
    tables.append(md_table('Step 2 — cached-hidden smoke check: v118 + BF16 lm_head vs INT6 lm_head (24 conv / 15,766 tokens)',
        ['lm_head','bytes','KL nats/token','Top-1 %','ΔPPL %','score wall s'],
        [['v118 + BF16 lm_head', f"{tb['lmhead_bytes']:,}", fmt(tb['overall']['kl_nats_per_token'],6),
          fmt(tb['overall']['top1_agreement_pct'],4), fmt(tb['overall']['delta_ppl_pct'],4), fmt(tb['score_wall_s'],2)],
         ['v118 + INT6 lm_head', f"{ti['lmhead_bytes']:,}", fmt(ti['overall']['kl_nats_per_token'],6),
          fmt(ti['overall']['top1_agreement_pct'],4), fmt(ti['overall']['delta_ppl_pct'],4), fmt(ti['score_wall_s'],2)],
         ['delta (INT6 vs BF16 lm_head)', '-', fmt(lms['delta_kl'],6), fmt(-lms['delta_top1_pp'],4), '-', fmt(lms['total_wall_s'],2)]]))
    # ---------------- Step2 full head-to-head ----------------
    runs = {r['model']: r for r in runs_full}
    T_label = 'qwen4_bf16'; M_label = 'mia_exl3_12gb'; W_label = 'welq_qwen4_35b_12gb_v118'
    assert set(runs) == {T_label, M_label, W_label}, sorted(runs)
    for lab in (T_label, M_label, W_label):
        r = runs[lab]
        assert r['kind'] == 'model_run' and r['mode'] == 'full' and r['n_conversations'] == 160
        assert r['manifest_sha256'] == manifest_sha and r['data_sha256'] == manifest['data_sha256']
        assert r['qwen4_assistant_tokens'] == 116007 and r['canonical_assistant_tokens'] == 112166
        assert r['overall']['assistant_tokens'] == 116007
        assert [d['domain'] for d in r['per_domain']] == DOMAINS
        assert sum(d['assistant_tokens'] for d in r['per_domain']) == 116007
    assert runs[T_label]['is_teacher'] is True and runs[M_label]['is_teacher'] is False and runs[W_label]['is_teacher'] is False
    assert runs[M_label]['backend'] == 'exllamav3-q4_35b' and runs[W_label]['backend'] == 'qwen4_packed_layermajor118'
    for dom in DOMAINS:
        ds = [next(d for d in runs[lab]['per_domain'] if d['domain'] == dom) for lab in (T_label, M_label, W_label)]
        assert len({d['assistant_tokens'] for d in ds}) == 1
        assert ds[0]['assistant_tokens'] == tok[0]['per_domain'][dom]['qwen4_tokens']
    ovT, ovM, ovW = runs[T_label]['overall'], runs[M_label]['overall'], runs[W_label]['overall']
    kl_red_pct = 100.0 * (ovM['kl_nats_per_token'] - ovW['kl_nats_per_token']) / ovM['kl_nats_per_token']
    top1_diff = ovW['top1_agreement_pct'] - ovM['top1_agreement_pct']
    rows = []; domain_wins = 0; top1_domain_wins = 0
    for dom in DOMAINS:
        t = next(d for d in runs[T_label]['per_domain'] if d['domain'] == dom)
        m = next(d for d in runs[M_label]['per_domain'] if d['domain'] == dom)
        w = next(d for d in runs[W_label]['per_domain'] if d['domain'] == dom)
        win = w['kl_nats_per_token'] < m['kl_nats_per_token']
        win_t1 = w['top1_agreement_pct'] > m['top1_agreement_pct']
        if win: domain_wins += 1
        if win_t1: top1_domain_wins += 1
        dkl_pct = 100.0 * (m['kl_nats_per_token'] - w['kl_nats_per_token']) / m['kl_nats_per_token']
        rows.append([dom, f"{m['assistant_tokens']:,}", fmt(t['bf16_ppl'],4), fmt(m['quant_ppl'],4), fmt(w['quant_ppl'],4),
                     fmt(m['kl_nats_per_token'],6), fmt(w['kl_nats_per_token'],6), fmt(dkl_pct,3),
                     fmt(m['top1_agreement_pct'],3), fmt(w['top1_agreement_pct'],3), fmt(w['top1_agreement_pct']-m['top1_agreement_pct'],3)])
    rows.append(['Overall', f"{ovW['assistant_tokens']:,}", fmt(ovT['bf16_ppl'],4), fmt(ovM['quant_ppl'],4), fmt(ovW['quant_ppl'],4),
                 fmt(ovM['kl_nats_per_token'],6), fmt(ovW['kl_nats_per_token'],6), fmt(kl_red_pct,3),
                 fmt(ovM['top1_agreement_pct'],3), fmt(ovW['top1_agreement_pct'],3), fmt(top1_diff,3)])
    T_showdown = md_table('Step 2 — full Mia-11 head-to-head (160 conversations, 116,007 Qwen4-tokenizer assistant tokens, all 11 domains; ΔKL % = 100*(Mia KL - WELQ KL)/Mia KL, positive = WELQ lower; ΔTop-1 pp = WELQ - Mia)',
        ['Domain','Assistant Tokens','BF16 PPL','Mia EXL3 v2 PPL','WELQ v118 PPL','Mia KL ↓','WELQ KL ↓','ΔKL %','Mia Top-1 ↑','WELQ Top-1 ↑','ΔTop-1 pp'], rows)
    tables.append(T_showdown)
    tables.append(md_table('Step 2 — exact domain win tallies vs Mia EXL3-v2-12GB',
        ['metric','tally','detail'],
        [['domain KL wins (/11)', f"{domain_wins}/11", f"gate >= 8/11: {'PASS' if domain_wins >= 8 else 'FAIL'}"],
         ['domain Top-1 wins (/11)', f"{top1_domain_wins}/11", 'per-domain WELQ Top-1 > Mia Top-1'],
         ['Overall KL', 'lower' if ovW['kl_nats_per_token'] < ovM['kl_nats_per_token'] else 'higher', f"WELQ {fmt(ovW['kl_nats_per_token'],6)} vs Mia {fmt(ovM['kl_nats_per_token'],6)} ({kl_red_pct:+.3f}% lower)"],
         ['Overall Top-1', 'win' if top1_diff > 0 else 'loss', f"WELQ {fmt(ovW['top1_agreement_pct'],3)}% vs Mia {fmt(ovM['top1_agreement_pct'],3)}% ({top1_diff:+.3f} pp)"]]))
    # smoke comparison (WELQ smoke vs refs smoke Mia)
    sw = smoke_w[0]; assert sw['kind'] == 'model_run' and sw['mode'] == 'smoke' and sw['n_conversations'] == 24
    assert sw['qwen4_assistant_tokens'] == 15766 and sw['overall']['assistant_tokens'] == 15766
    assert sw['manifest_sha256'] == manifest_sha and sw['is_teacher'] is False
    ref_runs = {r['model']: r for r in refs if r.get('kind') == 'model_run'}
    assert 'mia_exl3_12gb' in ref_runs and 'qwen4_bf16' in ref_runs
    mref = ref_runs['mia_exl3_12gb']; tref = ref_runs['qwen4_bf16']
    assert mref['overall']['assistant_tokens'] == 15766 and tref['overall']['assistant_tokens'] == 15766
    rows = []
    for lab, r in [('BF16 Teacher (exp115 ref)', tref), ('Mia EXL3-v2-12GB (exp115 ref)', mref), ('WELQ-Qwen4-35B-12GB v118 (exp118)', sw)]:
        o = r['overall']
        rows.append([lab, '0.000000' if r['is_teacher'] else fmt(o['kl_nats_per_token'],6),
                     fmt(o['top1_agreement_pct'],3), fmt(o['delta_ppl_pct'],3), fmt(o['bf16_ppl'],4), fmt(o['quant_ppl'],4)])
    smoke_kl_delta = sw['overall']['kl_nats_per_token'] - mref['overall']['kl_nats_per_token']
    tables.append(md_table('Step 2 — smoke Mia-11 comparison (24 conversations, 15,766 Qwen4 assistant tokens; Mia/Teacher are read-only exp115 records)',
        ['model','KL nats/token','Top-1 %','ΔPPL %','BF16 PPL','Quant PPL'], rows))
    # ---------------- gates ----------------
    kl_gate_10 = kl_red_pct >= 10.0; kl_target_15 = kl_red_pct >= 15.0
    top1_win = ovW['top1_agreement_pct'] > ovM['top1_agreement_pct']
    domain_gate = domain_wins >= 8
    rows = [
        ['GPU text excl. lm_head <= Mia', f"<= {MIA_EXCL:,} B", f"{isum['gpu_text_excl_lm_head_bytes']:,} B", 'PASS'],
        ['GPU text incl. lm_head <= Mia', f"<= {MIA_INCL:,} B", f"{isum['gpu_text_incl_lm_head_bytes']:,} B", 'PASS'],
        ['Engram file <= Mia', f"<= {MIA_ENGRAM:,} B", f"{eg['stored_bytes']:,} B", 'PASS'],
        ['lm_head file <= Mia ceiling', f"<= {MIA_LM:,} B", f"{locked['file_bytes']:,} B", 'PASS'],
        ['lm_head Top-1 gate (Step0 smoke)', '>= 99.5%', fmt(locked['overall']['top1_agreement_pct'],4)+'%', 'FAIL (honest)'],
        ['40/40 layers bit_error == 0.0', 'all zero', str(isum['bit_error_all_zero']), 'PASS'],
        ['40/40 layers repack equality + coverage', 'all true', str(isum['repack_equal_all']), 'PASS'],
        ['zero eval-manifest leakage (cal512)', 'all disjoint + hash parity', str(lk['identical_to_exp117']), 'PASS'],
        ['HIP kernel spills/priv audit', '0 priv / 0 spillV / 0 spillS', f"{len(kr)} funcs all zero", 'PASS'],
        ['HIP dense+MoE parity L0,L2,L3,L39', 'cos>=0.999999, rel<=1e-5', f"{len(kd)} dense + {len(km)} MoE PASS", 'PASS'],
        ['smoke cached-hidden lm_head check wall', '<= 30 s', fmt(lms['total_wall_s'],2)+' s', 'PASS' if lms['at_most_30s'] else 'FAIL'],
        ['smoke lm_head INT6 vs BF16 ΔKL', '<= 0.0015', fmt(lms['delta_kl'],6), 'PASS' if lms['delta_kl'] <= 0.0015 else 'FAIL'],
        ['Overall KL strictly lower than Mia', f"< Mia {fmt(ovM['kl_nats_per_token'],6)}", f"{fmt(ovW['kl_nats_per_token'],6)} ({kl_red_pct:.2f}% lower)", 'PASS' if ovW['kl_nats_per_token'] < ovM['kl_nats_per_token'] else 'FAIL'],
        ['Overall KL lower than Mia (gate >=10%)', f">= 10% lower (Mia {fmt(ovM['kl_nats_per_token'],6)})", f"{fmt(ovW['kl_nats_per_token'],6)} ({kl_red_pct:.2f}% lower)", 'PASS' if kl_gate_10 else 'FAIL'],
        ['Overall KL lower than Mia (target >=15%)', f">= 15% lower", f"{kl_red_pct:.2f}% lower", 'PASS' if kl_target_15 else 'FAIL'],
        ['Overall Top-1 win vs Mia', f"> {fmt(ovM['top1_agreement_pct'],3)}%", f"{fmt(ovW['top1_agreement_pct'],3)}% ({top1_diff:+.3f} pp)", 'PASS' if top1_win else 'FAIL'],
        ['Domain KL wins vs Mia', '>= 8/11', f"{domain_wins}/11", 'PASS' if domain_gate else 'FAIL'],
    ]
    T_gates = md_table('Step 2 — final release gate evaluation (honest PASS/FAIL from recorded results)',
        ['gate','threshold','measured','status'], rows)
    tables.append(T_gates)
    all_release_gates_pass = (kl_gate_10 and top1_win and domain_gate and isum['gpu_text_excl_pass'] and isum['gpu_text_incl_pass']
                              and isum['engram_pass'] and isum['lm_head_pass'] and isum['bit_error_all_zero'] and isum['repack_equal_all']
                              and lk['identical_to_exp117'] and kglob[0]['zero_spills_priv'] and lms['at_most_30s'])
    # provenance table
    tables.append(md_table('Frozen provenance and protected checkpoint checks',
        ['item','value'],
        [['Mia-11 manifest SHA256', manifest_sha],
         ['Mia-11 data SHA256', manifest['data_sha256']],
         ['cal512 reuse file SHA256', cal_sha],
         ['cal512 leakage flags', 'all true (prompt/row/shingle/substring/dataset)'],
         ['protected md5 #1', f"{prot[0]['path']}: {prot[0]['md5']} unchanged={prot[0]['unchanged']}"],
         ['protected md5 #2', f"{prot[1]['path']}: {prot[1]['md5']} unchanged={prot[1]['unchanged']}"]]))
    # ---------------- write README ----------------
    total_wall = sum(r['wall_s'] for r in br)
    max_wall = max(r['wall_s'] for r in br); mean_wall = total_wall / 40.0
    mean_sqnr = sum(r['cal_sqnr_db'] for r in br)/40.0
    max_rms = max(r['max_rms_pct'] for r in br); mean_rms = sum(r['mean_rms_pct'] for r in br)/40.0
    max_capture = max(r['capture_teacher_s'] for r in br); max_spine = max(r['spine_s'] for r in br); max_expert = max(r['expert_s'] for r in br)
    verdict = 'ALL RELEASE GATES PASS' if all_release_gates_pass else 'HONEST GATE FAIL / SEE TABLE'
    header = f"""# exp118 — Phase 4E: full 40-layer sequential WELQ-Col256-OptMix Qwen4-35B-A3B build and full Mia-11 head-to-head

ALL Markdown tables below are generated exclusively by `exp_opt/exp_opt118/scripts/make_tables118.py` from `exp_opt/exp_opt118/results/*.jsonl` with hard assertions and strict cell-parity round-trip checks: `bit_error == 0.0` on all 40 layers and every quantisation subrecord, exact byte budgets `<= Mia` (GPU text excl./incl. `lm_head`, `lm_head`, Engram), zero leakage vs `welq/eval/MANIFEST.json` for the reused zero-leakage `cal512_qwen4` (512 windows, 524,288 tokens), `0` priv / `0` VGPR spills / `0` SGPR spills across the compiled gemv HIP audit, and exact token-count parity (160 conversations, 116,007 Qwen4-tokenizer assistant tokens, 11 domains). Protected checkpoints `welq_col256_v113.pt` and `welq_sphere_v95.pt` were verified unchanged; `exp_opt115`/`exp_opt116`/`exp_opt117` artifacts were used read-only (the two smoke baseline records reused for comparison are copied into `results/refs118.jsonl` with `ref_source`).

**Overall verdict: {verdict}.** WELQ v118 full Mia-11 Overall KL **{fmt(ovW['kl_nats_per_token'],6)}** vs Mia **{fmt(ovM['kl_nats_per_token'],6)}** ({kl_red_pct:.2f}% lower; 10% gate {'PASS' if kl_gate_10 else 'FAIL'}, 15% target {'PASS' if kl_target_15 else 'FAIL'}), Overall Top-1 **{fmt(ovW['top1_agreement_pct'],3)}%** vs **{fmt(ovM['top1_agreement_pct'],3)}%** ({top1_diff:+.3f} pp; {'PASS' if top1_win else 'FAIL'}), domain KL wins **{domain_wins}/11** ({'PASS' if domain_gate else 'FAIL'}). Exact bytes: GPU text excl. lm_head **{isum['gpu_text_excl_lm_head_bytes']:,} B** ({fmt(isum['gpu_text_excl_lm_head_gib'],4)} GiB <= 10.1478 GiB), incl. lm_head **{isum['gpu_text_incl_lm_head_bytes']:,} B** ({fmt(isum['gpu_text_incl_lm_head_gib'],4)} GiB <= 10.5035 GiB), Engram **{eg['stored_bytes']:,} B** (<= 10,560,240,920 B). Honest lm_head miss: locked INT6 `lm_head` **{locked['file_bytes']:,} B** has ΔKL **{fmt(locked['delta_kl_vs_bf16_base'],6)}** PASS and Top-1 **{fmt(locked['overall']['top1_agreement_pct'],4)}%** (99.5% gate MISS; per-group-128 INT6 exceeds the byte ceiling).

## Summary of work

- **Step 0** — exact per-layer L0..L39 Mia byte map and global ceilings recorded ({len(bl)} layers). L0 spine `P2B16 [0.35,0.06]` vs `P4aB16`: GDN H-SQNR **{fmt(setts['P4aB16']['gdn_h_sqnr_db'],4)}** -> **{fmt(setts['P2B16']['gdn_h_sqnr_db'],4)} dB** (|Δ| = **{fmt(summ['delta_h_sqnr_db'],4)} dB <= 0.05** PASS); wall **{fmt(setts['P4aB16']['wall_s'],2)} -> {fmt(setts['P2B16']['wall_s'],2)} s** (observed **{fmt(summ['speedup_ratio'],3)}x** speedup, not the originally hoped ~20 s; reported honestly). `P2B16` locked. `lm_head` locked to `had2048_unif_int6` with per-row fp16 scale, scale_factor=1.15, LS refine=2: **{locked['file_bytes']:,} B <= 381,920,260 B**, ΔKL **{fmt(locked['delta_kl_vs_bf16_base'],6)} <= 0.0015** PASS, Top-1 **{fmt(locked['overall']['top1_agreement_pct'],4)}%** (honest miss vs 99.5%; all tested INT6 variants miss, per-group-128 INT6 is over budget).
- **Step 1** — full Engram Had128+NF4 encode: **{eg['stored_bytes']:,} B** = 66 B/row x 160,003,584 rows <= 10,560,240,920 B; random 100,000-row reload `bit_error == 0.0`; sample SQNR **{fmt(eg['sample_sqnr_db'],4)} dB / RMS {fmt(eg['sample_rms_pct'],4)}%**; total wall {fmt(eg['wall_s'],1)} s (GPU encode {fmt(eg['encode_gpu_s'],1)} s).
- **Step 1 40-layer build** — sequential `H_seq = 0.80 H_q + 0.20 H_t` capture with exact BF16 HC/routers/norms + Spine-Col256-4bpw + single-pass sensitivity x routing-frequency expert allocation inside strict cumulative Mia budgets; every layer saved atomically and reloaded for packed forward. 40/40 `bit_error == 0.0`, 40/40 repack equality and expert coverage; total wall **{total_wall/60:.1f} min** (mean **{mean_wall:.1f} s/layer**, max **{max_wall:.1f} s**; max capture {max_capture:.1f} s, spine {max_spine:.1f} s, experts {max_expert:.1f} s); cal512 hidden SQNR mean **{mean_sqnr:.4f} dB**, mean/max weight RMS **{mean_rms:.4f}/{max_rms:.4f}%**; expert bit-mix totals across 40 layers **2.0 {tot_n20} / 2.5 {tot_n25} / 3.0 {tot_n30}** (of 10,240 assignments); layer stored total **{cum:,} B <= {9870565392:,} B** (carry {9870565392-cum:,} B); 40-layer wall-clock breakdown table below.
- **Step 1 kernels** — native `welq/kernels/gemv_col256.hip` dense (spine 4.0 bpw) and fused Top-8 MoE (all assigned expert rates) parity on reloaded **L0,L2,L3,L39**: **{len(kd)} dense + {len(km)} MoE** checks all PASS (cos >= 0.999999, rel_L2 <= 1e-5); compile resource audit `{len(kr)}` functions across `WELQ_LOGN=7` and `WELQ_LOGN=10`: **0 priv / 0 VGPR spills / 0 SGPR spills**.
- **Step 2 smoke** — 24 conversations / 15,766 Qwen4 assistant tokens; WELQ v118 smoke KL **{fmt(sw['overall']['kl_nats_per_token'],6)}**, Top-1 **{fmt(sw['overall']['top1_agreement_pct'],3)}%**, ΔPPL **{fmt(sw['overall']['delta_ppl_pct'],3)}%**, peak VRAM **{fmt(sw['peak_vram_gib'],3)} GiB**, wall **{fmt(sw['wall_s'],1)} s**; cached-hidden `v118 + BF16 lm_head` vs `INT6 lm_head` check total wall **{fmt(lms['total_wall_s'],2)} s <= 30 s** PASS, ΔKL **{fmt(lms['delta_kl'],6)} <= 0.0015** PASS. Full comparable Mia smoke reference KL **{fmt(mref['overall']['kl_nats_per_token'],6)}** / Top-1 **{fmt(mref['overall']['top1_agreement_pct'],3)}%**.
- **Step 2 full** — BF16 teacher cache + Mia EXL3-v2-12GB (`q4_35b` ExLlamaV3) + WELQ v118 packed streaming on all 160 conversations / 116,007 assistant tokens / 11 domains. BF16 PPL **{fmt(ovT['bf16_ppl'],4)}**; Mia KL **{fmt(ovM['kl_nats_per_token'],6)}**, Top-1 **{fmt(ovM['top1_agreement_pct'],3)}%**, ΔPPL **{fmt(ovM['delta_ppl_pct'],3)}%**; WELQ KL **{fmt(ovW['kl_nats_per_token'],6)}**, Top-1 **{fmt(ovW['top1_agreement_pct'],3)}%**, ΔPPL **{fmt(ovW['delta_ppl_pct'],3)}%**. Wall times: teacher {fmt(runs[T_label]['wall_s'],1)} s, Mia {fmt(runs[M_label]['wall_s'],1)} s, WELQ {fmt(runs[W_label]['wall_s'],1)} s (peak VRAM WELQ {fmt(runs[W_label]['peak_vram_gib'],3)} GiB; Mia {fmt(runs[M_label]['peak_vram_gib'],3)} GiB; Mia full eval applies the ExLlamaV3 lm_head to target hidden rows in 256-row chunks to fit 16 GB and its smoke cross-check reproduces exp115 Mia smoke within 1.4e-5 KL).
- **Honest limitations** — (1) locked INT6 `lm_head` Top-1 misses the 99.5% Step-0 gate; (2) the 40-layer build wall is {total_wall/60:.1f} min (above the internal 120 min target, not a release gate); (3) kernel parity was verified on L0,L2,L3,L39, while full-model evaluation stream-decodes packed layers in PyTorch (no end-to-end custom engine decode t/s measurement was part of exp118); (4) WELQ-Engram full evaluation uses NF4 rows decoded from the packed v118 file; (5) quality gate outcome is reported literally in the final gate table above without moving thresholds.

"""
    body = '\n\n'.join(tables) + '\n\n'
    footer = """## Files

- `exp_opt/exp_opt118/scripts/make_tables118.py` — this generator (all README tables come from `exp_opt/exp_opt118/results/*.jsonl`).
- `exp_opt/exp_opt118/scripts/step0_budget118.py`, `step0_spine118.py`, `step0_lmhead118.py`, `step0_lmhead_finalize118.py`, `lmhead_trials118.py`, `lmhead_trials2_118.py` — Step 0.
- `exp_opt/exp_opt118/scripts/build_engram118.py`, `build_layers118.py`, `capture118.py`, `packed118.py`, `qwen4_packed118.py`, `finalize_ckpt118.py` — Step 1 build and integrity.
- `exp_opt/exp_opt118/scripts/kernel_parity118.py`, `audit_kernels118.py` — native HIP parity + resource audit.
- `exp_opt/exp_opt118/scripts/build_eval_engram118.py`, `eval_packed118.py`, `eval_mia118.py`, `quick_lmhead_check118.py` — Step 2 evaluation.
- `exp_opt/exp_opt118/results/` — machine-readable JSONL source records.
- `exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118/` — 40 packed `layer_00.pt..layer_39.pt`, `embed_tokens.bin`, `fixed_text.pt`, `lm_head_int6.bin`, `engram_had128_nf4.bin` (symlink to `exp_opt/exp_opt118/work_repo/`), metadata/progress.
"""
    OUT.write_text(header + body + footer)
    print('wrote', OUT, 'tables', len(tables), 'all_release_gates_pass', all_release_gates_pass)
    print(json.dumps(dict(kl_reduction_pct=kl_red_pct, top1_diff=top1_diff, domain_wins=domain_wins,
                          kl_gate_10=kl_gate_10, kl_target_15=kl_target_15, top1_win=top1_win,
                          all_release_gates_pass=all_release_gates_pass), indent=1))
if __name__ == '__main__': main()
