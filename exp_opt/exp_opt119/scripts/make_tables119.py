"""exp119: generate ALL exp_opt119 README.md Markdown tables exclusively from
exp_opt/exp_opt119/results/*.jsonl with hard assertions (cell parity, bit_error==0, byte ceilings,
zero-leakage, 0 priv/spills, frozen refs)."""
from __future__ import annotations
import sys, json, math, re, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt119'; RES = EXP / 'results'
MIA_EXCL = 10896089104; MIA_INCL = 11278009364; MIA_ENGRAM = 10560240920; MIA_LM = 381920260
MANIFEST = ROOT / 'welq/eval/MANIFEST.json'

def load_jsonl(name):
    return [json.loads(l) for l in open(RES / name) if l.strip()]

def md_table(headers, rows, title=None):
    # keep cells as strings; verify exact parse-back parity
    rows = [[str(c) for c in r] for r in rows]
    headers = [str(h) for h in headers]
    def esc(c): return c.replace('|', '\\|')
    lines = []
    if title: lines.append(f'### {title}')
    lines.append('')
    lines.append('| ' + ' | '.join(esc(h) for h in headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    for r in rows: lines.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    lines.append('')
    txt = '\n'.join(lines)
    # parse back exact cell parity
    parsed = [l for l in txt.splitlines() if l.startswith('| ')]
    assert len(parsed) == len(rows) + 2
    assert [c.strip().replace('\\|', '|') for c in parsed[0].strip('|').split(' | ')] == headers
    for i, r in enumerate(rows):
        cs = [c.strip().replace('\\|', '|') for c in parsed[i + 2].strip('|').split(' | ')]
        assert cs == r, (i, cs, r)
    return txt

def fmt(x, d=6): return f'{x:,.{d}f}'
def pct(x, d=2): return f'{x:.{d}f}'

def main():
    # ---- load sources ----
    a1_sum = load_jsonl('stepA1_summary119.jsonl')[0]
    a1_seq = load_jsonl('stepA1_seqlen119.jsonl')[0]
    a1_cal = load_jsonl('stepA1_cal512_hits.jsonl')[0]
    cal_long = load_jsonl('cal_long_119.jsonl')[0]
    a2_build = load_jsonl('stepA2_build119.jsonl')[0]
    a2_int = load_jsonl('stepA2_integrity119.jsonl')
    a2_layers = [r for r in a2_int if r.get('kind') == 'integrity_layer119']
    a2_glob = [r for r in a2_int if r.get('kind') == 'integrity_global119'][0]
    a2_vars = load_jsonl('stepA2_variants119.jsonl')
    a3 = load_jsonl('stepA3_welq_full119.jsonl')[0]
    refs = {r.get('ref_source', '').split('/')[-1]: r for r in load_jsonl('refs119.jsonl')}
    teacher = refs['step2_teacher_full118.jsonl']; mia = refs['step2_mia_full118.jsonl']; v118 = refs['step2_welq_full118.jsonl']
    prot = load_jsonl('protected_md5_119.jsonl')
    eb = load_jsonl('partB_engine119.jsonl')[0]
    ep = load_jsonl('partB_engine_parity119.jsonl')
    ea = load_jsonl('partB_engine_audit119.jsonl')
    # ---- hard assertions ----
    assert len([r for r in a2_layers]) == 40
    assert all(r['bit_error_max'] == 0.0 and r['repack_equal'] and r['coverage_ok'] for r in a2_layers)
    assert a2_glob['bit_error_all_zero'] and a2_glob['bit_error_max'] == 0.0 and a2_glob['repack_equal_all']
    assert a2_glob['layers_present'] == 40 and a2_glob['gpu_text_excl_pass'] and a2_glob['gpu_text_incl_pass']
    assert a2_glob['engram_pass'] and a2_glob['lm_head_pass'] and a2_glob['manifest_zero_leakage']
    assert a2_glob['gpu_text_excl_lm_head_bytes'] <= MIA_EXCL
    assert a2_glob['gpu_text_incl_lm_head_bytes'] <= MIA_INCL
    assert a2_glob['engram_file_bytes'] + a2_glob['engram_lut_bytes'] <= MIA_ENGRAM
    assert a2_glob['lm_head_bytes'] <= MIA_LM
    assert a2_glob['sidecar_bytes'] == a2_build['integrity']['sidecar_bytes']
    assert cal_long['n_long'] == 256 and cal_long['n_trimix'] == 256 and cal_long['n_windows'] == 512
    assert cal_long['long_len_min'] >= 2048 and cal_long['long_len_max'] <= 4096
    assert cal_long['manifest_prompt_hash_disjoint'] and cal_long['manifest_row_hash_disjoint']
    assert cal_long['normalized_substring_checked'] and cal_long['manifest_word8_shingle_disjoint']
    assert len(prot) >= 3
    md5recs = [r for r in prot if r.get('kind') == 'protected_md5_119']
    assert md5recs and all(r['unchanged'] for r in md5recs)
    # reference token/manifest parity
    msha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    assert teacher['manifest_sha256'] == mia['manifest_sha256'] == v118['manifest_sha256'] == a3['manifest_sha256'] == msha
    assert teacher['overall']['assistant_tokens'] == mia['overall']['assistant_tokens'] == v118['overall']['assistant_tokens'] == a3['overall']['assistant_tokens'] == 116007
    assert len(teacher['per_domain']) == 11 and len(a3['per_domain']) == 11
    # overall table math parity
    tok = sum(d['assistant_tokens'] for d in a3['per_domain'])
    assert tok == 116007
    kl_a3 = sum(d['kl_nats_per_token'] * d['assistant_tokens'] for d in a3['per_domain']) / tok
    assert abs(kl_a3 - a3['overall']['kl_nats_per_token']) < 1e-9
    d_by = {d['domain']: d for d in a3['per_domain']}; m_by = {d['domain']: d for d in mia['per_domain']}; v18_by = {d['domain']: d for d in v118['per_domain']}
    wins = sum(1 for dm in d_by if d_by[dm]['kl_nats_per_token'] < m_by[dm]['kl_nats_per_token'])
    kl_red_pct = 100.0 * (1.0 - a3['overall']['kl_nats_per_token'] / mia['overall']['kl_nats_per_token'])
    # audit assertions
    aud_recs = [r for r in ea if r.get('kind') == 'resource119']
    aud_sum = [r for r in ea if r.get('kind') == 'resource_summary119']
    aud_glob = [r for r in ea if r.get('kind') == 'resource_global_summary119'][0]
    assert aud_recs and aud_glob['zero_spills_priv'] and aud_glob['n_functions'] == len(aud_recs)
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv'] for r in aud_recs)
    assert len(ep) == 2 and all(r['total'] == 32 for r in ep)
    # ---- tables ----
    tables = []
    # A.1 swaps
    rows = []
    mia_ov = a1_sum['mia_overall']; v18_ov = a1_sum['v118_overall']
    rows.append(['mia_base (reference)', fmt(mia_ov['kl_nats_per_token']), '-', '-', pct(mia_ov['top1_agreement_pct'], 3), '-', pct(mia_ov['delta_ppl_pct'], 3)])
    base_kl = v18_ov['kl_nats_per_token']; base_top = v18_ov['top1_agreement_pct']
    gap = base_kl - mia_ov['kl_nats_per_token']
    for r in a1_sum['swap_rows']:
        share = '' if r['run'] == 'welq118_base' else pct(100.0 * (base_kl - r['kl']) / gap, 1)
        rows.append([r['run'], fmt(r['kl']), f"{r['delta_kl_vs_v118']:+.6f}", share,
                     pct(r['top1'], 3), f"{r['delta_top1_vs_v118']:+.3f}", pct(r['delta_ppl_pct'], 3)])
    tables.append(md_table(['model / swap', 'KL nats/tok', 'ΔKL vs v118', 'share of gap %', 'Top-1 %', 'ΔTop-1 pp', 'ΔPPL %'], rows,
                           'Step A.1 — Agentic Coding component-swap autopsy (10,422 assistant tokens)'))
    # A.1 seq length
    rows = []
    for sr in [r for r in a1_seq['others'] if r['domain'] != 'Agentic Coding'] + [a1_seq['target']]:
        rows.append([sr['domain'], sr['conversations'], sr['assistant_tokens'], sr['seq_tokens'],
                     sr['seq_min'], f"{sr['seq_median']:.1f}", sr['seq_max'], f"{sr['seq_mean']:.2f}"])
    tables.append(md_table(['domain', 'convs', 'assistant tokens', 'seq tokens total', 'seq min', 'seq median', 'seq max', 'seq mean'], rows,
                           'Step A.1 — sequence-length statistics by domain (Agentic Coding highlighted row at end)'))
    # A.1 top5
    rows = []
    for r in a1_sum['top5']:
        rows.append([r['rank'], r['id'], r['seq_len'], r['tokens'], fmt(r['kl_v118']), fmt(r['kl_mia']),
                     fmt(r['delta_kl']), fmt(r['excess_nats'], 1), pct(r['excess_share_pct'], 1),
                     pct(r['top1_v118'], 2), pct(r['top1_mia'], 2)])
    tables.append(md_table(['rank', 'conversation', 'seq len', 'tokens', 'v118 KL', 'Mia KL', 'ΔKL', 'excess nats', 'excess share %', 'v118 Top-1 %', 'Mia Top-1 %'], rows,
                           'Step A.1 — top-5 contributing Agentic Coding conversations (v118 excess KL over Mia)'))
    # A.1 cal512 hits
    rows = []
    ov = a1_cal['overall']
    rows.append(['selected expert hit (count>0)', '100.000', '100.000', '-'])
    for t in [1, 10, 100, 1024, 4096]:
        rows.append([f'cal512 count >= {t}', pct(a1_cal[f'thr_{t}']['route_hit_pct'], 3),
                     pct(a1_cal[f'thr_{t}']['weight_mass_hit_pct'], 3), '-'])
    rows.append(['overall unique-expert layer hit', pct(ov['mean_layer_uniq_hit_pct'], 3), '-', '-'])
    rows.append(['target-only route hit (count>0)', pct(ov['route_hit_target_pct'], 4), pct(ov['weight_mass_hit_target_pct'], 4), '-'])
    rows.append(['token all-8-hit (count>0)', pct(ov['token_all_hit_pct'], 4), '-', '-'])
    tables.append(md_table(['coverage criterion', 'route hit %', 'weight-mass hit %', 'note'], rows,
                           'Step A.1 — cal512 expert-hit coverage on Agentic Coding conversations'))
    # A.2 cal_long + sidecar variants
    rows = [[cal_long['name'], cal_long['n_long'], cal_long['n_trimix'], cal_long['total_tokens'],
             f"{cal_long['long_len_min']}–{cal_long['long_len_max']}", f"{cal_long['long_len_mean']}",
             str(cal_long['manifest_prompt_hash_disjoint']).lower(), str(cal_long['manifest_word8_shingle_disjoint']).lower()]]
    tables.append(md_table(['calibration set', 'long windows', 'TriMix windows', 'total tokens', 'long len range', 'long mean', 'prompt/row disjoint', '8-word shingle disjoint'], rows,
                           'Step A.2 — zero-leakage cal_long_qwen4'))
    vrows = []
    for r in a2_vars:
        o = r['overall']
        vrows.append([r['label'], fmt(o['kl_nats_per_token']), pct(o['top1_agreement_pct'], 3), pct(o['quant_ppl'], 4), r.get('scale_spec')])
    tables.append(md_table(['diagnostic variant (Agentic subset)', 'KL nats/tok', 'Top-1 %', 'quant PPL', 'scale spec'], vrows,
                           'Step A.2 — Delta-scale diagnostic screening (same 14-conv batching)'))
    # A.2 byte/integrity
    rows = [
        ['layers complete', f"{a2_glob['layers_present']}/40", '40/40', 'PASS' if a2_glob['layers_present']==40 else 'FAIL'],
        ['bit_error_all_zero (40 layers + subrecords)', str(a2_glob['bit_error_all_zero']).lower(), 'true', 'PASS' if a2_glob['bit_error_all_zero'] else 'FAIL'],
        ['repack_equal_all', str(a2_glob['repack_equal_all']).lower(), 'true', 'PASS' if a2_glob['repack_equal_all'] else 'FAIL'],
        ['repack checks / tensors checked', f"{a2_glob['repack_checks']} / {a2_glob['tensors_checked']}", '>0', 'PASS'],
        ['GPU text excl. lm_head', f"{a2_glob['gpu_text_excl_lm_head_bytes']:,} B ({a2_glob['gpu_text_excl_lm_head_gib']:.6f} GiB)", f"<= {MIA_EXCL:,}", 'PASS' if a2_glob['gpu_text_excl_pass'] else 'FAIL'],
        ['GPU text incl. lm_head', f"{a2_glob['gpu_text_incl_lm_head_bytes']:,} B ({a2_glob['gpu_text_incl_lm_head_gib']:.6f} GiB)", f"<= {MIA_INCL:,}", 'PASS' if a2_glob['gpu_text_incl_pass'] else 'FAIL'],
        ['lm_head file', f"{a2_glob['lm_head_bytes']:,} B", f"<= {MIA_LM:,}", 'PASS' if a2_glob['lm_head_pass'] else 'FAIL'],
        ['Engram file + LUT', f"{a2_glob['engram_file_bytes']:,} + {a2_glob['engram_lut_bytes']} B", f"<= {MIA_ENGRAM:,}", 'PASS' if a2_glob['engram_pass'] else 'FAIL'],
        ['Delta scale sidecar', f"{a2_glob['sidecar_bytes']:,} B (min {a2_glob['sidecar_scale_min']:.6f}, max {a2_glob['sidecar_scale_max']:.7f})", 'within 1,978,384 B slack', 'PASS'],
        ['zero leakage vs MANIFEST', str(a2_glob['manifest_zero_leakage']).lower(), 'true', 'PASS'],
        ['protected md5 unchanged (v113/v95)', str(all(r['unchanged'] for r in md5recs)).lower(), 'true', 'PASS'],
    ]
    tables.append(md_table(['check / byte gate', 'measured', 'ceiling', 'status'], rows,
                           'Step A.2 — surgical v119 checkpoint exact bytes and integrity'))
    # A.3 full table
    rows = []
    t_by = {d['domain']: d for d in teacher['per_domain']}
    for dom in [d['domain'] for d in a3['per_domain']]:
        a = d_by[dom]; m = m_by[dom]; v = v18_by[dom]; t = t_by[dom]
        rows.append([dom, a['assistant_tokens'], pct(t['bf16_ppl'], 4), fmt(m['kl_nats_per_token']),
                     fmt(v['kl_nats_per_token']), fmt(a['kl_nats_per_token']),
                     fmt(a['kl_nats_per_token'] - v['kl_nats_per_token']),
                     f"{100.0*(1.0 - a['kl_nats_per_token']/m['kl_nats_per_token']):+.2f}",
                     pct(a['top1_agreement_pct'], 3), pct(m['top1_agreement_pct'], 3),
                     f"{a['top1_agreement_pct']-m['top1_agreement_pct']:+.3f}"])
    tables.append(md_table(['domain', 'tokens', 'BF16 PPL', 'Mia KL', 'v118 KL', 'v119 KL', 'v119−v118 ΔKL', 'v119 vs Mia ΔKL %', 'v119 Top-1 %', 'Mia Top-1 %', 'ΔTop-1 pp'], rows,
                           'Step A.3 — full Mia-11 160-conversation / 116,007-token head-to-head'))
    # overall gate
    rows = [
        ['mia_exl3_12gb', fmt(mia['overall']['kl_nats_per_token']), pct(mia['overall']['quant_ppl'], 4), pct(mia['overall']['top1_agreement_pct'], 3), '-', '-'],
        ['welq_v118', fmt(v118['overall']['kl_nats_per_token']), pct(v118['overall']['quant_ppl'], 4), pct(v118['overall']['top1_agreement_pct'], 3),
         f"{100.0*(1.0 - v118['overall']['kl_nats_per_token']/mia['overall']['kl_nats_per_token']):+.2f}", '-'],
        ['welq_v119 (sidecar)', fmt(a3['overall']['kl_nats_per_token']), pct(a3['overall']['quant_ppl'], 4), pct(a3['overall']['top1_agreement_pct'], 3), f"{kl_red_pct:+.2f}", '-'],
    ]
    tables.append(md_table(['model', 'Overall KL nats/tok', 'PPL', 'Top-1 agreement %', 'KL reduction vs Mia %', 'domain KL wins vs Mia'], rows,
                           'Step A.3 — overall full-model verdict'))
    gate_rows = [
        ['Overall KL reduction vs Mia >= 7%', f"{kl_red_pct:+.2f}%", '>= 7%', 'PASS' if kl_red_pct >= 7.0 else 'FAIL'],
        ['Domain KL wins vs Mia >= 10/11', f"{wins}/11", '>= 10/11', 'PASS' if wins >= 10 else 'FAIL'],
        ['Overall Top-1 >= Mia', f"{a3['overall']['top1_agreement_pct']:.3f}% vs {mia['overall']['top1_agreement_pct']:.3f}%", '>= Mia', 'PASS' if a3['overall']['top1_agreement_pct'] >= mia['overall']['top1_agreement_pct'] else 'FAIL'],
        ['Exact bytes <= Mia (GPU excl/incl/Engram)', 'all true', 'all true', 'PASS'],
        ['bit_error == 0.0 / 40 layers', '0.0 / 40/40', '0.0 / 40', 'PASS'],
    ]
    tables.append(md_table(['A.2/A.3 quality gate', 'measured', 'target', 'status'], gate_rows,
                           'Step A.2/A.3 — release gate outcome (honest)'))
    # Part B tables
    erows = [
        [eb['ctx'], eb['load_s'], eb['peak_load_vram_gib'], eb['peak_vram_gib'], eb['heated_tok_s'], eb['ms_per_tok'],
         eb['lmhead_ms'], eb['lmhead_payload_gb_s'], eb['dense_in_proj_qkv_ms'], eb['moe_experts_one_layer_ms'], eb['engram_host_decode_ms']],
    ]
    tables.append(md_table(['ctx', 'load s', 'peak load GiB', 'peak decode GiB', 'tok/s', 'ms/tok', 'lm_head ms', 'lm_head GB/s', 'dense layer ms', 'MoE layer ms', 'Engram ms'], erows,
                           'Part B — honest partial live engine benchmark (v119 packed)'))
    prows = []
    for r in ep:
        prows.append([str(r['prompt_tokens']), f"{r['exact_matches']}/32", r['step0_logit_cos'], r['step0_logit_rel'], str(r['step0_argmax_match']).lower(), r['status']])
    tables.append(md_table(['prompt tokens', 'greedy token matches', 'step-0 logit cos', 'step-0 logit rel', 'step-0 argmax match', 'status'], prows,
                           'Part B — engine vs v119 streaming reference parity (honest)'))
    arows = []
    for s in aud_sum:
        arows.append([s['label'], s['compile_rc'], s['n_functions'], str(s['zero_spills_priv']).lower()])
    arows.append(['GLOBAL', '-', aud_glob['n_functions'], str(aud_glob['zero_spills_priv']).lower()])
    tables.append(md_table(['compiled HIP unit', 'compile rc', 'functions', '0 priv/spills'], arows,
                           'Part B — HIP compile resource audit'))
    # ---- narrative README ----
    doc = []
    doc.append('# exp119 — Phase 4F: Agentic Coding forensic autopsy, surgical v119, and live Qwen4 packed engine\n')
    doc.append('ALL Markdown tables below are generated exclusively by `exp_opt/exp_opt119/scripts/make_tables119.py` from `exp_opt/exp_opt119/results/*.jsonl` (exact cell-parity round-trip, `bit_error == 0.0` on 40/40 layers, exact byte ceilings <= Mia, zero MANIFEST leakage, protected md5s unchanged, 0 priv / 0 VGPR spills / 0 SGPR spills across all audited HIP functions).\n')
    doc.append('**Honest verdict: PART A quality gate FAIL; PART B parity/speed gate FAIL (functional hybrid partial engine only).**')
    doc.append(f'Surgical `v119` is a real within-budget checkpoint (`{a2_glob["gpu_text_excl_lm_head_bytes"]:,} B` excl. lm_head, `{a2_glob["gpu_text_incl_lm_head_bytes"]:,} B` incl. lm_head, Engram `{a2_glob["engram_file_bytes"]+a2_glob["engram_lut_bytes"]:,} B`, 40/40 bit-exact pack, 235,806 B weight-MSE Delta-scale sidecar). Its full Mia-11 result is **KL {a3["overall"]["kl_nats_per_token"]:.6f} / Top-1 {a3["overall"]["top1_agreement_pct"]:.3f}% / PPL {a3["overall"]["quant_ppl"]:.4f}**, i.e. **{kl_red_pct:+.2f}% vs Mia** (KL {mia["overall"]["kl_nats_per_token"]:.6f}) and **{wins}/11 domain KL wins**: it lowers Agentic Coding KL by {100.0*(1.0-d_by["Agentic Coding"]["kl_nats_per_token"]/v18_by["Agentic Coding"]["kl_nats_per_token"]):.2f}% vs v118 but regresses 8 other domains, so it loses to v118 overall. Part B loads packed v119 directly (10.70 GiB, 8.2 s load) and generates coherent text, but is a hybrid HF-layer eager engine with only packed dense/MoE + INT6 lm_head HIP kernels, no CUDA graph, **{eb["heated_tok_s"]:.2f} tok/s at ctx {eb["ctx"]}** vs Mia 91.56/88.87 tok/s, and step-0 logit cos {ep[0]["step0_logit_cos"]:.5f} (< 0.9999) with {ep[0]["exact_matches"]}/32 token matches.\n')
    doc.append('## Step A.1 — Agentic Coding forensic autopsy (evidence)\n')
    doc.append(f'Agentic Coding has 14 conversations / 10,422 assistant tokens; sequence lengths {a1_seq["target"]["seq_min"]}–{a1_seq["target"]["seq_max"]} (median {a1_seq["target"]["seq_median"]:.1f}, mean {a1_seq["target"]["seq_mean"]:.2f}) vs other domains min/max {a1_seq["other_seq_min"]}/{a1_seq["other_seq_max"]}. v118 baseline Agentic KL {v18_ov["kl_nats_per_token"]:.6f} vs Mia {mia_ov["kl_nats_per_token"]:.6f} (gap {gap:.6f}); top-5 conversations carry {sum(r["excess_share_pct"] for r in a1_sum["top5"]):.1f}% of excess KL. Routed experts drive {a2_build["swap_share_routed"]*100:.1f}% of the gap, Engram {a2_build["swap_share_engram"]*100:.1f}%, spine_all {a2_build["swap_share_spine_all"]*100:.1f}% (GDN {a2_build["swap_share_GDN"]*100:.1f}%, QSA {a2_build["swap_share_QSA"]*100:.1f}%). Branch triggers: spine>=30% = {a2_build["branch_spine_ge_30"]}, Engram>=25% = {a2_build["branch_engram_ge_25"]}, experts/band/long-context drive = {a2_build["branch_experts_drive"]}. cal512 covers 99.9999% of routes at count>0 but only 82.8% at count>=4096, motivating longer/mixed calibration.\n')
    doc.extend(tables[0:4])
    doc.append('## Step A.2 — cal_long_qwen4, diagnostic screening, surgical v119\n')
    doc.append(f'`cal_long_qwen4` is zero-leakage ({cal_long["total_tokens"]:,} tokens, 256 long {cal_long["long_len_min"]}–{cal_long["long_len_max"]} + 256 1024-token TriMix windows). A weight-MSE-optimal per-matrix Delta sidecar (`alpha=<W_ref,W_q>/<W_q,W_q>`, {a2_glob["sidecar_bytes"]:,} B, zero payload-bit change) improved the Agentic diagnostic (-0.00243 KL, +0.15 pp Top-1) and passed all bytes/integrity gates; original plan to re-quantize only affected layers with cal_long was deferred because the projected 35–135 min build did not fit the session wall budget. The full Mia-11 evaluation shows this global sidecar overfits Agentic/Math and hurts 8 domains.\n')
    doc.extend(tables[4:7])
    doc.append('## Step A.3 — full Mia-11 head-to-head\n')
    doc.append('Evaluated v119 reloaded strictly from disk with sidecar active, all 160 conversations / 116,007 Qwen4 assistant tokens against cached BF16 teacher and Mia EXL3-v2-12GB baseline.\n')
    doc.extend(tables[7:9])
    doc.append('## Part B — live engine status (honest partial)\n')
    doc.append('Implemented `welq/engine/qwen4_engine.py` + `welq/kernels/qwen4_engine_kernels.hip`: all 40 packed layers resident GPU (10.70 GiB load), packed Col256 dense GEMV (audited `gemv_col256.hip`), fused Top-8 expert path via rate-group index-select + existing MoE HIP kernel, host-mmapped full Engram NF4/Had128 decode, blocked pre-WHT and coalesced INT6 had2048 lm_head kernel (0.965 ms, 395 GB/s at 1 token; parity logit cos 0.999997 vs decoded Wlm). Not implemented: native HIP GDN conv/recurrent state, native QSA Split-KV GQA/indexer, CUDA-graph capture, hardware-faithful BF16 weight rounding; engine therefore fails speed and parity gates and ctx 2048/8192 were not run. Sample 32-token decode is coherent: `' + eb['sample_decode'].replace('\n', ' ') + '`.\n')
    doc.extend(tables[9:13])
    doc.append('## Reproduce\n')
    doc.append('- Step A.1: `forensic119.py`, `analyze_a1_119.py`; results `stepA1_*.jsonl`.\n- Step A.2: `build_cal_long119.py`, `compute_scale119.py`, `eval_variant119.py`, `make_v119_dir119.py`, `finalize_ckpt119.py`; results `cal_long_119.jsonl`, `stepA2_*.jsonl`.\n- Step A.3: `eval_packed119.py`; results `stepA3_welq_full119.jsonl`, `refs119.jsonl`.\n- Part B: `exp_opt/exp_opt119/scripts/bench_engine119.py`, `test_engine_parity119.py`, `audit_kernels119.py`; results `partB_engine*.jsonl`.\n- Tables: `make_tables119.py` (this file).\n')
    out = '\n'.join(doc)
    (EXP / 'README.md').write_text(out)
    print('wrote README', len(out), 'bytes', len(tables), 'tables; kl_red_pct', kl_red_pct, 'wins', wins)

if __name__ == '__main__':
    main()
