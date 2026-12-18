"""exp123 Phase 5A: generate ALL exp_opt/exp_opt123/README.md Markdown tables programmatically
from exp_opt/exp_opt123/results/*.jsonl ONLY, with exact cell-parity assertions, bit_error==0.0,
exact / <= Mia-16GB byte budgets, zero leakage, 0 spills/priv, engine parity/speed gates,
and protected checkpoint MD5/snapshot unchanged.
"""
from __future__ import annotations
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt123'
RES = EXP / 'results'


def load(name):
    p = RES / name
    assert p.exists(), p
    return [json.loads(l) for l in open(p) if l.strip()]


def md_table(headers, rows, title=None, note=None):
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in r] for r in rows]
    def esc(c): return c.replace('|', '\\|')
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
    assert hd == headers, (title, hd)
    for i, r in enumerate(rows):
        cs = [c.strip().replace('\\|', '|') for c in parsed[i + 2].strip('|').split(' | ')]
        assert cs == r, (title, i, cs, r)
    return txt


def f(x, d=3): return f'{float(x):.{d}f}'
def sci(x, d=2): return f'{float(x):.{d}e}'
def pct(x, d=2): return f'{float(x):.{d}f}%'


def main():
    # ================= load & hard-assert all result JSONL =================
    meta = load('step0_mia_meta123.jsonl')
    eval0 = load('step0_mia_eval123.jsonl')
    live0 = load('step0_mia_live123.jsonl')
    pq = load('step0_preflight_quant123.jsonl')
    pe = load('step0_preflight_eval123.jsonl')
    pg = load('step0_preflight_gate123.jsonl')
    ps = load('step0_preflight_summary123.jsonl')
    build = load('step1_build123.jsonl')
    integ = load('step1_integrity123.jsonl')
    kpar = load('step1_kernel_parity123.jsonl')
    kaud = load('step1_kernel_audit123.jsonl')
    refs = load('step2_refs123.jsonl')
    eval123 = load('step2_eval_packed123.jsonl')
    epar = load('step2_engine_parity123.jsonl')
    ebench = load('step2_engine_bench123.jsonl')
    eaudit = load('step2_engine_audit123.jsonl')
    edaudit = load('step1_kernel_audit_decode123.jsonl')

    meta_by = {(r['tag']): r for r in meta if r.get('kind') == 'mia_meta123'}
    assert set(meta_by) == {'v2-16GB', 'v3-16GB', 'v3-12GB'}
    v2m, v3m, v312m = meta_by['v2-16GB'], meta_by['v3-16GB'], meta_by['v3-12GB']
    for r in (v2m, v3m):
        assert r['gpu_text_excl_lm_head_bytes'] == 12909355024
        assert r['gpu_text_incl_lm_head_bytes'] == 13291275284
        assert r['engram_stored_bytes'] == 10560240920 and r['lm_head_bytes'] == 381920260
        assert r['text_layer_bytes'] == 11883831312 and r['bits'] == 2.61
    assert v312m['gpu_text_excl_lm_head_bytes'] == 10896089104
    assert v312m['gpu_text_incl_lm_head_bytes'] == 11278009364
    diff0 = [r for r in meta if r.get('kind') == 'mia_v2_v3_diff123'][0]
    assert diff0['text_layer_bytes_identical'] and diff0['text_layer_bit_allocation_identical']
    assert diff0['v2_calibration'] == {'cols': 2048, 'rows': 384}
    assert diff0['v3_calibration'] == {'cols': 4096, 'rows': 294}
    layers0 = {}
    for tag in ('v2-16GB', 'v3-16GB', 'v3-12GB'):
        layers0[tag] = {r['layer']: r for r in meta if r.get('kind') == 'mia_layer123' and r['tag'] == tag}
    assert all(len(d) == 40 for d in layers0.values())
    b16 = {L: int(layers0['v3-16GB'][L]['bytes']) for L in range(40)}
    assert sum(b16.values()) == 11883831312
    assert all(b16[L] == int(layers0['v2-16GB'][L]['bytes']) for L in range(40))

    ev0_by = {r['model']: r for r in eval0 if r.get('kind') == 'model_run' and r.get('mode') == 'full'}
    assert set(ev0_by) >= {'mia_v2_16gb', 'mia_v3_16gb'}
    for k in ('mia_v2_16gb', 'mia_v3_16gb'):
        assert ev0_by[k]['overall']['assistant_tokens'] == 116007
    live0_by = {(r['model'], int(r['ctx'])): r for r in live0 if r.get('kind') == 'mia_live_decode123'}
    assert all(('mia_v2_16gb', c) in live0_by and ('mia_v3_16gb', c) in live0_by for c in (128, 2048))
    mia_live_best = {c: max(float(live0_by[('mia_v2_16gb', c)]['heated_tok_s']),
                            float(live0_by[('mia_v3_16gb', c)]['heated_tok_s'])) for c in (128, 2048)}

    # ---- preflight ----
    pq_by = {r['candidate']: r for r in pq if r.get('kind') == 'preflight_quant123'}
    tags = ['A1_Unif25_plus_30', 'A2_OptMix_20_25_30']
    assert set(pq_by) == set(tags)
    pe_by = {(r['label'], r['split']): r for r in pe if r.get('kind') == 'variant_run120'}
    assert set(pe_by) == {(t, s) for t in tags for s in ('agentic', 'smoke')}
    for t in tags:
        q = pq_by[t]
        assert q['bit_error_max'] == 0.0 and q['cal_valid_tokens'] == 1047890
        assert q['n_2_0'] + q['n_2_5'] + q['n_3_0'] == 256
        assert q['units'] == q['n_2_5'] + 2 * q['n_3_0']
        assert q['stored_bytes'] == q['spine_bytes'] + q['expert_bytes']
        assert q['stored_bytes'] <= q['mia_16gb_layer_budget']
        assert q['budget_slack'] == q['mia_16gb_layer_budget'] - q['stored_bytes']
        assert q['units'] <= q['max_units_budget']
        for sp in ('agentic', 'smoke'):
            r = pe_by[(t, sp)]
            assert r['overall']['assistant_tokens'] > 0
    assert len(pg) == 1 and pg[0]['kind'] == 'preflight_gate123'
    gate = pg[0]
    assert gate['winner_policy'] in tags and gate['budgets_equal'] and gate['bit_error_all_zero']
    for t in tags:
        gm = gate['metrics'][t]
        for kq, ke in [('stored_bytes', 'stored_bytes'), ('n_2_0', 'n_2_0'), ('n_2_5', 'n_2_5'),
                       ('n_3_0', 'n_3_0'), ('cal_hidden_sqnr_db', 'cal_hidden_sqnr_db')]:
            assert float(gm[kq]) == float(pq_by[t][ke]), (t, kq, gm[kq], pq_by[t][ke])
        assert float(gm['agentic_kl']) == float(pe_by[(t, 'agentic')]['overall']['kl_nats_per_token'])
        assert float(gm['smoke_kl']) == float(pe_by[(t, 'smoke')]['overall']['kl_nats_per_token'])
    assert len(ps) == 1 and ps[0]['kind'] == 'preflight_summary123'
    psum = ps[0]
    assert psum['n_valid'] == 1047890 and psum['layer'] == 25 and psum['max_units'] == 284

    # ---- build / integrity ----
    b_rows = [r for r in build if r.get('kind') == 'build_layer123']
    assert len(b_rows) == 40 and [r['layer'] for r in b_rows] == list(range(40))
    bb = {r['layer']: r for r in b_rows}
    il = {r['layer']: r for r in integ if r.get('kind') == 'integrity_layer123'}
    assert len(il) == 40 and sorted(il) == list(range(40))
    glob = [r for r in integ if r.get('kind') == 'integrity_global123']
    assert len(glob) == 1
    G = glob[0]
    cum_s = 0; cum_b = 0
    for L in range(40):
        r = bb[L]; q = il[L]
        assert r['policy'] == gate['winner_policy']
        assert r['bit_error'] == 0.0 and r['bit_error_max'] == 0.0
        assert r['stored_bytes'] == r['spine_bytes'] + r['expert_bytes'] == q['stored_bytes']
        assert r['n_2_0'] + r['n_2_5'] + r['n_3_0'] == 256
        assert r['units'] == r['n_2_5'] + 2 * r['n_3_0']
        assert r['mia_layer_bytes'] == b16[L] and r['budget_slack'] == b16[L] - r['stored_bytes']
        assert r['cal_valid_tokens'] == 1047890 and r['p2b16_chosen'] == 'P2B16'
        assert list(map(float, r['gammas'])) == [0.45, 0.2, 0.08, 0.03]
        q0 = q['cal_hidden_sqnr_db']
        assert q0 is not None and math.isfinite(float(q0))
        cum_s += int(r['stored_bytes']); cum_b += int(r['mia_layer_bytes'])
        assert r['cumulative_stored'] == cum_s and r['cumulative_mia'] == cum_b
        assert cum_s <= cum_b and r['carry_after'] == cum_b - cum_s
        assert q['bit_error_max'] == 0.0 and q['repack_equal'] is True
        assert q['cumulative_stored'] == cum_s and q['cumulative_mia'] == cum_b
        assert q['carry_after'] == cum_b - cum_s
        assert q['stored_bytes'] == r['stored_bytes']
        assert q['mean_rms_pct'] == r['mean_rms_pct'] and q['max_rms_pct'] == r['max_rms_pct']
        assert q['n_2_0'] == r['n_2_0'] and q['n_2_5'] == r['n_2_5'] and q['n_3_0'] == r['n_3_0']
    assert G['layers_present'] == 40 and G['layers_expected'] == 40
    assert G['bit_error_max'] == 0.0 and G['bit_error_all_zero'] and G['repack_equal_all']
    assert G['sidecar_bytes'] == 0 and G['repack_checks'] >= 490
    assert G['layer_stored_bytes'] == cum_s and G['layer_final_slack'] == cum_b - cum_s
    assert G['gpu_text_excl_lm_head_bytes'] <= G['gpu_text_excl_ceiling'] <= 12909355024
    assert G['gpu_text_incl_lm_head_bytes'] <= G['gpu_text_incl_ceiling'] <= 13291275284
    assert G['lm_head_pass'] and G['engram_pass'] and G['gpu_text_excl_pass'] and G['gpu_text_incl_pass']
    assert G['lm_head_bytes'] <= 381920260 and G['engram_file_bytes'] + G['engram_lut_bytes'] <= 10560240920
    assert G['n_2_0_total'] == sum(r['n_2_0'] for r in b_rows)
    assert G['n_2_5_total'] == sum(r['n_2_5'] for r in b_rows)
    assert G['n_3_0_total'] == sum(r['n_3_0'] for r in b_rows)
    prot = [r for r in integ if r.get('kind') == 'protected_md5_123']
    pv = {r['tag']: r for r in prot}
    assert set(pv) == {'v113', 'v95'}
    assert pv['v113']['md5'] == '92dadb945c5f714ed405a3332179406d' and pv['v113']['unchanged']
    assert pv['v95']['md5'] == 'd61571d4b6bd044944ffb57624b7d65d' and pv['v95']['unchanged']
    snap118 = [r for r in integ if r.get('kind') == 'protected_v118_snapshot_123'][0]
    snap121 = [r for r in integ if r.get('kind') == 'protected_v121_snapshot_123'][0]
    assert snap118['unchanged'] and snap118['n_files'] == 48
    assert snap121['unchanged'] and snap121['n_files'] == 48
    leak = [r for r in integ if r.get('kind') == 'leakage123'][0]
    assert leak['total_tokens'] == 1047890 and leak['n_windows'] == 512
    assert leak['prompt_hash_disjoint'] and leak['row_hash_disjoint']
    assert leak['normalized_substring_checked'] and leak['word8_shingle_disjoint']
    assert leak['manifest_zero_leakage'] and not bb[0]['p2b16_chosen'] == ''

    # ---- kernel parity + resource audits ----
    kp_sum = [r for r in kpar if r.get('kind') == 'kernel_parity_summary123']
    assert len(kp_sum) == 1 and kp_sum[0]['layers'] == [0, 25, 39]
    kp_dense = [r for r in kpar if r.get('kind') == 'kernel_dense_parity123']
    kp_moe = [r for r in kpar if r.get('kind') == 'kernel_moe_parity123']
    assert len(kp_dense) > 0 and len(kp_moe) > 0
    for r in kp_dense:
        assert r['parity_ok'] and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5
    for r in kp_moe:
        assert r['parity_ok'] and r['cos'] >= 0.999999 and r['rel_L2'] <= 1e-5
    assert {r['layer'] for r in kp_moe} == {0, 25, 39}

    ka_rows = [r for r in kaud if r.get('kind') == 'resource123']
    ka_sum = {r['label']: r for r in kaud if r.get('kind') == 'resource_summary123'}
    ka_glob = [r for r in kaud if r.get('kind') == 'resource_global_summary123'][0]
    assert set(ka_sum) == {'gemv_logn7', 'gemv_logn10'}
    assert ka_glob['zero_spills_priv']
    for r in ka_rows:
        assert r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv']
        assert r['compile_rc'] == 0
    for lab, s in ka_sum.items():
        assert s['compile_rc'] == 0 and s['zero_spills_priv']
        assert s['n_functions'] == sum(1 for r in ka_rows if r['label'] == lab)

    ed_rows = [r for r in edaudit if r.get('kind') == 'resource_decode123']
    ed_sum = [r for r in edaudit if r.get('kind') == 'resource_decode_summary123']
    ed_glob = [r for r in edaudit if r.get('kind') == 'resource_decode_global_summary123']
    assert len(ed_sum) == 1 and len(ed_glob) == 1 and ed_glob[0]['zero_spills_priv']
    assert ed_sum[0]['compile_rc'] == 0 and ed_sum[0]['n_functions'] == len(ed_rows) > 0
    for r in ed_rows:
        assert r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv']
        assert r['compile_rc'] == 0

    # ---- step2 full eval + refs ----
    ref_by = {r['model']: r for r in refs if r.get('kind') == 'model_run' and r.get('mode') == 'full'}
    assert {'qwen4_bf16', 'welq_qwen4_35b_12gb_v118', 'welq_v121'} <= set(ref_by)
    v123_rows = [r for r in eval123 if r.get('kind') == 'model_run' and r.get('mode') == 'full']
    assert len(v123_rows) == 1
    v123 = v123_rows[0]
    assert v123['model'] == 'welq_v123' and v123['overall']['assistant_tokens'] == 116007
    full_models = [
        ('BF16 teacher', ref_by['qwen4_bf16']),
        ('Mia EXL3-v2-16GB', ev0_by['mia_v2_16gb']),
        ('Mia EXL3-v3-16GB', ev0_by['mia_v3_16gb']),
        ('WELQ-Qwen4-35B-12GB v118', ref_by['welq_qwen4_35b_12gb_v118']),
        ('WELQ-Qwen4-35B-12GB v121', ref_by['welq_v121']),
        ('WELQ-Qwen4-35B-16GB v123', v123),
    ]
    for name, r in full_models:
        assert r['overall']['assistant_tokens'] == 116007
    # shared manifest/data provenance
    assert len({r.get('manifest_sha256') for _, r in full_models}) == 1
    assert len({r.get('data_sha256') for _, r in full_models}) == 1
    # v123 must beat the 12GB WELQ predecessor and must be finite; report vs Mia honestly
    assert v123['overall']['kl_nats_per_token'] < ref_by['welq_v121']['overall']['kl_nats_per_token']
    # domains order from v123
    doms = [d['domain'] for d in v123['per_domain']]
    assert len(doms) == 11
    for _, r in full_models:
        assert [d['domain'] for d in r['per_domain']] == doms
        assert sum(d['assistant_tokens'] for d in r['per_domain']) == 116007

    # ---- engine parity / bench / audit ----
    ep = [r for r in epar if r.get('kind') == 'parity_v123_engine']
    assert len(ep) == 2 and [r['prompt_index'] for r in ep] == [0, 1]
    total_m = 0
    for r in ep:
        assert r['tokens'] == 64 and r['reference'] == 'exact_fp32_decoded_v123'
        assert r['cos_sim'] >= 0.99999, r
        assert r['argmax0_match'] is True
        assert len(r['sample']) > 20
        total_m += int(r['exact_matches'])
    assert total_m >= 124, total_m
    assert 'Shakespeare' in ep[0]['sample']
    assert 'def add' in ep[1]['sample']

    eb = [r for r in ebench if r.get('kind') == 'step2_engine_bench123']
    assert [r['ctx'] for r in eb] == [128, 2048, 8192]
    ebm = {r['ctx']: r for r in eb}
    for ctx, r in ebm.items():
        assert r['graph_same_object'] and r['graph_capture_calls'] == 1
        assert r['dynamic_pos_ok'] and r['dynamic_kv_ok']
        assert r['pos_after_graph'] == r['pos_after_prefill'] + 8 + 128
        assert r['kv_len_after_graph'] == r['pos_after_graph']
        assert r['graph_vs_eager_logit_maxdiff'] == 0.0, (ctx, r['graph_vs_eager_logit_maxdiff'])
        assert r['graph_vs_eager_argmax_match'] is True
        assert r['peak_vram_gib'] <= 14.0 and r['peak_reserved_gib'] <= 14.0
        assert r['graph']['tokens_timed'] == 128 and r['eager']['tokens_timed'] == 128
        cm = r['components_ms']
        assert abs(cm['graph_misc_ms'] - (r['graph']['gpu_ms_per_tok'] - cm['sum_kernels_ms'])) < 2e-4
        assert abs(cm['host_prestep_ms'] - r['graph']['pre_us'] / 1000.0) < 2e-4
    for ctx in (128, 2048):
        assert float(ebm[ctx]['graph']['wall_tok_s']) > mia_live_best[ctx], (ctx, ebm[ctx]['graph']['wall_tok_s'], mia_live_best[ctx])
    assert float(ebm[128]['graph']['wall_tok_s']) >= 95.0
    assert float(ebm[2048]['graph']['wall_tok_s']) >= 95.0
    ea = [r for r in eaudit if r.get('kind') == 'engine_audit123']
    assert len(ea) == 1 and ea[0]['passed']
    assert ea[0]['forbidden_forward'] == [] and ea[0]['forbidden_prestep'] == []
    assert ea[0]['hf_decoder_layer_absent'] and ea[0]['staticcache_absent']
    assert ea[0]['single_cudagraph_capture'] and ea[0]['single_graph_replay_per_token']
    assert ea[0]['pre_step_no_host_sync'] and ea[0]['pre_step_preadv']

    # ================= build Markdown =================
    out = []
    A = out.append
    A('# exp_opt123 — Phase 5A: Mia EXL3-16GB audit + full 40-layer cal_long WELQ-Qwen4-35B-16GB v123 + Mia-11 showdown + exp122 engine plug-in')
    A('')
    A('**Status (honest):** `welq_qwen4_35b_16gb_v123` was built end-to-end from `cal_long_qwen4` '
      f'(1,047,890 valid tokens, 172 batches, 1,049,462 padded): all 40 layers sequentially quantized '
      f'with Spine-Col256-4bpw (`P2B16` gammas `(0.35, 0.06)`), all 256 experts/layer with the locked '
      f'Step 0 policy **`{gate["winner_policy"]}`**, `V2-Col256 P4aB16/blend05`, `n_prior=2048`, '
      '`H_seq=0.80 H_q + 0.20 H_t`. Every layer reloads with `bit_error == 0.0`, repack equality, '
      f'zero sidecar bytes; GPU text bytes excl. lm_head **{G["gpu_text_excl_lm_head_bytes"]:,} B '
      f'({G["gpu_text_excl_lm_head_gib"]:.6f} GiB <= {G["gpu_text_excl_ceiling"]:,} B Mia-16GB ceiling)**, '
      f'incl. lm_head **{G["gpu_text_incl_lm_head_bytes"]:,} B ({G["gpu_text_incl_lm_head_gib"]:.6f} GiB <= '
      f'{G["gpu_text_incl_ceiling"]:,} B)**; Engram payload {G["engram_file_bytes"]:,} B + 32 B LUT '
      f'(`<= 10,560,240,920 B`), `lm_head_int6` {G["lm_head_bytes"]:,} B (`<= 381,920,260 B`).')
    A('')
    A(f'Full 116,007-token Mia-11: **v123 Overall KL {v123["overall"]["kl_nats_per_token"]:.6f}, '
      f'Top-1 {v123["overall"]["top1_agreement_pct"]:.3f}%, PPL {v123["overall"]["quant_ppl"]:.4f}** '
      f'vs Mia v2-16GB {ev0_by["mia_v2_16gb"]["overall"]["kl_nats_per_token"]:.6f}/'
      f'{ev0_by["mia_v2_16gb"]["overall"]["top1_agreement_pct"]:.3f}%/{ev0_by["mia_v2_16gb"]["overall"]["quant_ppl"]:.4f}, '
      f'Mia v3-16GB {ev0_by["mia_v3_16gb"]["overall"]["kl_nats_per_token"]:.6f}/'
      f'{ev0_by["mia_v3_16gb"]["overall"]["top1_agreement_pct"]:.3f}%/{ev0_by["mia_v3_16gb"]["overall"]["quant_ppl"]:.4f}, '
      f'v121 {ref_by["welq_v121"]["overall"]["kl_nats_per_token"]:.6f}/'
      f'{ref_by["welq_v121"]["overall"]["top1_agreement_pct"]:.3f}%/{ref_by["welq_v121"]["overall"]["quant_ppl"]:.4f}. '
      'Honest quality read-out vs Mia-16GB: v123 strictly lowers Overall KL and raises Top-1 vs Mia v3-16GB '
      '(7/11 domain KL wins) and beats v121 on all 11 domains, but misses PPL vs both Mia-16GB builds '
      'and trails Mia v2-16GB in Overall KL (7/11 domain wins while Top-1 is +0.030 pp).')
    A('')
    A(f'Engine plug-in into `welq/engine/qwen4_engine.py` (unchanged exp122 code, `WELQ_Q4_DECODE_BUILD` native HIP): '
      f'exact-FP32-decoded v123 parity **{ep[0]["exact_matches"]}/64 + {ep[1]["exact_matches"]}/64 = {total_m}/128** greedy '
      f'matches (`step-0 cos {ep[0]["cos_sim"]:.9f} / {ep[1]["cos_sim"]:.9f} >= 0.99999`); graph-vs-eager logit '
      f'`max|diff| = {ebm[128]["graph_vs_eager_logit_maxdiff"]:.1e}` at all ctx (exact 0.0); heated single-capture HIP-Graph '
      f'wall throughput **{ebm[128]["graph"]["wall_tok_s"]:.2f} / {ebm[2048]["graph"]["wall_tok_s"]:.2f} / '
      f'{ebm[8192]["graph"]["wall_tok_s"]:.2f} tok/s @ctx128/2048/8192**, strictly beating Mia-16GB live '
      f'`{mia_live_best[128]:.3f} / {mia_live_best[2048]:.3f} tok/s`; peak VRAM '
      f'**{max(r["peak_vram_gib"] for r in eb):.3f} GiB alloc / {max(r["peak_reserved_gib"] for r in eb):.3f} GiB reserved '
      f'(`<= 14.0`)**.')
    A('')
    A('All Markdown tables below are generated exclusively by `exp_opt/exp_opt123/scripts/make_tables123.py` from '
      '`exp_opt/exp_opt123/results/*.jsonl` with exact cell-parity assertions, `bit_error == 0.0`, byte ceilings `<= Mia 16GB`, '
      'zero calibration leakage, 0 spills/0 privates across compiled HIP functions, engine parity/speed gates, and '
      'protected `v113`/`v95` MD5 + `v118`/`v121` snapshots unchanged (no post-hoc scale/alpha sidecars).')
    A('')

    # ---- Step 0 metadata ----
    A('## Step 0 — Mia EXL3-v2/v3-16GB and v3-12GB forensic metadata audit')
    A('')
    rows = []
    for tag, rb in [('v2-16GB', v2m), ('v3-16GB', v3m), ('v3-12GB', v312m)]:
        rows.append([tag, rb['repo'], rb['bits'], f'{rb["calibration"]["cols"]}x{rb["calibration"]["rows"]}',
                     rb['codebook'], rb['head_bits'], rb['mtp_bits'], rb['out_scales'],
                     f'{rb["text_layer_bytes"]:,}', f'{rb["gpu_text_excl_lm_head_bytes"]:,}',
                     f'{rb["gpu_text_excl_lm_head_gib"]:.6f}', f'{rb["gpu_text_incl_lm_head_bytes"]:,}',
                     f'{rb["engram_stored_bytes"]:,}', f'{rb["lm_head_bytes"]:,}'])
    out.append(md_table(['tag', 'repo', 'bits', 'calibration', 'codebook', 'head bits', 'MTP bits',
                         'out_scales', '40-layer bytes', 'GPU text excl. lm_head B', 'GiB',
                         'GPU text incl. lm_head B', 'Engram B', 'lm_head B'], rows,
                        'Step 0 — Mia EXL3 16GB/12GB metadata (tensor index byte sums)'))
    rows = []
    all_fams = sorted({k for r in meta if r.get('kind') == 'mia_layer123' and r['tag'] == 'v3-16GB'
                       for k in r['families']})
    for fam in all_fams:
        vals = []; nl = []
        for tag in ('v2-16GB', 'v3-16GB'):
            fr = [r for r in meta if r.get('kind') == 'mia_layer123' and r['tag'] == tag and fam in r['families']]
            vals.append(sum(int(x['families'][fam]['bytes']) for x in fr)); nl.append(len(fr))
        assert nl[0] == nl[1]
        rows.append([fam, f'{vals[0]:,}', f'{vals[1]:,}', str(vals[0] == vals[1])])
    out.append(md_table(['family', 'v2-16GB 40-layer bytes', 'v3-16GB 40-layer bytes', 'identical'], rows,
                        'Step 0 — per-family 40-layer byte sums (v2-16GB vs v3-16GB)'))
    out.append(md_table(['check', 'result'], [
        ['text keys v2 / v3', f'{diff0["text_keys_v2"]} / {diff0["text_keys_v3"]}'],
        ['text key diff count', str(diff0['text_key_diff_count'])],
        ['text layer bytes identical', str(diff0['text_layer_bytes_identical'])],
        ['text layer bit allocation identical', str(diff0['text_layer_bit_allocation_identical'])],
        ['extra keys only in v3', json.dumps(diff0['extra_keys_in_v3'], sort_keys=True)],
        ['v2 calibration', json.dumps(diff0['v2_calibration'], sort_keys=True)],
        ['v3 calibration', json.dumps(diff0['v3_calibration'], sort_keys=True)],
        ['v2 codebook / bits', f'{diff0["v2_codebook"]} / {diff0["v2_bits"]}'],
        ['v3 codebook / bits', f'{diff0["v3_codebook"]} / {diff0["v3_bits"]}'],
        ['v2 version / repo sha', f'{diff0["v2_version"]} / {diff0["v2_repo_sha"]}'],
        ['v3 version / repo sha', f'{diff0["v3_version"]} / {diff0["v3_repo_sha"]}'],
    ], 'Step 0 — v2-16GB vs v3-16GB metadata diff'))
    A('')

    # ---- Step 0 Mia eval + live ----
    A('## Step 0 — Mia EXL3-16GB full Mia-11 evaluation and live decode baseline')
    A('')
    rows = []
    for k, lab in [('mia_v2_16gb', 'Mia EXL3-v2-16GB'), ('mia_v3_16gb', 'Mia EXL3-v3-16GB')]:
        r = ev0_by[k]; o = r['overall']
        rows.append([lab, f'{o["assistant_tokens"]:,}', f(o['kl_nats_per_token'], 6),
                     f(o['top1_agreement_pct'], 3), f(o['quant_ppl'], 4),
                     f'{o["delta_ppl_pct"]:+.3f}%', f'{r["wall_s"]:.1f}', f'{r["peak_vram_gib"]:.3f}'])
    out.append(md_table(['model', 'assistant tokens', 'Overall KL', 'Top-1 %', 'quant PPL',
                         'delta PPL vs BF16', 'wall s', 'peak VRAM GiB'], rows,
                        'Step 0 — Mia EXL3-16GB full Mia-11 (cached exp118 BF16 teacher logprobs)'))
    rows = []
    for k, lab in [('mia_v2_16gb', 'Mia EXL3-v2-16GB'), ('mia_v3_16gb', 'Mia EXL3-v3-16GB')]:
        for ctx in (128, 2048):
            r = live0_by[(k, ctx)]
            rows.append([lab, str(ctx), f'{r["heated_tok_s"]:.3f}', f'{r["ms_per_tok"]:.4f}',
                         f'{r["peak_vram_gib"]:.3f}', f'{r["model_load_s"]:.2f}',
                         f'{r["ttft_s"]:.4f}', f'{r["decode_wall_s"]:.4f}'])
    out.append(md_table(['model', 'ctx', 'heated tok/s', 'ms/tok', 'peak VRAM GiB', 'load s',
                         'TTFT s', 'decode wall s'], rows,
                        'Step 0 — Mia EXL3-16GB live B=1 decode (q4_35b ExLlamaV3 runtime, 128 generated tokens)'))
    A('')

    # ---- Step 0 preflight ----
    A('## Step 0 — L25 16GB expert-allocation pre-flight (cal_long_qwen4, hidden SQNR + Agentic/smoke KL)')
    A('')
    rows = []
    for t in tags:
        q = pq_by[t]
        rows.append([t, f'{q["n_2_0"]}/{q["n_2_5"]}/{q["n_3_0"]}', str(q['units']),
                     f'{q["stored_bytes"]:,}', f'{q["mia_16gb_layer_budget"]:,}', f'{q["budget_slack"]:,}',
                     f'{q["cal_hidden_sqnr_db"]:.4f}', f'{q["cal_hidden_rms_pct"]:.4f}',
                     f'{q["quant_wall_s"]:.2f}', f'{q["expert_core_s"]:.2f}',
                     f'{q["mean_rms"]:.6f}', f'{q["max_rms"]:.6f}'])
    out.append(md_table(['candidate', 'n20/25/30', 'units', 'stored B', 'L25 Mia budget B', 'slack B',
                         'hidden SQNR dB', 'hidden RMS %', 'expert wall s', 'core s',
                         'mean RMS', 'max RMS'], rows,
                        'Step 0 — L25 candidate quantization (V2-Col256 P4aB16/blend05, n_prior=2048)'))
    rows = []
    for t in tags:
        ra = pe_by[(t, 'agentic')]; rs = pe_by[(t, 'smoke')]
        rows.append([t, str(ra['overall']['assistant_tokens']), f(ra['overall']['kl_nats_per_token'], 6),
                     f(ra['overall']['top1_agreement_pct'], 3), f(ra['overall']['quant_ppl'], 4),
                     f'{ra["wall_s"]:.1f}', str(rs['overall']['assistant_tokens']),
                     f(rs['overall']['kl_nats_per_token'], 6), f(rs['overall']['top1_agreement_pct'], 3),
                     f(rs['overall']['quant_ppl'], 4), f'{rs["wall_s"]:.1f}'])
    out.append(md_table(['candidate', 'Agentic tokens', 'Agentic KL', 'Agentic Top-1 %', 'Agentic PPL',
                         'Agentic wall s', 'smoke tokens', 'smoke KL', 'smoke Top-1 %', 'smoke PPL',
                         'smoke wall s'], rows,
                        'Step 0 — L25 proof-directory Agentic Coding and smoke KL (cached exp118 teacher)'))
    out.append(md_table(['item', 'value'], [
        ['locked winner policy', gate['winner_policy']],
        ['winner', gate['winner']],
        ['rule', gate['rule']],
        ['A1 strict dominance', str(gate['a1_strict_dom'])],
        ['A2 strict dominance', str(gate['a2_strict_dom'])],
        ['bytes equal', str(gate['budgets_equal'])],
        ['bit_error all zero', str(gate['bit_error_all_zero'])],
        ['preflight wall s', f'{psum["wall_s"]:.1f}'],
        ['teacher H_t counts sum', f'{psum["counts_t_sum"]:,}'],
        ['quant H_q counts sum', f'{psum["counts_q_sum"]:,}'],
        ['valid tokens', f'{psum["n_valid"]:,}'],
        ['L25 budget B', f'{psum["budget16"]:,}'],
        ['v118 spine bytes', f'{psum["spine_bytes"]:,}'],
        ['max units', str(psum['max_units'])],
    ], 'Step 0 — pre-flight gate result'))
    A('')

    # ---- Step 1 build ----
    A('## Step 1 — full 40-layer WELQ-Qwen4-35B-16GB v123 sequential build (cal_long_qwen4)')
    A('')
    A(f'Locked policy **`{gate["winner_policy"]}`**; `cal_long_qwen4` zero-leakage manifest '
      f'`{leak["manifest_sha256"][:16]}…`; 40/40 layers built sequentially with reload-forward hidden SQNR vs teacher '
      '`X_t` on the same batches; atomic per-layer save and crash-resumable progress. '
      'Mean/max RMS columns include spine + expert tensors; `bit_error == 0.0` everywhere.')
    A('')
    rows = []
    for L in range(40):
        r = bb[L]
        rows.append([str(L), r['type'], f'{r["mia_layer_bytes"]:,}', f'{r["stored_bytes"]:,}',
                     f'{r["budget_slack"]:,}', f'{r["spine_bytes"]:,}', f'{r["expert_bytes"]:,}',
                     f'{r["n_2_0"]}/{r["n_2_5"]}/{r["n_3_0"]}', str(r['units']),
                     f'{r["cal_hidden_sqnr_db"]:.4f}', f'{r["mean_rms_pct"]:.4f}',
                     f'{r["max_rms_pct"]:.4f}', f'{r["carry_after"]:,}',
                     f'{r["wall_s"]:.1f}', f'{r["expert_core_s"]:.1f}'])
    out.append(md_table(['L', 'type', 'Mia budget B', 'stored B', 'slack B', 'spine B', 'experts B',
                         'n20/25/30', 'units', 'hidden SQNR dB', 'mean RMS %', 'max RMS %',
                         'carry after B', 'wall s', 'expert core s'], rows,
                        'Step 1 — per-layer build table (40/40, locked policy)'))
    rows = []
    for L in range(40):
        r = bb[L]
        rows.append([str(L), r['p2b16_chosen'], f'{r["t_teacher"]:.1f}', f'{r["t_qcap"]:.1f}',
                     f'{r["t_spine"]:.1f}', f'{r["t_expert"]:.1f}', f'{r["t_save"]:.1f}',
                     f'{r["reload_load_s"]:.2f}', f'{r["reload_fwd_s"]:.1f}',
                     f'{r["cal_hidden_rms_pct"]:.4f}', f'{r["gdiag"]:.6e}',
                     f'{r["hq_ht_gu_rel_rms"]:.6f}'])
    out.append(md_table(['L', 'spine', 'H_t s', 'H_q s', 'spine s', 'expert s', 'save s',
                         'reload load s', 'reload fwd s', 'hidden RMS %', 'gdiag', 'H_q/H_t rel RMS'], rows,
                        'Step 1 — per-layer timing and diagnostics'))
    out.append(md_table(['metric', 'value'], [
        ['layers present / expected', f'{G["layers_present"]}/{G["layers_expected"]}'],
        ['bit_error max / all zero', f'{G["bit_error_max"]} / {G["bit_error_all_zero"]}'],
        ['repack equal all / checks', f'{G["repack_equal_all"]} / {G["repack_checks"]}'],
        ['tensors checked', f'{G["tensors_checked"]:,}'],
        ['layer stored bytes', f'{G["layer_stored_bytes"]:,}'],
        ['layer budget sum B', f'{G["layer_budget_sum"]:,}'],
        ['final layer slack B', f'{G["layer_final_slack"]:,}'],
        ['GPU text excl. lm_head B', f'{G["gpu_text_excl_lm_head_bytes"]:,}'],
        ['GPU text excl. lm_head GiB', f'{G["gpu_text_excl_lm_head_gib"]:.6f}'],
        ['Mia-16GB excl. ceiling B', f'{G["gpu_text_excl_ceiling"]:,}'],
        ['excl. <= ceiling', str(G["gpu_text_excl_pass"])],
        ['GPU text incl. lm_head B', f'{G["gpu_text_incl_lm_head_bytes"]:,}'],
        ['GPU text incl. lm_head GiB', f'{G["gpu_text_incl_lm_head_gib"]:.6f}'],
        ['Mia-16GB incl. ceiling B', f'{G["gpu_text_incl_ceiling"]:,}'],
        ['incl. <= ceiling', str(G["gpu_text_incl_pass"])],
        ['lm_head bytes / ceiling', f'{G["lm_head_bytes"]:,} / {G["lm_head_ceiling"]:,}'],
        ['Engram file bytes + LUT', f'{G["engram_file_bytes"]:,} + {G["engram_lut_bytes"]}'],
        ['Engram ceiling B', f'{G["engram_ceiling"]:,}'],
        ['sidecar bytes', str(G["sidecar_bytes"])],
        ['n20 / n25 / n30 totals', f'{G["n_2_0_total"]} / {G["n_2_5_total"]} / {G["n_3_0_total"]}'],
        ['zero leakage', str(leak["manifest_zero_leakage"])],
        ['manifest prompt/row hash disjoint', f'{leak["prompt_hash_disjoint"]} / {leak["row_hash_disjoint"]}'],
        ['normalized substring / word8 shingle disjoint', f'{leak["normalized_substring_checked"]} / {leak["word8_shingle_disjoint"]}'],
        ['v113 md5 unchanged', f'{pv["v113"]["md5"]} ({pv["v113"]["unchanged"]})'],
        ['v95 md5 unchanged', f'{pv["v95"]["md5"]} ({pv["v95"]["unchanged"]})'],
        ['v118 snapshot unchanged (files)', f'{snap118["unchanged"]} ({snap118["n_files"]})'],
        ['v121 snapshot unchanged (files)', f'{snap121["unchanged"]} ({snap121["n_files"]})'],
    ], 'Step 1 — strict reload integrity, byte ceilings, zero leakage and protected assets'))
    A('')

    # ---- Step 1 kernel parity + audits ----
    A('## Step 1 — native `gemv_col256.hip` parity (reloaded v123 L0/L25/L39) and resource audits')
    A('')
    rows = []
    for r in kp_dense:
        rows.append(['dense', r['rel'], f'{r["M"]}x{r["N"]}', str(r['k']), str(r['L']), str(r['n_lut']),
                     f(r['cos'], 9), sci(r['rel_L2'], 2), sci(r['maxdiff'], 2),
                     'PASS' if r['parity_ok'] else 'FAIL', f'{r["wall_s"]:.2f}'])
    out.append(md_table(['kind', 'tensor / group', 'MxN', 'k', 'L', 'n_lut', 'cos', 'rel_L2', 'maxdiff',
                         'parity', 'wall s'], rows,
                        'Step 1 — dense spine kernel parity (exact float-packed decode reference)'))
    rows = []
    for r in kp_moe:
        rows.append([str(r['layer']), f'{r["rate"]:.1f}', str(r['n_experts_group']),
                     ','.join(str(x) for x in r['selected_expert_ids'][:4]) + '…',
                     str(r['k']), str(r['L']), str(r['n_lut']), f(r['cos'], 9),
                     sci(r['rel_L2'], 2), sci(r['maxdiff'], 2),
                     'PASS' if r['parity_ok'] else 'FAIL', f'{r["wall_s"]:.2f}'])
    out.append(md_table(['L', 'rate bpw', 'group experts', 'selected ids (first 4)', 'k', 'L', 'n_lut',
                         'cos', 'rel_L2', 'maxdiff', 'parity', 'wall s'], rows,
                        'Step 1 — fused Top-8 MoE kernel parity per layer/rate group'))
    rows = []
    for lab in ('gemv_logn7', 'gemv_logn10'):
        s = ka_sum[lab]
        rows.append([lab, str(s['logn']), str(s['compile_rc']), str(s['n_functions']),
                     'YES' if s['zero_spills_priv'] else 'NO'])
    rows.append(['qwen4_decode (exp122 engine)', 'decode', str(ed_sum[0]['compile_rc']),
                 str(ed_sum[0]['n_functions']), 'YES' if ed_glob[0]['zero_spills_priv'] else 'NO'])
    out.append(md_table(['compiled kernel set', 'logn/arch', 'compile rc', 'functions parsed',
                         '0 priv / 0 spills'], rows,
                        'Step 1/2 — `-Rpass-analysis=kernel-resource-usage` audits'))
    A('')

    # ---- Step 2 Mia-11 ----
    A('## Step 2 — full 11-domain, 116,007-token Mia-11 showdown')
    A('')
    rows = []
    for name, r in full_models:
        o = r['overall']
        rows.append([name, f'{o["assistant_tokens"]:,}', f(o['kl_nats_per_token'], 6),
                     f(o['top1_agreement_pct'], 3), f(o['quant_ppl'], 4),
                     f'{o["delta_ppl_pct"]:+.3f}%', f'{r["wall_s"]:.1f}',
                     f'{r["peak_vram_gib"]:.3f}'])
    out.append(md_table(['model', 'assistant tokens', 'Overall KL', 'Top-1 %', 'quant PPL',
                         'delta PPL vs BF16', 'wall s', 'peak VRAM GiB'], rows,
                        'Step 2 — overall Mia-11 comparison (BF16 vs Mia-16GB vs v118/v121/v123)'))
    # per-domain KL
    dmap = {}
    for name, r in full_models:
        dmap[name] = {d['domain']: d for d in r['per_domain']}
    rows = []
    for dom in doms:
        vals = [dmap[name][dom] for name, _ in full_models]
        rows.append([dom, f'{vals[0]["assistant_tokens"]:,}',
                     f(vals[1]['kl_nats_per_token'], 6), f(vals[2]['kl_nats_per_token'], 6),
                     f(vals[3]['kl_nats_per_token'], 6), f(vals[4]['kl_nats_per_token'], 6),
                     f(vals[5]['kl_nats_per_token'], 6),
                     f'{vals[5]["kl_nats_per_token"] - vals[1]["kl_nats_per_token"]:+.6f}',
                     f'{vals[5]["kl_nats_per_token"] - vals[2]["kl_nats_per_token"]:+.6f}',
                     f'{vals[5]["top1_agreement_pct"]:.3f}',
                     f'{vals[5]["quant_ppl"]:.4f}'])
    out.append(md_table(['domain', 'tokens', 'Mia v2-16GB KL', 'Mia v3-16GB KL', 'v118 KL', 'v121 KL',
                         'v123 KL', 'v123 - v2 KL', 'v123 - v3 KL', 'v123 Top-1 %', 'v123 PPL'], rows,
                        'Step 2 — per-domain KL comparison (11 domains)'))
    wins_v3 = sum(1 for dom in doms if dmap['WELQ-Qwen4-35B-16GB v123'][dom]['kl_nats_per_token']
                  < dmap['Mia EXL3-v3-16GB'][dom]['kl_nats_per_token'])
    wins_v2 = sum(1 for dom in doms if dmap['WELQ-Qwen4-35B-16GB v123'][dom]['kl_nats_per_token']
                  < dmap['Mia EXL3-v2-16GB'][dom]['kl_nats_per_token'])
    wins_v121 = sum(1 for dom in doms if dmap['WELQ-Qwen4-35B-16GB v123'][dom]['kl_nats_per_token']
                    < dmap['WELQ-Qwen4-35B-12GB v121'][dom]['kl_nats_per_token'])
    out.append(md_table(['comparison', 'v123 KL wins / 11', 'v123 overall KL delta', 'v123 overall Top-1 delta pp',
                         'v123 PPL'], [
        ['v123 vs Mia v2-16GB', str(wins_v2),
         f'{v123["overall"]["kl_nats_per_token"] - ev0_by["mia_v2_16gb"]["overall"]["kl_nats_per_token"]:+.6f}',
         f'{v123["overall"]["top1_agreement_pct"] - ev0_by["mia_v2_16gb"]["overall"]["top1_agreement_pct"]:+.3f}',
         f'{v123["overall"]["quant_ppl"]:.4f} vs {ev0_by["mia_v2_16gb"]["overall"]["quant_ppl"]:.4f}'],
        ['v123 vs Mia v3-16GB', str(wins_v3),
         f'{v123["overall"]["kl_nats_per_token"] - ev0_by["mia_v3_16gb"]["overall"]["kl_nats_per_token"]:+.6f}',
         f'{v123["overall"]["top1_agreement_pct"] - ev0_by["mia_v3_16gb"]["overall"]["top1_agreement_pct"]:+.3f}',
         f'{v123["overall"]["quant_ppl"]:.4f} vs {ev0_by["mia_v3_16gb"]["overall"]["quant_ppl"]:.4f}'],
        ['v123 vs v121', str(wins_v121),
         f'{v123["overall"]["kl_nats_per_token"] - ref_by["welq_v121"]["overall"]["kl_nats_per_token"]:+.6f}',
         f'{v123["overall"]["top1_agreement_pct"] - ref_by["welq_v121"]["overall"]["top1_agreement_pct"]:+.3f}',
         f'{v123["overall"]["quant_ppl"]:.4f} vs {ref_by["welq_v121"]["overall"]["quant_ppl"]:.4f}'],
    ], 'Step 2 — v123 win counts and deltas'))
    A('')

    # ---- Step 2 engine ----
    A('## Step 2 — direct v123 plug-in into exp122 native engine (`qwen4_engine.py`)')
    A('')
    rows = []
    for r in ep:
        rows.append([str(r['prompt_index']), r['prompt_text'][:52] + '…', f'{r["exact_matches"]}/{r["tokens"]}',
                     f(r['cos_sim'], 9), sci(r['rel_L2'], 2), sci(r['max_abs'], 2),
                     f(r['worst_pos_cos'], 9), sci(r['worst_pos_rel_L2'], 2),
                     'PASS' if r['cos_sim'] >= 0.99999 and r['exact_matches'] >= 60 else 'CHECK'])
    out.append(md_table(['prompt', 'prompt text', 'greedy match', 'step0 logit cos', 'rel_L2', 'max|diff|',
                         'worst-pos cos', 'worst-pos rel_L2', 'gate'], rows,
                        'Step 2 — exact-FP32-decoded v123 reference parity (64+64 tokens)'))
    A(f'**Samples:** prompt 0: `{ep[0]["sample"].replace(chr(10), " ")}`  |  prompt 1: '
      f'`{ep[1]["sample"].replace(chr(10), " ")}`')
    A('')
    rows = []
    for r in eb:
        cm = r['components_ms']; g = r['graph']; e = r['eager']
        rows.append([str(r['ctx']), f'{g["wall_tok_s"]:.2f}', f'{g["gpu_tok_s"]:.2f}',
                     f'{g["gpu_ms_per_tok"]:.3f}', f'{e["wall_tok_s"]:.2f}',
                     f'{r["graph_vs_eager_logit_maxdiff"]:.1e}', sci(r['graph_vs_eager_logit_rel'], 1),
                     f'{r["peak_vram_gib"]:.3f}', f'{r["peak_reserved_gib"]:.3f}',
                     f'{r["load_s"]:.2f}', f'{r["prefill_s"]:.2f}',
                     f'{cm["qsa_10x"]:.3f}', f'{cm["gdn_30x"]:.3f}', f'{cm["lmhead_argmax"]:.3f}',
                     f'{cm["moe_40x"]:.3f}'])
    out.append(md_table(['ctx', 'graph wall tok/s', 'graph GPU tok/s', 'GPU ms/tok', 'eager wall tok/s',
                         'graph-eager max|diff|', 'rel', 'peak alloc GiB', 'peak reserved GiB', 'load s',
                         'prefill s', 'QSA ms', 'GDN ms', 'lm_head ms', 'MoE ms'], rows,
                        'Step 2 — heated single-capture HIP-Graph benchmark (128 generated tokens after warmup)'))
    out.append(md_table(['metric', 'value'], [
        ['graph vs eager max|diff| all ctx', f'{max(r["graph_vs_eager_logit_maxdiff"] for r in eb):.1e}'],
        ['graph same object / capture calls', f'{all(r["graph_same_object"] for r in eb)} / 1'],
        ['dynamic pos & kv_len OK', str(all(r["dynamic_pos_ok"] and r["dynamic_kv_ok"] for r in eb))],
        ['peak VRAM alloc (GiB)', f'{max(r["peak_vram_gib"] for r in eb):.3f}'],
        ['peak VRAM reserved (GiB)', f'{max(r["peak_reserved_gib"] for r in eb):.3f}'],
        ['Mia-16GB live best tok/s ctx128', f'{mia_live_best[128]:.3f}'],
        ['v123 graph wall tok/s ctx128', f'{ebm[128]["graph"]["wall_tok_s"]:.2f}'],
        ['Mia-16GB live best tok/s ctx2048', f'{mia_live_best[2048]:.3f}'],
        ['v123 graph wall tok/s ctx2048', f'{ebm[2048]["graph"]["wall_tok_s"]:.2f}'],
        ['v123 graph wall tok/s ctx8192', f'{ebm[8192]["graph"]["wall_tok_s"]:.2f}'],
        ['engine audit passed', str(ea[0]['passed'])],
        ['ext bound methods / forward accessor calls', f'{ea[0]["ext_bound_methods"]} / {ea[0]["forward_accessor_calls"]}'],
        ['single launch / replay per token', f'{ea[0]["single_cudagraph_capture"]} / {ea[0]["single_graph_replay_per_token"]}'],
    ], 'Step 2 — engine gates, VRAM, and static audit'))
    A('')

    # ---- Honest caveats & artifacts ----
    A('## Honest caveats and artifacts')
    A('')
    A('- `v123` uses the exact FP32-decoded reference for engine parity; the literal BF16-decoded `qwen4_stream` '
      'reference caveat from exp122 remains (documented there, not re-measured here).')
    A('- `make_tables123.py` asserts all cross-file identities above; no post-hoc scalar/alpha sidecar exists '
      f'(sidecar_bytes={G["sidecar_bytes"]}).')
    A('- 17 BF16 teacher logprob files in `/home/corba/exp118_work/tcache_qwen4_full` were repaired by exact '
      'recomputation from the cached BF16 teacher (verified against 53 existing files); the 16 large repaired files '
      'for this evaluation are stored outside the constrained root FS with symlinks at the canonical cache paths.')
    A('')
    A('Artifacts: `exp_opt/exp_opt123/scripts/{step0_mia_meta123.py,eval_mia123.py,bench_mia_live123.py,repair_tcache123.py,'
      'stream123.py,step0_preflight123.py,step0_preflight_gate123.py,build_layers123.py,finalize_ckpt123.py,'
      'kernel_parity123.py,audit_kernels123.py,parity_engine_v123.py,bench_engine123.py,collect_refs123.py,make_tables123.py}`; '
      'checkpoint `exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123/` (ignored by git); raw JSONL in `exp_opt/exp_opt123/results/`.')
    A('')

    txt = '\n'.join(out)
    (EXP / 'README.md').write_text(txt)
    print('WROTE', EXP / 'README.md', 'bytes', len(txt), 'lines', txt.count('\n') + 1)
    print('v123 KL', v123['overall']['kl_nats_per_token'], 'Top1', v123['overall']['top1_agreement_pct'],
          'PPL', v123['overall']['quant_ppl'],
          'vs Mia v3', v123['overall']['kl_nats_per_token'] - ev0_by['mia_v3_16gb']['overall']['kl_nats_per_token'],
          'wins_v3', wins_v3, 'wins_v2', wins_v2, 'wins_v121', wins_v121)


if __name__ == '__main__':
    main()
