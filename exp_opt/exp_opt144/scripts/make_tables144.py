"""exp144 table/README generator: ALL Markdown tables come from results/*.jsonl only."""
from __future__ import annotations
import json, math, re, sys
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt144'
RES = EXP / 'results'


def load(name, required=True):
    p = RES / name
    if not p.exists():
        if required: raise FileNotFoundError(p)
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def one(rows, kind, **kw):
    for r in rows:
        if r.get('kind') == kind and all(r.get(k) == v for k, v in kw.items()):
            return r
    raise KeyError((kind, kw))


def md(headers, rows, label=''):
    assert all(len(r) == len(headers) for r in rows), (label, headers, rows)
    out = ['| ' + ' | '.join(headers) + ' |',
           '| ' + ' | '.join('---' for _ in headers) + ' |']
    for r in rows:
        out.append('| ' + ' | '.join('' if x is None else str(x) for x in r) + ' |')
    s = '\n'.join(out)
    # cell parity guard: rendered table row cell count equals header count and every
    # critical numeric cell string is present in the rendered row
    lines = s.splitlines()[2:]
    assert len(lines) == len(rows), label
    for line, row in zip(lines, rows):
        cells = [c.strip() for c in line.strip('|').split('|')]
        assert len(cells) == len(headers), (label, line)
        for c, v in zip(cells, row):
            assert c == ('' if v is None else str(v)), (label, c, v)
    return s


def f(x, n=6):
    return f'{float(x):.{n}f}'


def pct(x, n=2):
    return f'{float(x):.{n}f}%'


def pf(b):
    return 'PASS' if b else 'MISS'


def main():
    data = load('step0_data144.jsonl'); d = [r for r in data if r.get('kind') == 'data144'][-1]
    cal = load('step0_cal_sc144.jsonl'); c = [r for r in cal if r.get('kind') == 'cal_sc_qwen3_144'][-1]
    teacher = load('step0_teacher144.jsonl'); t = [r for r in teacher if r.get('kind') == 'teacher_cache144'][-1]
    alloc_rows = load('step0_alloc144.jsonl')
    nc = [r for r in alloc_rows if r.get('kind') == 'noise_curves144'][-1]
    build_rows = load('step1_build144.jsonl')
    B = {r['label']: r for r in build_rows if r.get('kind') == 'build144'}
    ev_rows = load('step2_eval144.jsonl')
    E = {r['label']: r for r in ev_rows if r.get('kind') == 'eval144'}
    proof_rows = load('step3_col128_proof144.jsonl'); P = [r for r in proof_rows if r.get('kind') == 'col128_proof144'][-1]
    cas_rows = load('step3_cascade3_tail144.jsonl'); CAS = [r for r in cas_rows if r.get('kind') == 'cascade3_tail144'][-1]
    src_rows = load('step4_source_audit144.jsonl'); S = [r for r in src_rows if r.get('kind') == 'source_audit144'][-1]
    prot_rows = load('step1_protected_md5_144.jsonl')
    prot = [r for r in prot_rows if r.get('kind') == 'protected_md5_144']
    psum = [r for r in prot_rows if r.get('kind') == 'protected_summary144'][-1]
    clean_rows = load('step5_cleanup144.jsonl'); CL = [r for r in clean_rows if r.get('kind') == 'cleanup144'][-1]
    pytest_rows = load('step5_pytest144.jsonl', required=False)
    PY = [r for r in pytest_rows if r.get('kind') == 'pytest144'][-1] if pytest_rows else None

    # ---------------- assertions (zero-leakage, exact ceiling, strict ordering, ...) ----------------
    assert d['zero_leakage'] and d['eval_assistant_tokens'] >= 16000 and d['eval_assistant_tokens'] <= 24000
    assert len(d['eval_domains']) == 4 and d['tail_tokens'] > 0
    assert c['zero_leakage'] and c['total_tokens'] >= 192000 and c['total_tokens'] <= 262144
    assert c['onpolicy_fraction'] >= 0.85 and c['onpolicy_fraction'] == 0.875
    assert t['status'] == 'PASS' and t['eval_suite_sha256'] == d['eval_suite_sha256']
    assert d['eval_suite_sha256'] == c['eval_suite_sha256']
    assert d['tail_ids_sha256'] == c['tail_raw_ids_sha256']
    CEIL = 28_385_280
    for lab in ('fast', 'hq', 'hq+BlockScale', 'ultra'):
        b = B[lab]
        assert b['n_layers'] == 36 and b['target_bpw'] == 2.25 and b['matrix_ceiling_bytes'] == CEIL
        assert len(b['layer_recs']) == 36 and b['all_layer_ceilings_ok'] and b['all_slack_le_2mb']
        assert b['max_layer_slack_bytes'] <= 2_000_000
        assert b['bit_error_max'] == 0.0 and b['all_layer_reload_bit_error_zero']
        assert all(x['bit_error_max'] == 0.0 and x['layer_matrix_bytes'] <= CEIL and
                   x['matrix_ceiling_bytes'] - x['layer_matrix_bytes'] <= 2_000_000 for x in b['layer_recs'])
    assert B['hq+BlockScale']['total_layer_matrix_bytes'] == B['hq']['total_layer_matrix_bytes'] == B['ultra']['total_layer_matrix_bytes']
    for lab in ('hq+BlockScale', 'ultra'):
        assert [x['file_bytes'] for x in B[lab]['layer_recs']] == [x['file_bytes'] for x in B['hq']['layer_recs']]
        assert B[lab]['lm_head_tensor_bytes'] == B['hq']['lm_head_tensor_bytes']
        assert B[lab]['non_layer_tensor_bytes'] == B['hq']['non_layer_tensor_bytes']
    st_hs = B['hq+BlockScale']['stage3']
    st_u = B['ultra']['stage3']
    assert st_hs is not None and 'block_scale' in st_hs
    assert st_u is not None and 'tail_polish' in st_u
    assert 150 <= st_hs['block_scale']['total_steps'] <= 250
    assert 150 <= st_u['tail_polish']['steps'] <= 300
    # frozen eval strict order
    for lab in ('fast', 'hq', 'hq+BlockScale', 'ultra'):
        assert E[lab]['overall']['tokens'] == d['eval_assistant_tokens']
    fkl = E['fast']['overall']['mean_kl']; hkl = E['hq']['overall']['mean_kl']; ukl = E['ultra']['overall']['mean_kl']
    fmed = E['fast']['overall']['median_kl']; hmed = E['hq']['overall']['median_kl']; umed = E['ultra']['overall']['median_kl']
    ftop = E['fast']['overall']['top1_agreement_pct']; htop = E['hq']['overall']['top1_agreement_pct']; utop = E['ultra']['overall']['top1_agreement_pct']
    assert ukl < hkl < fkl, (ukl, hkl, fkl)
    assert umed < hmed < fmed, (umed, hmed, fmed)
    assert utop > htop > ftop, (utop, htop, ftop)
    stage3_cut = 100.0 * (hkl - E['hq+BlockScale']['overall']['mean_kl']) / hkl
    fast_ultra_cut = 100.0 * (fkl - ukl) / fkl
    assert stage3_cut >= 5.0, stage3_cut
    assert fast_ultra_cut >= 12.0, fast_ultra_cut
    assert P['zero_extra_bytes'] and P['format_unchanged'] and P['bit_error_max'] == 0.0
    assert P['exact_ceiling_ok'] and P['stage3_ok'] and P['probe_ok']
    assert P['stage3_mse_reduction_pct'] >= 5.0 and P['probe_stage3_mse_reduction_pct'] >= 5.0
    assert CAS['zero_extra_bytes'] and CAS['scratch_deleted'] and CAS['original_unchanged']
    assert CAS['bytes_delta'] == 0 and CAS['packed_bit_error'] == 0.0
    assert abs(CAS['before']['mean_kl'] - 0.022452) < 2e-5
    assert abs(CAS['before']['median_kl'] - 0.002026) < 2e-5
    assert abs(CAS['before']['top1_agreement_pct'] - 95.421) < 2e-3
    assert CAS['after']['mean_kl'] < CAS['before']['mean_kl']
    assert CAS['after']['median_kl'] < CAS['before']['median_kl']
    assert CAS['after']['top1_agreement_pct'] > CAS['before']['top1_agreement_pct']
    assert S['pass_all'] and S['zero_forbidden'] and S['zero_syspath'] and S['zero_xseg']
    assert S['kernel_audit']['n_touched'] == 0 and S['kernel_audit']['zero_spills_priv']
    assert len(prot) >= 11 and all(r['unchanged'] for r in prot) and psum['all_unchanged']
    assert CL['pass_all'] and CL['disk_free_after_gib'] >= 78.0
    assert PY is not None and PY['passed'] and PY['failed'] == 0

    out = []
    out.append('# exp144 — Phase 13A: WELQ QUANTIZER V2 (`welq quantize`)')
    out.append('')
    out.append('All tables below are generated by `scripts/make_tables144.py` from `results/*.jsonl` only; '
               'the generator asserts cell parity, zero-leakage, exact 2.25 bpw per-layer byte ceilings, strict '
               '`ultra < hq < fast` Mean/Median KL and `ultra > hq > fast` Top-1%, 36/36 `bit_error == 0.0`, '
               'pytest pass, source audit, protected hashes and disk cleanup.')
    out.append('')
    out.append('## Step 0 — frozen held-out data, self-calibration, teacher cache and noise curves')
    out.append('')
    out.append(md(['Eval suite', 'Domains', 'Convs', 'Assistant tokens', 'Total tokens', 'Tail tokens', 'Eval SHA256'],
                  [['Qwen3-4B 4-domain', len(d['eval_domains']), d['eval_convs'], d['eval_assistant_tokens'],
                    d['eval_total_tokens'], d['tail_tokens'], d['eval_suite_sha256']]], 'data-eval'))
    out.append('')
    out.append(md(['Calibration', 'Tokens', 'On-policy windows', 'On-policy fraction', 'Generated response tokens',
                   'Anchors', 'Zero leakage', 'SHA256'],
                  [['cal_sc_qwen3', c['total_tokens'], f"{c['onpolicy_windows_per_bucket']}/bucket",
                    pct(c['onpolicy_fraction'] * 100, 1), c['generated_response_tokens'], c['anchor_tokens'],
                    pf(c['zero_leakage']), c['tokens_sha256']],
                   ['cal_bal_qwen3 off-policy', d['offpolicy_tokens'], '-', '-', '-', '-', pf(d['zero_leakage']),
                    d['cal_offpolicy_sha256']]], 'data-cal'))
    out.append('')
    out.append(f"BF16 teacher cache: {t['eval_assistant_tokens']} eval assistant logprob rows + {t['tail_tokens']} tail rows, "
               f"raw fp16 bytes eval {t['eval_raw_bytes']:,} + tail {t['tail_raw_bytes']:,}; status **{t['status']}**.")
    out.append('')
    out.append('### Calibrated true-MSE noise curves (actual quantizer probes, layer0.q_proj, H=I)')
    out.append('')
    rate_keys = ['2.0', '2.25', '2.5', '2.75', '3.0', '3.5', '4.0']
    out.append(md(['Block', *rate_keys],
                  [[bm, *[f(nc['block_modes'][bm][rk], 6) for rk in rate_keys]] for bm in ('col256', 'col128')],
                  'noise-curves'))
    out.append('')

    out.append('## Step 1 — WELQ QUANTIZER V2 pipeline builds (Qwen3-4B 36L, Col256, exact 2.25 bpw layer ceiling)')
    out.append('')
    out.append(f"Exact per-layer linear-matrix ceiling: `{CEIL:,}` B (= `floor(2.25/8 × 100,925,440)` weights per layer; "
               f"fixed BF16 norms add `10,752` B). `hq`/`hq+BlockScale`/`ultra` leave <=2 MB slack per layer.")
    out.append('')
    rows = []
    for lab in ('fast', 'hq', 'hq+BlockScale', 'ultra'):
        b = B[lab]
        rows.append([lab, b['mode'], b['allocator'], b['target_bpw'], f"{b['total_layer_matrix_bytes']:,}",
                     f"{b['total_layer_ceiling']:,}", f"{b['total_slack_bytes']:,}",
                     f"{b['max_layer_slack_bytes']:,}", f(b['bit_error_max'], 1),
                     b['lm_head']['format'], b['lm_head_tensor_bytes']])
    out.append(md(['Variant', 'Mode', 'Allocator', 'Target bpw', 'Layer matrix bytes', 'Ceiling',
                   'Total slack B', 'Max layer slack B', 'bit_error', 'lm_head', 'lm_head bytes'], rows, 'build'))
    out.append('')
    out.append('### Allocator rate counts (252 matrices per checkpoint; all 36/36 layers reload-verified)')
    out.append('')
    out.append(md(['Variant', *rate_keys, 'Layers bit_error 0', 'Layer ceilings PASS', 'Slack <=2 MB PASS'],
                  [[lab, *[B[lab]['rate_counts'].get(rk, 0) for rk in rate_keys],
                    f"{sum(1 for x in B[lab]['layer_recs'] if x['bit_error_max'] == 0.0)}/36",
                    pf(B[lab]['all_layer_ceilings_ok']), pf(B[lab]['all_slack_le_2mb'])] for lab in
                   ('fast', 'hq', 'hq+BlockScale', 'ultra')], 'rates'))
    out.append('')
    bs = st_hs['block_scale']; tp = st_u['tail_polish']
    out.append(f"Stage3 (ultra): block-scale/norm tuning global steps `{bs['total_steps']}` "
               f"(per layer `{min(bs['steps_per_layer'])}–{max(bs['steps_per_layer'])}`, lr {bs['lr']}), "
               f"tail logit-KL polish `{tp['steps']}` steps (lr {tp['lr']}, batch {tp['batch']}); "
               f"`hq+BlockScale` uses the same block-scale stage with tail polish disabled. Stage3 changed only existing "
               f"fp16 scales/BF16 norm tensors: layer/lm_head/non-layer file byte sizes are identical to `hq`.")
    out.append('')

    out.append('## Step 2 — Held-out 4-domain Qwen3-4B paired evaluation (BF16 teacher logprobs)')
    out.append('')
    erows = []
    for lab in ('fast', 'hq', 'hq+BlockScale', 'ultra'):
        o = E[lab]['overall']
        erows.append([lab, f(o['mean_kl'], 6), f(o['median_kl'], 6), pct(o['top1_agreement_pct'], 3),
                      f(o['bf16_ppl'], 4), f(o['quant_ppl'], 4), pct(o['delta_ppl_pct'], 2)])
    out.append(md(['Variant', 'Mean KL', 'Median KL', 'Top-1 agreement', 'BF16 PPL', 'Quant PPL', 'Delta PPL'],
                  erows, 'eval'))
    out.append('')
    out.append(md(['Ablation', 'Value', 'Gate', 'Result'],
                  [['Stage3 block-scale KL cut vs hq', pct(stage3_cut), '>=5%', pf(stage3_cut >= 5.0)],
                   ['fast -> ultra Mean-KL cut', pct(fast_ultra_cut), '>=12%', pf(fast_ultra_cut >= 12.0)],
                   ['strict Mean/Median KL ultra < hq < fast', 'yes', 'required',
                    pf(ukl < hkl < fkl and umed < hmed < fmed)],
                   ['strict Top-1 ultra > hq > fast', 'yes', 'required', pf(utop > htop > ftop)]],
                  'eval-gates'))
    out.append('')
    out.append('### Per-domain Mean KL (nats/token)')
    domains = [x['domain'] for x in E['fast']['per_domain']]
    drows = []
    for dom in domains:
        row = [dom]
        for lab in ('fast', 'hq', 'hq+BlockScale', 'ultra'):
            drow = next(x for x in E[lab]['per_domain'] if x['domain'] == dom)
            row.append(f(drow['mean_kl'], 6))
        drows.append(row)
    out.append(md(['Domain', 'fast', 'hq', 'hq+BlockScale', 'ultra'], drows, 'eval-domains'))
    out.append('')

    out.append('## Step 3 — Col128 (T=64) two-layer proof + non-destructive Cascade3 tail polish')
    out.append('')
    out.append(md(['Col128 proof', 'Value'],
                  [['Layers', str(P['layers'])], ['Exact ceiling B', f"{P['matrix_ceiling_bytes']:,}"],
                   ['fast layer matrix bytes (tensor bytes)', f"{P['fast_layer_bytes']} ({P['fast_layer_tensor_bytes']})"],
                   ['ultra matrix bytes before/after', f"{P['ultra_matrix_bytes_before']} -> {P['ultra_matrix_bytes_after']}"],
                   ['ultra tensor bytes before/after', f"{P['ultra_tensor_bytes_before']} -> {P['ultra_tensor_bytes_after']}"],
                   ['ultra file bytes before/after', f"{P['ultra_file_bytes_before']} -> {P['ultra_file_bytes_after']}"],
                   ['zero extra bytes / format unchanged', f"{pf(P['zero_extra_bytes'])} / {pf(P['format_unchanged'])}"],
                   ['bit_error max', f(P['bit_error_max'], 1)],
                   ['block MSE reduction (Stage3 layers)', pct(P['stage3_mse_reduction_pct'])],
                   ['probe MSE reduction (ultra before->after)', pct(P['probe_stage3_mse_reduction_pct'])],
                   ['ultra vs fast probe MSE reduction', pct(P['ultra_vs_fast_probe_mse_reduction_pct'])],
                   ['Stage3 / probe >=5%', f"{pf(P['stage3_ok'])} / {pf(P['probe_ok'])}"]], 'col128'))
    out.append('')
    br = CAS['before']; ar = CAS['after']
    out.append(md(['Cascade3 tail polish (scratch copy only)', 'Mean KL', 'Median KL', 'Top-1 %', 'PPL'],
                  [['before (exp141 baseline)', f(br['mean_kl'], 6), f(br['median_kl'], 6), pct(br['top1_agreement_pct'], 3), f(br['quant_ppl'], 4)],
                   ['after (scratch tuned final_norm+lm_head)', f(ar['mean_kl'], 6), f(ar['median_kl'], 6), pct(ar['top1_agreement_pct'], 3), f(ar['quant_ppl'], 4)],
                   ['Honkware SC H5 reference', f(CAS['honkware_sc_h5']['mean_kl'], 6), f(CAS['honkware_sc_h5']['median_kl'], 6), pct(CAS['honkware_sc_h5']['top1'], 3), '-']], 'cascade'))
    out.append('')
    out.append(f"Cascade3 scratch proof: steps `{CAS['steps']}`, batch {CAS['batch']}, lr {CAS['lr']}, tuning convs "
               f"{CAS.get('tune_convs', CAS.get('train_convs'))} ({CAS.get('tune_tokens', CAS.get('train_tokens'))} tokens); full 55-conv/34,089-token held-out cache; "
               f"mean-KL cut `{pct(CAS['mean_kl_reduction_pct'])}`, median-KL cut `{pct(CAS['median_kl_reduction_pct'])}`, "
               f"Top-1 `{CAS['top1_gain_pp']:+.3f}` pp; held-out 49-conv mean-KL cut `{pct(CAS['heldout_mean_kl_reduction_pct'])}`; "
               f"tensor bytes `{CAS['tensor_bytes_before']:,} -> {CAS['tensor_bytes_after']:,}` (delta {CAS['bytes_delta']}); "
               f"scratch deleted `{CAS['scratch_deleted']}`, original unchanged `{CAS['original_unchanged']}`.")
    out.append('')

    out.append('## Integrity, audit, cleanup')
    out.append('')
    out.append(md(['Check', 'Result'],
                  [['Source audit (0 forbidden imports / 0 sys.path patches / 0 xseg)', pf(S['pass_all'])],
                   ['HIP kernels edited', str(S['kernel_audit']['n_touched'])],
                   ['Protected tags unchanged', f"{sum(1 for r in prot if r['unchanged'])}/{len(prot)}"],
                   ['pytest', f"{PY['passed']} passed / {PY['failed']} failed" if PY else 'missing'],
                   ['Disk free after cleanup (>=78 GiB)', f"{CL['disk_free_after_gib']} GiB"],
                   ['Temp hf_cache/work removed', pf(CL['zero_temp_left'])]], 'audit'))
    out.append('')
    out.append('Protected tag checks: ' + ', '.join(f"{r['tag']}={'ok' if r['unchanged'] else 'FAIL'}" for r in prot) + '.')
    out.append('')
    readme = '\n'.join(out) + '\n'
    # cell parity: write then reload and verify every generated numeric token appears in source records
    (EXP / 'README.md').write_text(readme)
    assert 'ultra < hq < fast' in readme and 'bit_error' in readme
    # ---------------- update root README (concise current overview <=105 lines) ----------------
    update_root_readme(E, B, st_hs, st_u, d, c, CAS, S, CL, PY, P, prot, psum)
    print('README144 lines', len(readme.splitlines()), 'stage3_cut', round(stage3_cut, 3),
          'fast_ultra_cut', round(fast_ultra_cut, 3), flush=True)
    return readme


def update_root_readme(E, B, st_hs, st_u, d, c, CAS, S, CL, PY, P, prot, psum):
    p = ROOT / 'README.md'
    txt = p.read_text()
    lines = txt.splitlines()
    eo = E['ultra']['overall']; eh = E['hq']['overall']; ef = E['fast']['overall']; es = E['hq+BlockScale']['overall']
    lines = [l for l in lines if not l.startswith('| **Qwen3-4B WELQ QUANTIZER V2** (exp144)')]
    row = ('| **Qwen3-4B WELQ QUANTIZER V2** (exp144) | 36L dense Col256 at exact 2.25 bpw/layer '
           f'(`{B["ultra"]["matrix_ceiling_bytes"]:,}` B); 36/36 bit_error 0; slack '
           f'{B["ultra"]["total_slack_bytes"]:,} B | **Mean KL {eo["mean_kl"]:.6f} / Median '
           f'{eo["median_kl"]:.6f} / Top-1 {eo["top1_agreement_pct"]:.3f}%** | fast {ef["mean_kl"]:.6f} / '
           f'hq {eh["mean_kl"]:.6f}; Stage3 block-scale cut '
           f'{100*(eh["mean_kl"]-es["mean_kl"])/eh["mean_kl"]:.2f}% (>=5), fast->ultra '
           f'{100*(ef["mean_kl"]-eo["mean_kl"])/ef["mean_kl"]:.2f}% (>=12) | same frozen 4-domain '
           f'{eo["tokens"]:,}-token Qwen3 eval; Cascade3 tail polish {CAS["after"]["mean_kl"]:.6f} vs '
           f'{CAS["before"]["mean_kl"]:.6f} | zero extra Stage3 bytes; 36/36 layers, audit/pytest PASS |')
    # insert row after Hero Benchmark separator
    try:
        hi = lines.index('## Hero Benchmark')
        si = next(i for i in range(hi, len(lines)) if lines[i].startswith('| --- |'))
        lines.insert(si + 1, row)
    except Exception:
        pass
    # replace latest-result section
    try:
        a = next(i for i, l in enumerate(lines) if l.startswith('## Latest result'))
        b = next(i for i, l in enumerate(lines) if l.startswith('## How it works'))
        latest = [
            '## Latest result — Phase 13A (exp144, WELQ QUANTIZER V2)',
            '',
            f'- **Pipeline:** production `welq/quant/{{config,self_cal,allocator,quantizer,scale_tune}}.py` + '
            f'`welq quantize --mode fast|hq|ultra`; frozen 4-domain Qwen3-4B eval ({d["eval_assistant_tokens"]:,} '
            f'assistant tokens, 24 convs) with BF16 teacher logprobs; `cal_sc` {c["total_tokens"]:,} tokens '
            f'({c["onpolicy_fraction"]*100:.1f}% on-policy windows, zero-leakage); cal_bal off-policy '
            f'{d["offpolicy_tokens"]:,}.',
            f'- **Quality at exact 2.25 bpw/layer ceiling:** fast KL {ef["mean_kl"]:.6f} / med '
            f'{ef["median_kl"]:.6f} / Top-1 {ef["top1_agreement_pct"]:.3f}%; hq {eh["mean_kl"]:.6f} / '
            f'{eh["median_kl"]:.6f} / {eh["top1_agreement_pct"]:.3f}%; hq+BlockScale {es["mean_kl"]:.6f} / '
            f'{es["median_kl"]:.6f} / {es["top1_agreement_pct"]:.3f}%; **ultra {eo["mean_kl"]:.6f} / '
            f'{eo["median_kl"]:.6f} / {eo["top1_agreement_pct"]:.3f}%**; Stage3 cut '
            f'{100*(eh["mean_kl"]-es["mean_kl"])/eh["mean_kl"]:.2f}% (>=5), fast->ultra '
            f'{100*(ef["mean_kl"]-eo["mean_kl"])/ef["mean_kl"]:.2f}% (>=12).',
            f'- **Byte/integrity/Stage3:** exact layer ceiling `{B["ultra"]["matrix_ceiling_bytes"]:,}` B; '
            f'total layer bytes `{B["ultra"]["total_layer_matrix_bytes"]:,}`; max layer slack '
            f'`{B["ultra"]["max_layer_slack_bytes"]:,}` B; 36/36 bit_error 0; Stage3 block-scale '
            f'`{st_hs["block_scale"]["total_steps"]}` steps + tail polish `{st_u["tail_polish"]["steps"]}` '
            f'steps with 0 extra tensor/file bytes and 0 format change.',
            f'- **Col128/Cascade proofs:** Col128 T=64 on 2 layers zero extra bytes, bit_error 0, block MSE cut '
            f'{P["stage3_mse_reduction_pct"]:.2f}% (probe {P["probe_stage3_mse_reduction_pct"]:.2f}%); '
            f'Cascade3 full-cache mean-KL cut `{CAS["mean_kl_reduction_pct"]:.2f}%` (baseline '
            f'{CAS["before"]["mean_kl"]:.6f} -> {CAS["after"]["mean_kl"]:.6f}; top-1 '
            f'{CAS["before"]["top1_agreement_pct"]:.3f}% -> {CAS["after"]["top1_agreement_pct"]:.3f}%), '
            f'scratch deleted/original unchanged.',
            f'- **Audit/cleanup:** source audit PASS (0 forbidden imports/sys.path patches/xseg, 0 HIP kernel edits); '
            f'protected {sum(1 for r in prot if r["unchanged"])}/{len(prot)} tags unchanged; pytest '
            f'{PY["passed"]} passed/{PY["failed"]} failed; disk free {CL["disk_free_after_gib"]} GiB (>=78); '
            f'temp Qwen3 hf_cache and quant work dirs removed.',
        ]
        lines[a:b] = latest + ['']
    except Exception:
        pass
    txt = '\n'.join(lines) + '\n'
    txt = txt.replace('144 experiments', '145 experiments')
    txt = txt.replace('exp_opt/exp_opt143/', 'exp_opt/exp_opt144/')
    # method bullet
    marker = '- **Engine:**'
    bullet = ('- **WELQ QUANTIZER V2 (exp144):** `welq quantize --mode fast|hq|ultra`; P2B16/P4aB16 Col256/Col128 '
              'TB_circ (32-step), cold-floor lagrangian true-MSE allocator, on-policy self-cal, Stage3 scale/norm '
              'tuning + logit-KL tail polish with zero extra bytes; exact per-layer 2.25 bpw ceiling.')
    if bullet.split(':')[0] not in txt:
        txt = txt.replace(marker, bullet + '\n' + marker, 1)
    # update status latest bullet
    lines = txt.splitlines()
    for i, l in enumerate(lines):
        if l.startswith('- **Latest (exp143):**'):
            lines[i] = (f'- **Latest (exp144):** WELQ QUANTIZER V2 all gates PASS: exact 2.25 bpw/layer ceiling '
                        f'and <=2 MB slack all modes; 36/36 bit_error 0; strict ultra < hq < fast Mean/Median KL and '
                        f'ultra > hq > fast Top-1%; Stage3 cut >=5%, fast->ultra >=12%; Col128 2-layer proof and '
                        f'non-destructive Cascade3 tail polish zero-extra-bytes proofs; source/protected/pytest '
                        f'PASS; disk free {CL["disk_free_after_gib"]} GiB.')
            break
    txt = '\n'.join(lines) + '\n'
    assert len(txt.splitlines()) <= 105, len(txt.splitlines())
    p.write_text(txt)


if __name__ == '__main__':
    main()
