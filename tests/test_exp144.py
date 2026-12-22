"""exp144 tests: WELQ QUANTIZER V2 modules, allocator/self-cal contracts and result gates."""
from __future__ import annotations
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt144'
RES = EXP / 'results'


def _rows(name):
    p = RES / name
    assert p.exists(), f'missing result {p}'
    return [json.loads(l) for l in open(p) if l.strip()]


def test_quantizer_v2_presets_modules_and_cli_flags():
    from welq.quant.config import preset, MATRIX_NAMES, exact_bpw_ceiling, layer_shapes
    f = preset('fast'); h = preset('hq'); u = preset('ultra')
    assert f.mode == 'fast' and f.gamma_tag == 'P2B16' and len(f.gammas) == 2
    assert f.allocator == 'proxy_sensitivity' and f.calibration_kind == 'offpolicy_balanced'
    assert h.mode == 'hq' and h.gamma_tag == 'P4aB16' and len(h.gammas) == 4
    assert h.allocator == 'lagrangian_mse' and h.calibration_kind == 'onpolicy_selfcal'
    assert h.lm_head_format == 'int6_res1_hweighted'
    assert u.mode == 'ultra' and 150 <= u.scale_tune_steps <= 250 and 150 <= u.tail_polish_steps <= 300
    for m in ('config', 'self_cal', 'allocator', 'quantizer', 'scale_tune'):
        assert (ROOT / 'welq/quant' / f'{m}.py').exists()
    assert MATRIX_NAMES == ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
    cfg = {'hidden_size': 2560, 'num_attention_heads': 32, 'num_key_value_heads': 8,
           'head_dim': 128, 'intermediate_size': 9728}
    assert exact_bpw_ceiling(layer_shapes(cfg), 2.25) == 28_385_280
    r = subprocess.run([sys.executable, '-m', 'welq.cli', 'quantize', '--help'],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    for flag in ('--mode', '--target-bytes', '--target-bpw', '--block-mode', '--cold-floor-bpw',
                 '--spine-mode', '--scale-tune-steps', '--tail-polish-steps', '--resume'):
        assert flag in r.stdout, flag


def test_allocator_exact_layer_ceiling_and_slack():
    from welq.quant.config import preset, layer_shapes, exact_bpw_ceiling
    from welq.quant.allocator import allocate_model, matrix_stored_bytes, RATES
    cfg = {'hidden_size': 2560, 'num_attention_heads': 32, 'num_key_value_heads': 8,
           'head_dim': 128, 'intermediate_size': 9728}
    shapes = layer_shapes(cfg); ceil = exact_bpw_ceiling(shapes, 2.25)
    mats = {}
    for L in range(3):
        arr = []
        for i, (name, (M, N)) in enumerate(shapes.items()):
            s = (0.4 if name in ('k_proj', 'v_proj') else 1.0) * (1.0 + 0.05 * ((L * 7 + i) % 4))
            arr.append(dict(name=name, M=M, N=N, sensitivity=s, true_mse=s * 1e4))
        mats[L] = arr
    for allocator in ('proxy_sensitivity', 'lagrangian_mse'):
        assigned, info = allocate_model(mats, {L: ceil for L in range(3)}, target_bpw=2.25,
                                        cold_floor_bpw=2.0, allocator=allocator)
        assert info['all_layer_ceilings_ok'] and info['all_slack_le_2mb']
        assert info['max_layer_slack'] <= 2_000_000
        for L, arr in assigned.items():
            assert sum(x['bytes'] for x in arr) <= ceil
            assert all(x['rate'] in RATES for x in arr)
            assert all(x['rate'] >= 2.0 - 1e-9 for x in arr)
            assert any(x['cold'] for x in arr)
            for x in arr:
                assert x['bytes'] == matrix_stored_bytes(x['M'], x['N'], x['rate'])


def test_self_cal_zero_leakage_and_fraction_contract():
    from welq.quant.self_cal import (char64_set, norm_text, verify_zero_leakage,
                                     verify_cal_sc_npz)
    s = '  AbC   123  ' * 20
    assert len(char64_set(s)) > 0 and norm_text(' A   B ') == 'a b'
    class Tok:
        def decode(self, ids, skip_special_tokens=False):
            return 'x' * 300
    t = np.array([1, 2, 3], dtype=np.int32)
    with pytest.raises(AssertionError):
        verify_zero_leakage(t, Tok(), [char64_set('x' * 200)])
    out = verify_zero_leakage(t, Tok(), [char64_set('y' * 200)])
    assert out['zero_leakage'] and out['overlap'] == 0
    arr = np.zeros((4, 24, 2048), dtype=np.int32)
    v = verify_cal_sc_npz(arr, Tok(), set(), set(), onpolicy_windows_per_bucket=21)
    assert abs(v['onpolicy_fraction'] - 0.875) < 1e-9
    with pytest.raises(ValueError):
        verify_cal_sc_npz(arr, Tok(), set(), set(), onpolicy_windows_per_bucket=20)


def test_exp144_pipeline_data_and_build_gates():
    data = _rows('step0_data144.jsonl'); d = [r for r in data if r.get('kind') == 'data144'][-1]
    cal = [r for r in _rows('step0_cal_sc144.jsonl') if r.get('kind') == 'cal_sc_qwen3_144'][-1]
    assert d['zero_leakage'] and 16000 <= d['eval_assistant_tokens'] <= 24000
    assert len(d['eval_domains']) == 4 and d['tail_tokens'] > 0
    assert cal['zero_leakage'] and 192000 <= cal['total_tokens'] <= 262144
    assert cal['onpolicy_fraction'] >= 0.85
    assert cal['eval_suite_sha256'] == d['eval_suite_sha256']
    assert cal['tail_raw_ids_sha256'] == d['tail_ids_sha256']
    builds = {r['label']: r for r in _rows('step1_build144.jsonl') if r.get('kind') == 'build144'}
    assert set(builds) == {'fast', 'hq', 'hq+BlockScale', 'ultra'}
    for lab, b in builds.items():
        assert b['n_layers'] == 36 and b['target_bpw'] == 2.25
        assert b['matrix_ceiling_bytes'] == 28_385_280
        assert b['all_layer_ceilings_ok'] and b['all_slack_le_2mb']
        assert b['max_layer_slack_bytes'] <= 2_000_000
        assert b['bit_error_max'] == 0.0 and b['all_layer_reload_bit_error_zero']
        assert len(b['layer_recs']) == 36
        assert all(x['bit_error_max'] == 0.0 for x in b['layer_recs'])
        assert all(x['layer_matrix_bytes'] <= x['matrix_ceiling_bytes'] for x in b['layer_recs'])
        assert all(x['matrix_ceiling_bytes'] - x['layer_matrix_bytes'] <= 2_000_000 for x in b['layer_recs'])
    assert builds['hq']['total_layer_matrix_bytes'] == builds['ultra']['total_layer_matrix_bytes'] == builds['hq+BlockScale']['total_layer_matrix_bytes']
    assert [x['file_bytes'] for x in builds['ultra']['layer_recs']] == [x['file_bytes'] for x in builds['hq']['layer_recs']]
    st_hs = builds['hq+BlockScale']['stage3']; st_u = builds['ultra']['stage3']
    assert st_hs and 150 <= st_hs['block_scale']['total_steps'] <= 250
    assert st_u and 150 <= st_u['tail_polish']['steps'] <= 300


def test_exp144_eval_strict_order_and_stage3_gates():
    ev = {r['label']: r for r in _rows('step2_eval144.jsonl') if r.get('kind') == 'eval144'}
    assert set(ev) == {'fast', 'hq', 'hq+BlockScale', 'ultra'}
    f, h, hs, u = (ev[x]['overall'] for x in ('fast', 'hq', 'hq+BlockScale', 'ultra'))
    assert u['mean_kl'] < h['mean_kl'] < f['mean_kl']
    assert u['median_kl'] < h['median_kl'] < f['median_kl']
    assert u['top1_agreement_pct'] > h['top1_agreement_pct'] > f['top1_agreement_pct']
    assert 100.0 * (h['mean_kl'] - hs['mean_kl']) / h['mean_kl'] >= 5.0
    assert 100.0 * (f['mean_kl'] - u['mean_kl']) / f['mean_kl'] >= 12.0
    assert ev['fast']['overall']['tokens'] == ev['ultra']['overall']['tokens'] == 16059


def test_exp144_col128_and_cascade3_proofs_and_audits():
    pr = [r for r in _rows('step3_col128_proof144.jsonl') if r.get('kind') == 'col128_proof144'][-1]
    assert pr['block_mode'] == 'col128' and pr['T'] == 64 and pr['layers'] == [0, 1]
    assert pr['zero_extra_bytes'] and pr['format_unchanged'] and pr['bit_error_max'] == 0.0
    assert pr['exact_ceiling_ok'] and pr['stage3_ok'] and pr['probe_ok']
    assert pr['stage3_mse_reduction_pct'] >= 5.0 and pr['probe_stage3_mse_reduction_pct'] >= 5.0
    cas = [r for r in _rows('step3_cascade3_tail144.jsonl') if r.get('kind') == 'cascade3_tail144'][-1]
    assert cas['zero_extra_bytes'] and cas['bytes_delta'] == 0 and cas['packed_bit_error'] == 0.0
    assert cas['scratch_deleted'] and cas['original_unchanged']
    assert abs(cas['before']['mean_kl'] - 0.022452) < 2e-5
    assert cas['after']['mean_kl'] < cas['before']['mean_kl']
    assert cas['after']['median_kl'] < cas['before']['median_kl']
    assert cas['after']['top1_agreement_pct'] > cas['before']['top1_agreement_pct']
    sa = [r for r in _rows('step4_source_audit144.jsonl') if r.get('kind') == 'source_audit144'][-1]
    assert sa['pass_all'] and sa['zero_forbidden'] and sa['zero_syspath'] and sa['zero_xseg']
    assert sa['kernel_audit']['n_touched'] == 0 and sa['kernel_audit']['zero_spills_priv']
    prot = [r for r in _rows('step1_protected_md5_144.jsonl') if r.get('kind') == 'protected_md5_144']
    psum = [r for r in _rows('step1_protected_md5_144.jsonl') if r.get('kind') == 'protected_summary144'][-1]
    assert len(prot) >= 11 and all(r['unchanged'] for r in prot) and psum['all_unchanged']
    cl = [r for r in _rows('step5_cleanup144.jsonl') if r.get('kind') == 'cleanup144'][-1]
    assert cl['pass_all'] and cl['disk_free_after_gib'] >= 78.0 and cl['zero_temp_left']
    py_path = RES / 'step5_pytest144.jsonl'
    if py_path.exists():
        py = [r for r in _rows('step5_pytest144.jsonl') if r.get('kind') == 'pytest144'][-1]
        assert py['passed'] and py['failed'] == 0
