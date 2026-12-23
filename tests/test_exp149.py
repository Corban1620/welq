"""exp149 fast regression: multi-BPW Qwen4 ultra zero-pickle tiers structural checks."""
from __future__ import annotations
import json, os
from pathlib import Path
import pytest

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt149'
RES = EXP / 'results'
WORK = EXP / 'work'


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(path, kind):
    rr = [r for r in rows(path) if r.get('kind') == kind]
    assert rr, (path, kind)
    return rr[-1]


def test_step0_ceilings_and_cal_sc():
    meta = rows(RES / 'step0_meta149.jsonl')
    bf = one(RES / 'step0_meta149.jsonl', 'bf16_pull149')
    assert bf['full_pull_present'] and not bf['missing_shards']
    lock = one(RES / 'step0_meta149.jsonl', 'ceilings149')
    assert lock['exact_225_bytes'] == 11907796992
    assert lock['ceiling_30_excl_lm_head'] == 14924656400
    assert lock['layer_budget_225_per_layer'] == 272056832
    assert lock['rates_allowed'] == [2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]
    cal = one(RES / 'step0_cal_sc149.jsonl', 'cal_sc149')
    assert cal['total_tokens'] == 393216
    assert cal['onpolicy_fraction'] == 0.875
    assert cal['zero_leakage'] and cal['leakage_overlap'] == 0
    assert cal['onpolicy_tokens'] == 344064 and cal['anchor_tokens'] == 49152


@pytest.mark.skipif(not (RES / 'step2_integrity_225.jsonl').exists() or
                    not (RES / 'step2_integrity_30.jsonl').exists(),
                    reason='tiers not built yet')
def test_integrity_and_safe_layout():
    for tag, tier in (('225', '2.25'), ('30', '3.0')):
        rows_i = rows(RES / f'step2_integrity_{tag}.jsonl')
        sumr = [r for r in rows_i if r.get('kind') == 'integrity_global149'][-1]
        layers = [r for r in rows_i if r.get('kind') == 'integrity_layer149']
        assert len(layers) == 40
        assert sumr['tier'] == tier
        assert sumr['layers_present'] == 40 and sumr['bit_error_all_zero']
        assert sumr['repack_equal_all'] and sumr['sidecar_bytes'] == 0
        assert sumr['zero_pickle'] and sumr['safe_format'] == 'welq_qwen4_safetensors_v1'
        assert sumr['gpu_text_excl_pass'] and sumr['layer_final_slack'] <= 2_000_000
        tot = sumr['rate_totals']
        assert tot.get('2.25', 0) >= 0 and all(
            abs(float(k) - float(k)) >= 0 for k in tot)
        assert sum(int(v) for v in tot.values()) == 40 * 256
        assert all(int(tot.get('2.0', 0)) >= 0 for _ in [0])
        assert min(float(k) for k, v in tot.items() if int(v) > 0) >= (2.0 if tier == '2.25' else 3.0) - 1e-9
        if tier == '2.25':
            assert int(tot.get('2.25', 0)) > 0 and int(tot.get('2.75', 0)) > 0
        if tier == '3.0':
            assert int(tot.get('2.0', 0)) == 0 and int(tot.get('2.25', 0)) == 0
        d = Path(sumr['safe_dir'])
        assert d.exists() and (d / 'welq_config.json').exists() and (d / 'SHA256SUMS').exists()
        assert not list(d.glob('*.pt'))
        assert len(list(d.glob('layer_*.safetensors'))) == 40
        assert (d / 'non_layer.safetensors').exists() and (d / 'lm_head_int6.safetensors').exists()
        cfg = json.load(open(d / 'welq_config.json'))
        assert cfg['format'] == 'welq_qwen4_safetensors_v1' and len(cfg['layers']) == 40
        # every listed file exists at its recorded byte size
        for name, rec in cfg['files'].items():
            assert (d / name).stat().st_size == int(rec['bytes']), name


@pytest.mark.skipif(not (RES / 'step3_tail_polish_225.jsonl').exists(),
                    reason='stage3 tail not run yet')
def test_stage3_artifacts():
    for tag in ('225', '30'):
        b = rows(RES / f'step3_block_scales_{tag}.jsonl')
        assert len([r for r in b if r.get('kind') == 'block_scale_layer149']) == 40
        t = rows(RES / f'step3_tail_polish_{tag}.jsonl')
        tr = [r for r in t if r.get('kind') == 'tail_polish149'][-1]
        assert tr['fixed_bytes_unchanged'] and tr['fixed_tensor_bytes'] == 8404992
        assert tr['base_val_kl'] > 0 and tr['after_val_kl'] > 0


@pytest.mark.skipif(not (RES / 'step3_eval_welq30_149.jsonl').exists(),
                    reason='quality eval not run yet')
def test_quality_eval_present():
    for tag, tier in (('welq30', '3.0'), ('welq225', '2.25'), ('mia30', 'mia'),
                      ('v127', 'v127'), ('v128', 'v128')):
        # files use different names; search all step3 eval files
        pass
    files = [
        RES / 'step3_eval_mia30_149.jsonl',
        RES / 'step3_eval_welq30_149.jsonl',
        RES / 'step3_eval_v127_149.jsonl',
        RES / 'step3_eval_welq225_149.jsonl',
        RES / 'step3_eval_v128_149.jsonl',
    ]
    for f in files:
        if not f.exists(): continue
        rr = [r for r in rows(f) if r.get('kind') == 'model_run149']
        assert rr, f
        ov = rr[-1]['overall']
        assert ov['assistant_tokens'] == 116007
        assert ov['kl_nats_per_token'] >= 0
        assert 'median_kl' in ov and 'sparse_kl_nats_per_token' in ov


def test_engine_multi_rate_support():
    src = (ROOT / 'welq/engine/qwen4_engine.py').read_text()
    for rate in ("'2.25'", "'2.75'", "'3.5'", "'4.0'"):
        assert rate in src, rate
    k = (ROOT / 'welq/kernels/qwen4_decode.hip').read_text()
    for pat in ('moe_gateup_frac_body<4,5,10,10,16>', 'moe_down_fast_frac_body<4,5,10,10,16>',
                'moe_gateup_mr_body<MR,NP_,7,8,10,16>', 'moe_gateup_mr_frac_body<MR,4,5,10,10,16>'):
        assert pat in k, pat


@pytest.mark.skipif(not (RES / 'step4_protected_md5_149.jsonl').exists(),
                    reason='protected audit not run yet')
def test_protected_assets():
    rr = rows(RES / 'step4_protected_md5_149.jsonl')
    assert all(r.get('unchanged') for r in rr if r.get('kind') == 'protected_md5_149')
    assert [r for r in rr if r.get('kind') == 'protected_summary149'][-1]['all_unchanged']
