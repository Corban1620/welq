"""exp151 structural checks: smooth native rates, spine-smart allocation, H4 head, gates."""
from __future__ import annotations
import json, os, hashlib
from pathlib import Path
import pytest

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt' / 'exp_opt151'
RES = EXP / 'results'
WORK = EXP / 'work'
CEIL = {'2.0': 8_923_713_236, '2.25': 9_919_961_300, '2.5': 10_916_209_364}


def rows(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(p, kind):
    rr = [r for r in rows(p) if r.get('kind') == kind]
    assert rr, (p, kind)
    return rr[-1]


def test_native_151_rate_support_sources():
    from welq.codebooks.col256 import CFGS, cfg
    from welq.codebooks.col128 import Col128Codec
    assert 1.5 in CFGS and 1.75 in CFGS
    assert cfg(1.75)['k'] == 3 and cfg(1.75)['k_alt'] == 4 and cfg(1.75)['L'] == 11
    v = (ROOT / 'welq/kernels/viterbi_col256_151.hip').read_text()
    for pat in ('DISP(64,11,3,0)', 'DISP(64,11,3,4)'):
        assert pat in v, pat
    n = (ROOT / 'welq/kernels/nemotron_decode151.hip').read_text()
    for pat in ('col128_dot_body_g<3,11>', 'col128_dot_body_frac<3,4,11>',
                'col128_dense_dot_k_kernel', 'dequant_col128_wprime_kernel<3,11>',
                'dequant_col128_wprime_frac_kernel<3,4,11>'):
        assert pat in n, pat
    src = (ROOT / 'welq/engine/nemotron_engine.py').read_text()
    assert '_spine_linear' in src and 'col128_dense_dot_k' in src


def test_meta_prep_cal_and_wt2_zero_leakage():
    meta = one(RES / 'step0_meta151.jsonl', 'meta151')
    assert meta['buckets']['2.0']['total'] == CEIL['2.0']
    assert meta['buckets']['2.5']['total'] == CEIL['2.5']
    assert meta['buckets']['2.25']['total'] == CEIL['2.25']
    assert meta['lm_head_bucket'] == 176_428_292
    assert meta['lm_head_base_bytes'] + meta['lm_head_residual_bytes'] == 176_428_292
    assert meta['expert_rates'] == [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5]
    cal = one(RES / 'step0_prep_cal151.jsonl', 'cal_sc_cascade3_151')
    assert cal['total_tokens'] == 516096 and cal['onpolicy_fraction'] >= 0.85
    assert cal['zero_leakage'] and cal['leakage_overlap'] == 0
    wt = one(RES / 'step0_wt2_151.jsonl', 'wt2_slice151')
    assert wt['windows'] == 10 and wt['window_len'] == 2048 and wt['total_tokens'] == 20480


def test_allocations_spine_smart_and_exact_ceilings():
    for tier in ('2.0', '2.25', '2.5'):
        a = one(RES / 'step1_alloc151.jsonl', 'allocation151') if tier == '2.0' else None
        p = WORK / f'allocation151_{tier}.json'
        if not p.exists(): pytest.skip('alloc not yet generated')
        al = json.load(open(p))
        assert al['total_text_bytes'] <= al['text_ceiling']
        assert al['slack_bytes'] <= 2_000_000
        assert sum(int(v) for v in al['expert_counts'].values()) == 5888
        assert set(float(k) for k in al['expert_counts']) <= {1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5}
        spine = [v for L in range(52) for v in al['layers'][str(L)].values() if v['group'] == 'spine']
        assert len(spine) == 116
        for v in spine:
            if v['name'].startswith(('mamba_', 'attn_')):
                assert v['kind'] == 'int8'
            else:
                assert v['kind'] in ('int8', 'col128') and (v['kind'] == 'int8' or float(v['rate']) == 4.0)


def test_head_exact_bytes_if_present():
    p = RES / 'step1_head151.jsonl'
    if not p.exists(): pytest.skip('head not built')
    h = one(p, 'head151')
    assert h['tensor_bytes'] == 176_428_292 and h['base_bytes'] == 132_388_100 and h['residual_bytes'] == 44_040_192
    assert h['residual_cols'] == 2672 and h['base_rate'] == 3.0 and h['mse_reduction_pct'] > 0


def test_finalize_integrity_if_present():
    for tier in ('2.0', '2.25', '2.5'):
        p = RES / f'step1_finalize_{tier}.jsonl'
        if not p.exists(): pytest.skip(f'{tier} finalize not yet generated')
        s = one(p, 'finalize151')
        assert s['layers'] == 52 and s['expert_matrices'] == 5888
        assert s['spine_int8_matrices'] + s['spine_col128_matrices'] == 116
        assert s['bit_error_max'] == 0.0 and s['repack_equal_all'] and s['zero_sidecars'] and s['zero_pickle']
        assert s['total_tensor_bytes'] <= CEIL[tier]
        assert s['text_slack_bytes'] <= 2_000_000 and s['lm_head_bytes'] == 176_428_292
        assert s['pass_all']
