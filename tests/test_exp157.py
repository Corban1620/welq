"""exp157 checks: 3-tier NemoChonk 2.50/2.80/3.00 ceilings, calibration, integrity, audits."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt157'
RES = EXP / 'results'
WORK = EXP / 'work'
CEIL = {'2.50': 31_002_202_991, '2.80': 34_383_875_730, '3.00': 36_839_048_866}
TAGS = {'2.50': '250', '2.80': '280', '3.00': '300'}


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def one(path, kind):
    r = [x for x in rows(path) if x.get('kind') == kind]
    assert r, (path, kind)
    return r[-1]


def test_exp157_data_and_calibration():
    data = one(RES / 'step0_data157.jsonl', 'step0_data157')
    assert data['eval_conversations'] == 42 and data['eval_domains'] == 11
    assert data['eval_assistant_tokens'] == 24317
    assert data['wt2_windows'] == 32 and data['wt2_window_len'] == 2048
    assert data['wt2_tokens'] == 65536 and data['wt2_scored_tokens'] == 65504
    cal = one(RES / 'step0_cal157.jsonl', 'step0_cal157')
    assert cal['total_tokens'] == 389120
    assert cal['onpolicy_fraction'] >= 0.85
    assert cal['zero_leakage'] and cal['overlap'] == 0
    assert cal['onpolicy_tokens'] == 5 * 33 * 2048
    man = json.load(open(WORK / 'cal_sc_nemochonk' / 'manifest157.json'))
    assert man['n_buckets'] == 5 and man['windows_per_bucket'] == 38
    assert man['zero_leakage'] is True
    assert man['onpolicy_fraction'] >= 0.85
    assert len(man['buckets']) == 5


def test_exp157_ceilings_allocation_and_build():
    rows_a = rows(RES / 'step1_alloc157.jsonl')
    acc = {r['tier']: r for r in rows_a if r.get('kind') == 'allocation157'}
    assert set(acc) == set(CEIL)
    for tier, r in acc.items():
        assert r['ceiling_text'] == CEIL[tier]
        assert 0 <= r['slack_bytes'] <= 2_000_000
        assert r['total_text_bytes'] <= CEIL[tier]
        assert abs(r['slack_bytes'] - (CEIL[tier] - r['total_text_bytes'])) < 2
    assert set(acc['2.50']['rate_counts']) <= {'2', '2.5', '3'}
    assert set(acc['2.80']['rate_counts']) <= {'2.5', '3', '3.5'}
    assert set(acc['3.00']['rate_counts']) <= {'2.5', '3', '3.5', '4'}
    summ = one(RES / 'step1_build_summary157.jsonl', 'build157_summary')
    assert summ['dedup_total']['requests'] > 0
    assert summ['teacher_hidden']['scratch_bytes'] < 4 * 2**30
    assert summ['lm_head']['stored_bytes'] == 604_504_064
    assert summ['teacher_hidden']['status'] == 'PASS'


def test_exp157_integrity_and_audits_if_built():
    if not all((WORK / 'ckpt' / f'welq_nemochonk_95b_{t}bpw' / 'layer_39.safetensors').exists()
               for t in CEIL):
        import pytest; pytest.skip('exp157 checkpoints not built yet')
    for tier, tag in TAGS.items():
        s = one(RES / 'step1_integrity157.jsonl', 'integrity_summary157')
        # check exact per-tier summary
        all_s = [r for r in rows(RES / 'step1_integrity157.jsonl')
                 if r.get('kind') == 'integrity_summary157']
        m = [r for r in all_s if r['tier'] == tier]
        assert m, tier
        m = m[-1]
        assert m['n_layers'] == 40 and m['all_bit_error_zero'] and m['repack_equal_all']
        assert m['expert_pairs'] == 14336
        assert m['total_text_bytes'] <= CEIL[tier]
        assert 0 <= m['text_slack'] <= 2_000_000
        assert m['zero_pickle'] is True
        layers = [r for r in rows(RES / 'step1_integrity157.jsonl')
                  if r.get('kind') == 'integrity_layer157' and r['tier'] == tier]
        assert len(layers) == 40
    prot = one(RES / 'step4_protected157.jsonl', 'protected_summary157')
    assert prot['tags'] == 19 and prot['all_unchanged'] is True
    if (RES / 'step4_source_audit157.jsonl').exists():
        sa = one(RES / 'step4_source_audit157.jsonl', 'source_audit157')
        assert sa['zero_forbidden'] and sa['zero_expandable_segments'] and sa['pass_all']
    if (RES / 'step4_kernel_audit157.jsonl').exists():
        ka = one(RES / 'step4_kernel_audit157.jsonl', 'resource_global_summary157')
        assert ka['zero_spills_priv'] and ka['n_functions'] > 0


def test_exp157_parity_bench_results_if_present():
    p = RES / 'step4_parity157.jsonl'
    if not p.exists():
        import pytest; pytest.skip('parity not run yet')
    sums = [r for r in rows(p) if r.get('kind') == 'parity_summary157']
    assert {r['tier'] for r in sums} >= {'2.50', '2.80', '3.00'}
    for r in sums:
        if r['tier'] in CEIL:
            assert r['status'] == 'PASS' and r['matches'] == 64 and r['min_cos'] >= 0.99999
    q = RES / 'step3_compare157.jsonl'
    if q.exists():
        c = one(q, 'compare157')
        assert c['bytes_ok'] is True
        assert {'welq300', 'welq280', 'welq250', 'v146'} <= set(c['monotonic_kl'])
