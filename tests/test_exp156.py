"""exp156 fast checks: ceiling lock and feasibility probe invariants."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'exp_opt/exp_opt156/results'


def load(name):
    p = RES / name
    assert p.exists(), p
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def test_exp156_ceilings_and_probe():
    rows = load('step0_ceilings156.jsonl')
    metas = {r['tag']: r for r in rows if r.get('kind') == 'meta_competitor'}
    assert set(metas) == {'sc260', 'sc312', 'ab302'}
    lock = [r for r in rows if r.get('kind') == 'locked_ceilings156'][0]
    assert lock['ceil_250_text_bytes'] < metas['sc260']['text_excl_vision_mtp_bytes']
    assert lock['ceil_300_text_bytes'] < metas['sc312']['text_excl_vision_mtp_bytes']
    assert lock['ceil_300_text_bytes'] < metas['ab302']['text_excl_vision_mtp_bytes']
    assert lock['ceil_250_text_bytes'] < lock['ceil_280_text_bytes'] < lock['ceil_300_text_bytes']
    probe = load('step0_probe156.jsonl')
    rate = [r for r in probe if r.get('kind') == 'engine_rate_support156'][0]
    assert rate['fractional_supported'] is False
    assert {m['bpw'] for m in rate['missing_rates']} == {2.25, 2.75, 3.5, 4.0}
    qt = [r for r in probe if r.get('kind') == 'quant_probe156'][0]
    assert qt['per_expert_s'] > 0 and qt['extrapolated_quant_hours_3_tiers_all_experts'] > 0
    src = [r for r in probe if r.get('kind') == 'source_probe156'][0]
    assert src['source_shards'] == 14
