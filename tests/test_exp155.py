"""exp155 fast checks: decode profile/launch gate artifact invariants."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]

def test_exp155_launch_gate_artifact():
    d = ROOT / 'exp_opt/exp_opt155/results'
    p = d / 'step0_profile155.jsonl'
    if not p.exists():
        import pytest; pytest.skip('exp155 artifacts missing')
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    dec = [r for r in rows if r.get('kind') == 'step0_decode155'][0]
    gate = [r for r in rows if r.get('kind') == 'step1_launch_gate155'][0]
    assert len(dec['top10_gpu']) == 10
    assert gate['python_calls_per_layer'] == 40
    assert gate['target_le_300'] is False
