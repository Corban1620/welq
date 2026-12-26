"""exp154 fast checks: offload margin env and exp154 step0/step1 artifacts."""
from pathlib import Path
import json, os
ROOT = Path(__file__).resolve().parents[1]

def test_exp154_results_invariants():
    d = ROOT / 'exp_opt/exp_opt154/results'
    p0 = d / 'step0_profile154.jsonl'
    p1 = d / 'step1_cache154.jsonl'
    if not p0.exists() or not p1.exists():
        import pytest; pytest.skip('exp154 artifacts missing')
    r0 = [json.loads(l) for l in p0.read_text().splitlines() if l.strip()]
    dec = [r for r in r0 if r.get('kind') == 'step0_decode154'][0]
    assert dec['top10_gpu'] and len(dec['top10_gpu']) == 10
    r1 = [json.loads(l) for l in p1.read_text().splitlines() if l.strip()]
    bs = [r for r in r1 if r.get('kind') == 'step1_cache154']
    assert len(bs) == 2 and all(r['peak_reserved_gib'] <= 15.2 for r in bs)
    assert all(r['tok_s'] > 0 for r in bs)
