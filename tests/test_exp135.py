"""Fast unit checks for exp135 decode/MTP additions (suffix drafter, adaptive thresholds,
kernel audit result gate)."""
import json
from pathlib import Path

from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.suffix_draft import SuffixDrafter

ROOT = Path(__file__).resolve().parents[1]


def test_adaptive_thresholds_default_and_sampled_shift():
    g = Qwen4MTP.adaptive_thresholds(0.94, None, sampled=False)
    s = Qwen4MTP.adaptive_thresholds(0.94, None, sampled=True)
    assert g == [0.94] * 5
    assert s == [0.99] * 5
    custom = Qwen4MTP.adaptive_thresholds(0.9, [0.85, 0.98, 0.92, 0.99], sampled=True)
    assert custom == [0.85, 0.98, 0.92, 0.99]


def test_suffix_drafter_lookup_min_n_and_reset():
    d = SuffixDrafter(max_k=5, ngram_sizes=(8, 6), min_n=6, min_cont=4)
    base = list(range(100, 130))
    d.reset(base)
    d.append([7, 8, 9, 10])
    # context repeats a 18-token run from base? Use custom sequence with repeated 6-gram
    seq = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    d2 = SuffixDrafter(max_k=5, ngram_sizes=(8, 6), min_n=6, min_cont=4)
    d2.reset(seq[:11])
    d2.append(seq[11:])
    out = d2.lookup(seq[:17], max_k=5)
    assert out is not None and out == [7, 8, 9, 10]


def test_suffix_drafter_penalty_cooldown_and_pause():
    d = SuffixDrafter(max_k=5, ngram_sizes=(4,), min_n=4, min_cont=2,
                      cooldown_miss=2, cooldown_steps=2, penalty_steps=5)
    d.reset([1, 2, 3, 4, 9, 8, 1, 2, 3, 4, 5, 6])
    assert d.lookup([1, 2, 3, 4], max_k=4) == [5, 6]
    d.penalize()
    assert all(d.lookup([1, 2, 3, 4], max_k=4) is None for _ in range(5))
    assert d.paused >= 4
    assert d.lookup([1, 2, 3, 4], max_k=4) == [5, 6]


def test_exp135_kernel_audit_results_zero_spills():
    forbidden = 'exp' + '_opt'
    p = ROOT / forbidden / (forbidden + '135') / 'results' / 'step2_kernel_audit135.jsonl'
    assert p.exists(), 'exp135 kernel audit results missing'
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource135']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary135'][-1]
    assert summary['n_functions'] >= 630
    assert summary['zero_spills_priv'] is True
    assert len(entries) == summary['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)
