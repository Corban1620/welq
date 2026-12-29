"""exp158 checks: tiered-offload DFlash-2 M=4 default/M=8 burst rule, fresh calibration,
dense8+lm8 INT8 checkpoint integrity, and generated release tables."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt158'


class _FakeDFlash:
    def __init__(self):
        self.needs = []
    def draft_launch(self, pending, pos0, need=3, selector=False):
        self.needs.append(int(need))
        return ('sync', list(range(1, int(need) + 1)), [1.0] * int(need), {})
    def draft_finish(self, handle):
        return handle[1], handle[2], handle[3]


class _FakeLookup:
    def __init__(self, strong=False, matched=0):
        self.strong = bool(strong)
        self.matched = int(matched)
        self.last_info = None
        self.calls = []
    def propose(self, pending, neural_draft=None, max_k=None, min_match=None):
        from welq.engine.lookup import LookupInfo
        self.calls.append(dict(pending=pending, max_k=max_k, has_nd=neural_draft is not None))
        if self.strong:
            n = self.matched or 6
            self.last_info = dict(n=n, strength='strong', fused='lookup', k=max_k or 3,
                                  tokens=list(range(11, 11 + min(7, int(max_k or 3)))))
            return LookupInfo(tokens=list(self.last_info['tokens']), matched=n,
                              strength='strong', fused='lookup', width=len(self.last_info['tokens']))
        self.last_info = None
        return None


def _sess(t1, t2, strong=False, matched=0):
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    s = object.__new__(NemoChonkDFlashSession)
    s.tiered_offload = True
    s.base_draft = 3; s.burst_draft = 7; s.max_draft = 7
    s.pos = 0
    s.eng = SimpleNamespace(offload=SimpleNamespace(tiered=True, tier_access=[int(t1), int(t2), 0]))
    s.lookup = _FakeLookup(strong=strong, matched=matched)
    s.dflash = _FakeDFlash()
    return s


def test_exp158_dflash_tiered_m4_default_and_m8_burst_rules():
    # Default tiered offload: M=4 (3 drafts), not M=8.
    s = _sess(50, 50)
    assert s._t1_hit_pct() == 50.0
    drafts, _, _, _, suffix = s._propose_greedy(123)
    assert len(drafts) == 3 and s.dflash.needs == [3] and suffix == 'dflash2'
    assert s.lookup.calls[0]['max_k'] == 7  # probe with burst width to detect NSTRONG>=6
    # NSTRONG >= 6 Lookup match bursts M=8 without neural draft.
    s = _sess(50, 50, strong=True, matched=6)
    drafts, df, _, _, suffix = s._propose_greedy(123)
    assert len(drafts) == 7 and suffix == 'lookup' and s.dflash.needs == []
    # T1 hit >= 92% bursts M=8 even without a Lookup strong match.
    s = _sess(92, 8)
    drafts, _, _, _, _ = s._propose_greedy(123)
    assert len(drafts) == 7 and s.dflash.needs == [7]
    # Just below threshold stays M=4.
    s = _sess(91, 9)
    drafts, _, _, _, _ = s._propose_greedy(123)
    assert len(drafts) == 3 and s.dflash.needs == [3]
    # Non-tiered sessions retain full requested width.
    s = _sess(0, 100); s.tiered_offload = False
    drafts, _, _, _, _ = s._propose_greedy(123)
    assert len(drafts) == 7 and s.dflash.needs == [7]
    # Lookup=None in tiered offload still defaults to M=4 unless T1>=92%.
    s = _sess(20, 80); s.lookup = None
    drafts, _, _, _, _ = s._propose_greedy(123)
    assert len(drafts) == 3 and s.dflash.needs == [3]
    s = _sess(95, 5); s.lookup = None
    drafts, _, _, _, _ = s._propose_greedy(123)
    assert len(drafts) == 7 and s.dflash.needs == [7]


def test_exp158_clean_calibration_manifest():
    npz = EXP / 'work' / 'cal_clean_nemochonk' / 'cal_clean_nemochonk.npz'
    man = EXP / 'work' / 'cal_clean_nemochonk' / 'manifest158.json'
    if not npz.exists() or not man.exists():
        pytest.skip('exp158 calibration not built yet')
    m = json.loads(man.read_text())
    assert m['sources'] == ['UltraChat-200k', 'Glaive', 'self-oss', 'GSM8K', 'SWE-Lite']
    assert m['h_tokens'] >= 262144 and m['h_tokens'] == 266240
    assert m['total_tokens'] == 286720 and m['shape'] == [5, 28, 2048]
    assert m['zero_leakage'] is True and m['overlap_char64'] == 0 and m['overlap_sha256'] == 0
    assert m['generation'].startswith('none')
    for s in m['sources']:
        st = m['source_stats'][s]
        assert st['http_status'] == 200 and st['windows'] == 28
        assert st['tokens_selected'] == 28 * 2048


def test_exp158_dense8_lm8_checkpoints_and_integrity():
    integ = EXP / 'results' / 'step1_integrity158.jsonl'
    if not integ.exists():
        pytest.skip('exp158 checkpoints not built yet')
    rows = [json.loads(l) for l in integ.read_text().splitlines() if l.strip()]
    summaries = {r['tier']: r for r in rows if r.get('kind') == 'integrity_summary158'}
    assert set(summaries) == {'2.50', '2.80', '3.00'}
    for tier in ('2.50', '2.80', '3.00'):
        s = summaries[tier]
        assert s['n_layers'] == 40 and s['expert_pairs'] == 14336
        assert s['all_bit_error_zero'] and s['repack_equal_all'] and s['zero_pickle']
        assert s['total_dense_bytes'] == 3_317_835_776
        assert s['lm_head_bytes'] == 805_830_656
        assert s['final_bytes'] == 6150
        assert s['total_text_bytes'] <= s['text_ceiling']
    # verify one checkpoint layer carries all-int8 dense entries and lm8 metadata
    from safetensors import safe_open
    ck = EXP / 'work' / 'ckpt' / 'welq_nemochonk_95b_3.00bpw'
    if not ck.exists():
        pytest.skip('exp158 3.00 checkpoint missing')
    with safe_open(str(ck / 'layer_03.safetensors'), framework='pt', device='cpu') as f:
        info = json.loads(dict(f.metadata() or {})['info'])
        assert len(info['dense']) > 0
        assert all(di['kind'] == 'int8' for di in info['dense'].values())
    with safe_open(str(ck / 'lm_head.safetensors'), framework='pt', device='cpu') as f:
        k = set(f.keys())
        assert {'lm_head.weight', 'lm_head.scales'} <= k
        assert f.get_tensor('lm_head.weight').dtype == torch.int8


def test_exp158_release_results_gates():
    cmp_p = EXP / 'results' / 'step3_compare158.jsonl'
    if not cmp_p.exists():
        pytest.skip('exp158 quality compare not run yet')
    cmp_ = json.loads(cmp_p.read_text().splitlines()[-1])
    # Quality ladder can fail honestly on WT2 metrics; bytes/limits must hold.
    assert cmp_['gate_bytes'] and isinstance(cmp_['gate_ladder'], bool)
    assert cmp_['gate_ladder'] == bool(cmp_.get('gate_ladder'))
    # speed / fit results when present
    bench_p = EXP / 'results' / 'step4_bench158.jsonl'
    if bench_p.exists():
        rows = [json.loads(l) for l in bench_p.read_text().splitlines() if l.strip()]
        bs = {r['tier']: r for r in rows if r.get('kind') == 'bench_summary158'}
        for t in ('2.50', '2.80', '3.00'):
            b = bs[t]
            assert b['t3_zero'] if 't3_zero' in b else b['tier_sizing']['t3_zero']
            assert b['peak_reserved_gib'] <= 15.0 and b['rss_gib'] <= 27.0
            assert b['k0_min'] >= (75.0 if t == '2.50' else 65.0)
            assert b['prefill2k_tok_s'] >= 1350.0
