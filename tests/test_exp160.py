"""exp160 checks: Lookup M4->M8 confirmation/cooldown, fuzzy anchor, rolling M=1 guard."""
from __future__ import annotations
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt160'


class _FakeLookup:
    def __init__(self, matched, strength='strong', fuzzy=False):
        self.matched = int(matched)
        self.strength = strength
        self.fuzzy = bool(fuzzy)
        self.last_info = None
        self.calls = []
    def propose(self, pending, neural_draft=None, max_k=None, min_match=None):
        from welq.engine.lookup import LookupInfo
        self.calls.append(dict(pending=pending, max_k=max_k))
        if self.matched <= 0:
            self.last_info = None
            return None
        toks = list(range(11, 11 + min(7, int(max_k or 3))))
        self.last_info = dict(n=self.matched, strength=self.strength,
                              fused='lookup', k=int(max_k or 3), tokens=toks,
                              **({'fuzzy': True} if self.fuzzy else {}))
        return LookupInfo(tokens=toks, matched=self.matched, strength=self.strength,
                          fused='lookup', width=len(toks))


def _sess(matched=6, t1=50, t2=50, confirm=True, confirmed=False, cooldown=0):
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    s = object.__new__(NemoChonkDFlashSession)
    s.tiered_offload = True
    s.base_draft = 1
    s.burst_draft = 7
    s.max_draft = 7
    s.pos = 0
    s.dflash = object()
    s.eng = SimpleNamespace(offload=SimpleNamespace(tiered=True, tier_access=[t1, t2, 0]),
                            _dflash_taps_ring=None, capture_dflash_taps=False)
    s.lookup = _FakeLookup(matched)
    s._lookup_confirm = confirm
    s._lookup_confirmed = confirmed
    s._m8_cooldown_left = cooldown
    s._m8_cooldown_steps = 8
    s._fuzzy_min_anchor = 6
    return s


def test_exp160_lookup_m4_m8_confirmation_and_cooldown():
    # >=6 exact suffix anchor is a confirmed hit -> M8 burst.
    s = _sess(matched=6, confirm=True, confirmed=False)
    li, width, strong, t1, m = s._lookup_probe(123)
    assert li is not None and strong and width == 7 and not t1
    # Shorter 3-5 anchor stays on the M4 confirmation rung.
    s = _sess(matched=4, confirm=True, confirmed=True)
    li, width, strong, _, _ = s._lookup_probe(123)
    assert li is not None and strong and width == 3
    # Cooldown suppresses M8 even for a strong >=6 match.
    s = _sess(matched=6, confirm=True, confirmed=True, cooldown=3)
    _, width, _, _, _ = s._lookup_probe(123)
    assert width == 3
    # T1-hit burst still immediate (legacy contract tested by exp158).
    s = _sess(matched=0, t1=92, t2=8)
    _, width, _, t1, _ = s._lookup_probe(123)
    assert t1 and width == 7


def test_exp160_fuzzy_anchor_and_cap():
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    s = _sess(matched=0)
    s.dflash = None
    s._lookup_heavy = True
    s._fallback_active = True
    s._lookup_confirm = True
    s._lookup_confirmed = False
    # Fake lookup has no exact match but exposes _seq/matcher for fuzzy path.
    class _Matcher:
        def __init__(self, toks, n): self.toks, self.n = toks, n
        def query_raw(self, seq, k): return list(self.toks), int(self.n)
    s.lookup = SimpleNamespace(propose=lambda *a, **k: None, last_info=None,
                               _seq=[1, 2, 3], matcher=_Matcher(list(range(20)), 4),
                               nstrong_min=3, medium_min=3)
    # Anchor 4 < 6 -> no fuzzy match at all.
    li, width, strong, _, _ = s._lookup_probe(123)
    assert li is None and width == 1
    # Anchor >= 6 -> fuzzy M4 draft, never immediate M8.
    s.lookup.matcher = _Matcher(list(range(20)), 6)
    li, width, strong, _, _ = s._lookup_probe(123)
    assert li is not None and strong and width == 3
    # Without the confirm gate, a non-tiered/fuzzy legacy path is not forced M8 here.


def test_exp160_rolling_m1_guard_and_unload(monkeypatch):
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    monkeypatch.setenv('WELQ_DFLASH_KEEP_RESIDENT', '0')
    s = object.__new__(NemoChonkDFlashSession)
    s.pos = 64
    s.dflash = object()
    s._dflash_disabled = False
    s._ingest_pending = None
    s._probation_left = 0
    s._lookup_heavy = False
    s._lookup_confirm = True
    s._m8_cooldown_steps = 8
    s._m8_cooldown_left = 0
    s._lookup_confirmed = False
    s._force_m1_env = False
    s._breakeven_enabled = True
    s._breakeven_win = 4
    s._breakeven_margin = 1.0
    s._dflash_hist = []
    s._m1_step_hist = []
    s._m1_step_ms = None
    s._fallback_active = False
    s._m1_calib_done = False
    dropped = []
    expanded = []
    s.eng = SimpleNamespace(
        capture_dflash_taps=False, _dflash_taps_ring=None,
        _drop_dynamic_t1=lambda: dropped.append(1),
        _maybe_expand_t1_short=lambda pos: expanded.append(pos))
    # First non-strong round calibrates M=1 and measures step_ms.
    assert s._should_force_m1(False, False) is True
    s._update_guard(dict(verify_ms=18.0, draft_ms=0.0, step_ms=20.0), 'target_m1', 0, 0, 1)
    assert s._m1_calib_done and abs(s._m1_step_ms - 20.0) < 1e-9
    assert s._should_force_m1(False, False) is False
    # Four net-negative DFlash M2 rounds (tau 1 vs breakeven 15/20=0.75 -> no wait,
    # use verify 18ms -> threshold 0.9*... make tau below threshold with verify 20ms).
    for _ in range(4):
        rec = dict(verify_ms=20.0, draft_ms=1.0, step_ms=24.0)
        s._update_guard(rec, 'dflash2', 0, 1, 1)
    # verify/m1 = 1.0, margin 1.0, tau 1 == threshold -> not strictly below.
    assert s._fallback_active is False
    for _ in range(4):
        rec = dict(verify_ms=18.0, draft_ms=1.0, step_ms=22.0)
        s._update_guard(rec, 'dflash2', 0, 1, 1)
    # Rolling window now tau 1 < 18/20 = 0.9? no: 1 > 0.9. Increase margin test separately.
    s._breakeven_margin = 2.0
    s._dflash_hist = []
    for _ in range(4):
        rec = dict(verify_ms=18.0, draft_ms=1.0, step_ms=22.0)
        s._update_guard(rec, 'dflash2', 0, 1, 1)
    assert s._fallback_active is True
    assert s.dflash is None and s._dflash_disabled
    assert s._should_force_m1(False, False) is True
    assert dropped and expanded
    # Expected regression: strong Lookup still bypasses M=1 fallback.
    assert s._should_force_m1(True, False) is False


def test_exp160_results_gates_when_present():
    p = EXP / 'results' / 'step4_dflash160.jsonl'
    if not p.exists():
        pytest.skip('exp160 DFlash run not available')
    import json
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    par = {r['tier']: r for r in rows if r.get('kind') == 'dflash_parity_summary160'}
    for tier in ('2.50', '2.80', '3.00'):
        assert par[tier]['matches'] == 128 and par[tier]['total'] == 128
