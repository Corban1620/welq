"""exp166 fast checks: unified welq.spec lookup/policy, adapters, zero-pickle CLI/source."""
from __future__ import annotations
import ast, json, os
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt166'
RES = EXP / 'results'


def rows(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def test_exp166_shared_modules_and_adapters_wired():
    for rel in ('welq/spec/__init__.py', 'welq/spec/lookup.py', 'welq/spec/policy.py'):
        assert (ROOT / rel).exists(), rel
    shim = (ROOT / 'welq/engine/lookup.py').read_text()
    assert 'welq.spec.lookup' in shim
    ms = (ROOT / 'welq/engine/muse_spec.py').read_text()
    assert 'welq.spec.policy' in ms and 'MUSE_POLICY' in ms
    nd = (ROOT / 'welq/engine/nemochonk_dflash_spec.py').read_text()
    assert 'welq.spec.policy' in nd and 'welq.spec.lookup' in nd
    assert 'LookupGuard' in nd
    md = (ROOT / 'welq/engine/muse_dflash2.py').read_text()
    assert 'welq.spec.policy' in md and 'LookupGuard' in md and 'MUSE_POLICY' in md
    ns = (ROOT / 'welq/engine/nemotron_spec.py').read_text()
    assert 'CASCADE3_POLICY' in ns and 'welq.spec.lookup' in ns
    nc = (ROOT / 'welq/engine/nemotron_cli.py').read_text()
    assert '--spec-mode' in nc and 'NemotronLookupSession' in nc and 'spec_health_fields' in nc
    for rel in ('welq/engine/nemochonk_server.py', 'welq/engine/muse_server.py',
                'welq/engine/nemotron_cli.py'):
        txt = (ROOT / rel).read_text()
        for field in ('family', 'version', 'requested_spec_mode', 'resolved_spec_mode',
                      'raw_post_dflash_headroom_gib', 'lookup_enabled', 'dflash_loaded',
                      'lookup_stats'):
            assert field in txt, (rel, field)


def test_exp166_zero_torch_load_and_no_forbidden_runtime_imports():
    forbidden_calls = []
    forbidden_imports = []
    xseg = []
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            txt = p.read_text(errors='ignore')
            tree = ast.parse(txt)
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    f = n.func
                    if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                            and f.value.id == 'torch' and f.attr == 'load'):
                        forbidden_calls.append(f'{p.relative_to(ROOT)}:{n.lineno}')
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mods = [n.module]
                for m in mods:
                    if 'exp_' + 'opt' in m:
                        forbidden_imports.append(f'{p.relative_to(ROOT)}:{m}')
            if base.name == 'welq' and 'expandable' + '_segments' in txt:
                xseg.append(str(p.relative_to(ROOT)))
    assert not forbidden_calls, forbidden_calls
    assert not forbidden_imports, forbidden_imports
    assert not xseg, xseg
    cli = (ROOT / 'welq/cli.py').read_text()
    for m in ("'auto'", "'dflash'", "'lookup'", "'off'"):
        assert m in cli
    # no stale superseded checkpoint paths in production/CLI/docs
    for p in [ROOT / 'welq/cli.py', ROOT / 'welq/server.py', ROOT / 'README.md']:
        txt = p.read_text()
        for stale in ('exp158/work/ckpt', 'exp159/work/ckpt', 'exp164/work/ckpt'):
            assert stale not in txt, (p, stale)


def test_exp166_policy_resolution_all_families(monkeypatch):
    import torch
    from welq.spec.policy import (SPEC_MODES, normalize_spec_mode, project_post_dflash_headroom_gib,
                                  resolve_spec_mode, install_spec_runtime_defaults,
                                  install_spec_session_vram_defaults, spec_telemetry,
                                  spec_health_fields, NEMOCHONK_POLICY, MUSE_POLICY,
                                  CASCADE3_POLICY)
    assert SPEC_MODES == ('auto', 'dflash', 'lookup', 'off')
    for pol in (NEMOCHONK_POLICY, MUSE_POLICY, CASCADE3_POLICY):
        assert normalize_spec_mode('dflash2', pol) == 'dflash'
        assert normalize_spec_mode('dmtp', pol) == 'dflash'
        assert normalize_spec_mode('none', pol) == 'off'
        assert normalize_spec_mode(None, pol) == 'off'
        with pytest.raises(ValueError):
            normalize_spec_mode('bogus', pol)
    # NemoChonk exact raw formula (budget - reserved - safety - footprint)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: int(13.0 * 2**30))
    monkeypatch.setenv('WELQ_DYN_T1_BUDGET_GIB', '14.80')
    monkeypatch.setenv('WELQ_DYN_T1_SAFETY_MB', '64')
    monkeypatch.delenv('WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB', raising=False)
    eng = SimpleNamespace(_dyn_t1_bytes=0, wcfg={})
    raw = project_post_dflash_headroom_gib(eng, NEMOCHONK_POLICY)
    assert abs(raw - (14.80 - 13.0 - 64 / 1024.0 - 0.95)) < 1e-9
    monkeypatch.setenv('WELQ_DYN_T1_SAFETY_MB', '64')
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: int(14.0 * 2**30))
    eng2 = SimpleNamespace(_dyn_t1_bytes=int(1.0 * 2**30), wcfg={})
    assert abs(project_post_dflash_headroom_gib(eng2, NEMOCHONK_POLICY) - raw) < 1e-9
    f = lambda: None
    assert resolve_spec_mode(eng, 'auto', dflash_factory=f, projected=0.999,
                             policy=NEMOCHONK_POLICY) == 'lookup'
    assert resolve_spec_mode(eng, 'auto', dflash_factory=f, projected=1.0,
                             policy=NEMOCHONK_POLICY) == 'dflash'
    # Muse raw formula default 14.80 - 8.8 - 0.0625 - 2.30 = 3.6375 -> auto dflash
    class Dummy:
        def vram_gib(self):
            return dict(reserved=8.8)
    d = Dummy()
    monkeypatch.delenv('WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB', raising=False)
    monkeypatch.delenv('WELQ_MUSE_DYN_T1_BUDGET_GIB', raising=False)
    monkeypatch.delenv('WELQ_MUSE_SPEC_SAFETY_GIB', raising=False)
    monkeypatch.delenv('WELQ_MUSE_DFLASH_FOOTPRINT_GIB', raising=False)
    mraw = project_post_dflash_headroom_gib(d, MUSE_POLICY)
    assert abs(mraw - 3.6375) < 1e-6, mraw
    assert resolve_spec_mode(d, 'auto', dflash_factory=f, projected=mraw,
                             policy=MUSE_POLICY) == 'dflash'
    assert resolve_spec_mode(d, 'auto', dflash_factory=f, projected=0.5,
                             policy=MUSE_POLICY) == 'lookup'
    assert resolve_spec_mode(d, 'dflash2', dflash_factory=f, policy=MUSE_POLICY) == 'dflash'
    # Cascade-3 has no DFlash drafter: auto/dflash resolve lookup; off stays off
    assert resolve_spec_mode(d, 'auto', dflash_factory=None, projected=4.0,
                             policy=CASCADE3_POLICY) == 'lookup'
    assert resolve_spec_mode(d, 'dflash', dflash_factory=None, policy=CASCADE3_POLICY) == 'lookup'
    assert resolve_spec_mode(d, 'lookup', policy=CASCADE3_POLICY) == 'lookup'
    assert resolve_spec_mode(d, 'off', policy=CASCADE3_POLICY) == 'off'
    # NemoChonk runtime defaults contract (exp163)
    env = {}
    install_spec_runtime_defaults(env, 'auto', NEMOCHONK_POLICY)
    assert env['WELQ_TIER_RUNTIME_RESERVE_GIB'] == '6.60'
    assert env['WELQ_DYN_T1_BUDGET_GIB'] == '14.80'
    assert env['WELQ_DYN_T1_SAFETY_MB'] == '64'
    env2 = {'WELQ_TIER_RUNTIME_RESERVE_GIB': '7.30'}
    install_spec_runtime_defaults(env2, 'lookup', NEMOCHONK_POLICY)
    assert env2['WELQ_TIER_RUNTIME_RESERVE_GIB'] == '7.30' and env2['WELQ_DYN_T1_BUDGET_GIB'] == '14.80'
    env3 = {}
    install_spec_runtime_defaults(env3, 'off', NEMOCHONK_POLICY)
    assert env3 == {}
    env4 = {}
    install_spec_session_vram_defaults(env4, 'lookup', MUSE_POLICY)
    assert env4['WELQ_MUSE_DYN_T1_BUDGET_GIB'] == '14.80'
    # uniform telemetry/health schema
    tel = spec_telemetry(requested_spec_mode='auto', resolved_spec_mode='dflash',
                         raw_post_dflash_headroom_gib=3.6133, lookup_enabled=True,
                         dflash_loaded=True, lookup_stats={'rounds': 0})
    for k in ('requested_spec_mode', 'resolved_spec_mode', 'raw_post_dflash_headroom_gib',
              'lookup_enabled', 'dflash_loaded', 'lookup_stats'):
        assert k in tel
    h = spec_health_fields(family='nemochonk', version='1.0.0',
                           requested_spec_mode='auto', resolved_spec_mode='lookup',
                           raw_post_dflash_headroom_gib=0.9, lookup_enabled=True,
                           dflash_loaded=False, lookup_stats=None)
    for k in ('family', 'version', 'requested_spec_mode', 'resolved_spec_mode',
              'raw_post_dflash_headroom_gib', 'lookup_enabled', 'dflash_loaded', 'lookup_stats'):
        assert k in h


def test_exp166_lookup_guard_ladder_fuzzy_cooldown_efficiency_breakeven():
    from welq.spec.lookup import LookupGuard, LookupLadderConfig, BreakEvenGuard
    from welq.spec.policy import SPEC_MODES
    cfg = LookupLadderConfig(strong_min=6, short_cap=3, fuzzy_min_anchor=6,
                             fuzzy_cap=3, confirm=True, cooldown_steps=2,
                             fail_suppress=2, efficiency_window=3, min_eff_ratio=0.95,
                             break_even_win=4, break_even_margin=1.05)
    g = LookupGuard(cfg)
    # ladder widths: exact strong6 bursts, cold suppresses, fuzzy capped until confirmed
    assert g.choose_width(6, strong6=True, base_draft=3, burst_draft=7, tiered=True) == 7
    g.m8_cooldown_left = 1
    assert g.choose_width(6, strong6=True, base_draft=3, burst_draft=7, tiered=True) == 3
    g.m8_cooldown_left = 0
    assert g.choose_width(6, strong6=True, strong_small=True, fuzzy=True, confirmed=False,
                          base_draft=3, burst_draft=7, tiered=True) == 3
    assert g.choose_width(6, strong6=True, strong_small=True, fuzzy=True, confirmed=True,
                          base_draft=3, burst_draft=7, tiered=True) == 7
    assert g.choose_width(3, strong_small=True, base_draft=3, burst_draft=7, tiered=True) == 3
    assert g.choose_width(3, strong_small=True, base_draft=3, burst_draft=7, tiered=False) == 7
    # fuzzy fallback: exact anchor before pending, skip substituted token, cap max_k
    class M:
        def __init__(self, ret): self.ret = ret
        def query_raw(self, seq, k): return self.ret
    class L:
        def __init__(self, ret): self._seq = [1, 2]; self.matcher = M(ret); self.last_info = None
    lk = L(([99, 11, 12, 13, 14, 15], 8))
    li, info = g.fuzzy_probe(lk, 5, 4)
    assert li is not None and li.tokens == [11, 12, 13, 14] and info['fuzzy'] is True
    lk.short = L(([99, 11, 12], 4))
    assert g.fuzzy_probe(lk.short, 5, 4)[0] is None
    # confirmation sold by full hit; rejection of drafted>=7 acc<=1 arms cooldown
    ev = g.update_round('lookup', 7, 7, emitted=8, step_ms=10.0, m1_step_ms=None,
                        fail_suppress=0, efficiency_window=0)
    assert g.confirmed and ev['confirm_lost'] is False
    ev = g.update_round('lookup', 1, 7, emitted=2, step_ms=10.0, m1_step_ms=None,
                        fail_suppress=0, efficiency_window=0)
    assert ev['confirm_lost'] and g.m8_cooldown_left == 2 and not g.confirmed
    # fail suppression after 2 zero-accept short drafts
    ev = g.update_round('lookup', 0, 3, emitted=1, step_ms=10.0, m1_step_ms=None)
    assert g.fail_streak == 1 and g.lookup_cooldown_left == 0
    ev = g.update_round('lookup', 0, 3, emitted=1, step_ms=10.0, m1_step_ms=None)
    assert ev['fail_triggered'] and g.lookup_cooldown_left == 2 and g.fail_streak == 0
    # efficiency guard: 3 rounds below 95% of M1 throughput arms cooldown
    g2 = LookupGuard(cfg)
    for _ in range(3):
        ev = g2.update_round('lookup', 2, 3, emitted=2, step_ms=60.0, m1_step_ms=24.0,
                             fail_suppress=0, efficiency_window=3)
    assert ev['efficiency_triggered'] and g2.lookup_cooldown_left >= 12
    # rolling break-even guard triggers only when mean step > mean emit * m1 * margin
    gb = LookupGuard(cfg)
    assert not gb.break_even_update(60.0, 2, 24.0)
    assert not gb.break_even_update(60.0, 2, 24.0)
    assert not gb.break_even_update(60.0, 2, 24.0)
    assert gb.break_even_update(60.0, 2, 24.0)  # 60 > 2*24*1.05=50.4
    be = BreakEvenGuard(win=4, margin=1.05)
    for _ in range(3):
        assert not be.record(30.0, 1, 24.0)
    assert be.record(30.0, 1, 24.0)
    assert be.reset() is None and be.hist == []


def test_exp166_cascade_session_adapter_cpu():
    from welq.engine.nemotron_spec import NemotronLookupSession
    class FakeEng:
        def __init__(self):
            self.pos = 0; self.last = 0; self.steps = []
        def vram_gib(self): return dict(reserved=9.0)
        def reset_state(self): self.pos = 0
        def prefill(self, ids, use_graph=True): self.pos = len(ids); self.last = 7; return 7
        def step(self, tid, use_graph=True): self.steps.append(int(tid)); self.pos += 1; self.last = 8; return None
        def get_argmax(self): return self.last
    eng = FakeEng()
    s = NemotronLookupSession(eng, spec_mode='auto')
    assert s.requested_spec_mode == 'auto' and s.resolved_spec_mode == 'lookup'
    assert s.lookup is not None and s.dflash_loaded is False
    tel = s.telemetry()
    for k in ('requested_spec_mode', 'resolved_spec_mode', 'raw_post_dflash_headroom_gib',
              'lookup_enabled', 'dflash_loaded', 'lookup_stats'):
        assert k in tel
    hf = s.health_fields()
    assert hf['family'] == 'nemotron_h' and hf['version'] == '1.0.0'
    assert s.prefill([1, 2, 3]) == 7 and s.pos == 3
    em, rec = s.step_greedy()
    assert em and rec['suffix_source'] == 'k0'
    sop = NemotronLookupSession(FakeEng(), spec_mode='off')
    assert sop.resolved_spec_mode == 'off' and sop.lookup is None


def test_exp166_evidence_if_present():
    mp = RES / 'v1_0_manifest.json'
    if mp.exists():
        man = json.loads(mp.read_text())
        assert man.get('checks', {}).get('all_checksums_ok') is True
    gp = RES / 'gates166.json'
    if gp.exists():
        g = json.loads(gp.read_text())
        assert g.get('pass_all') is True
        assert all(g.get('checks', {}).values())
