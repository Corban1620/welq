"""exp163 checks: raw post-DFlash headroom auto policy + v1.0 CLI packaging."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt163'
CKPT250 = ROOT / 'exp_opt' / 'exp_opt162' / 'work' / 'ckpt' / 'welq_nemochonk_95b_2.50bpw'


def test_exp163_raw_headroom_projection_and_routing(monkeypatch):
    import torch
    import welq.engine.nemochonk_dflash_spec as D
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: int(13.0 * 2**30))
    monkeypatch.setenv('WELQ_DYN_T1_BUDGET_GIB', '14.80')
    monkeypatch.setenv('WELQ_DYN_T1_SAFETY_MB', '64')
    monkeypatch.delenv('WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB', raising=False)
    eng_a = SimpleNamespace(_dyn_t1_bytes=0,
                            wcfg={'layer_rate_counts': {'0': {'w1': {'2.0': 100}}}})
    eng_b = SimpleNamespace(_dyn_t1_bytes=0,
                            wcfg={'layer_rate_counts': {'0': {'w1': {'4.0': 100}}}})
    expected = 14.80 - 13.0 - 64 / 1024.0 - 0.95
    raw_a = D.project_post_dflash_dyn_t1_gib(eng_a)
    raw_b = D.project_post_dflash_dyn_t1_gib(eng_b)
    assert abs(raw_a - expected) < 1e-9
    # raw policy must not scale by checkpoint bitrate/metadata
    assert abs(raw_a - raw_b) < 1e-12
    assert abs(D.raw_post_dflash_headroom_gib(eng_a) - raw_a) < 1e-12
    # previous prompt dynamic T1 slab is excluded from current reservation
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: int(14.0 * 2**30))
    eng_c = SimpleNamespace(_dyn_t1_bytes=int(1.0 * 2**30), wcfg={})
    assert abs(D.project_post_dflash_dyn_t1_gib(eng_c) - expected) < 1e-9
    # routing threshold (default 1.0 GiB): strictly <1.0 -> lookup, >=1.0 -> dflash
    dummy = SimpleNamespace()
    factory = lambda: None
    assert D.resolve_spec_mode(dummy, 'auto', dflash_factory=factory, projected=0.999) == 'lookup'
    assert D.resolve_spec_mode(dummy, 'auto', dflash_factory=factory, projected=1.0) == 'dflash'
    # explicit environment threshold override
    monkeypatch.setenv('WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB', '0.5')
    assert D.resolve_spec_mode(dummy, 'auto', dflash_factory=factory, projected=0.6) == 'dflash'
    assert D.resolve_spec_mode(dummy, 'auto', dflash_factory=factory, projected=0.49) == 'lookup'
    # explicit modes bypass routing
    for mode in ('lookup', 'dflash', 'off'):
        assert D.resolve_spec_mode(dummy, mode, dflash_factory=factory, projected=0.0) == mode
    try:
        D.resolve_spec_mode(dummy, 'bogus', dflash_factory=factory)
        raise AssertionError('expected ValueError')
    except ValueError:
        pass


def test_exp163_spec_runtime_defaults(monkeypatch):
    import os
    import welq.engine.nemochonk_dflash_spec as D
    for k in ('WELQ_TIER_RUNTIME_RESERVE_GIB', 'WELQ_DYN_T1_BUDGET_GIB',
              'WELQ_DYN_T1_SAFETY_MB', 'WELQ_PF_RECENCY_MAX', 'WELQ_DFLASH_RESERVE'):
        monkeypatch.delenv(k, raising=False)
    env = {}
    D.install_spec_runtime_defaults(env, 'auto')
    assert env['WELQ_TIER_RUNTIME_RESERVE_GIB'] == '6.60'
    assert env['WELQ_DYN_T1_BUDGET_GIB'] == '14.80'
    assert env['WELQ_DYN_T1_SAFETY_MB'] == '64'
    # explicit values win
    env2 = {'WELQ_TIER_RUNTIME_RESERVE_GIB': '7.30'}
    D.install_spec_runtime_defaults(env2, 'lookup')
    assert env2['WELQ_TIER_RUNTIME_RESERVE_GIB'] == '7.30'
    assert env2['WELQ_DYN_T1_BUDGET_GIB'] == '14.80'
    # off mode untouched
    env3 = {}
    D.install_spec_runtime_defaults(env3, 'off')
    assert env3 == {}


def test_exp163_runtime_telemetry_banner():
    from welq.engine.nemochonk_cli import runtime_info, format_runtime_banner
    class Sess:
        def spec_telemetry(self):
            return dict(requested_spec_mode='auto', resolved_spec_mode='lookup',
                        raw_post_dflash_headroom_gib=0.8991, lookup_enabled=True,
                        dflash_loaded=False)
    eng = SimpleNamespace(ckpt=Path('/tmp/example'), wcfg=dict(
        tier='2.50', total_text_bytes=123, total_text_ceiling=130, total_text_slack=7,
        buckets={'embed_tokens': 1}), _tier_placement=None, _tier_ctx=None)
    info = runtime_info(eng, Sess(), 'auto')
    assert info['requested_spec_mode'] == 'auto'
    assert info['resolved_spec_mode'] == 'lookup'
    assert abs(info['raw_post_dflash_headroom_gib'] - 0.8991) < 1e-12
    assert info['lookup_enabled'] is True and info['dflash_loaded'] is False
    banner = format_runtime_banner(info)
    for token in ('tier=2.50', 'text_bytes=123', 'spec_mode=auto->lookup',
                  'raw_post_dflash_headroom_gib=0.8991', 'T1/T2/T3='):
        assert token in banner


def test_exp163_cli_info_and_version(tmp_path, capsys):
    import welq
    from welq.cli import main as cli_main
    assert welq.__version__ == '1.0.0'
    assert cli_main(['--version']) == 0
    assert 'welq 1.0.0' in capsys.readouterr().out
    d = tmp_path / 'ckpt'
    d.mkdir()
    (d / 'welq_config.json').write_text(json.dumps({
        'model_family': 'nemochonk', 'format': 'nemochonk_layer146', 'tier': '2.50',
        'n_layers': 40, 'total_text_bytes': 31002134974,
        'total_text_ceiling': 31002202991, 'total_text_slack': 68017,
        'buckets': {'embed_tokens': 1610612736},
        'layer_rate_counts': {'0': {'w1': {'2.0': 2}, 'w2': {'2.5': 1}}},
        'recipe': {'allowed_expert_rates': [2.0, 2.5, 3.0], 'cal': 'unit-test'}}))
    (d / 'SHA256SUMS').write_text('0' * 64 + '  welq_config.json\n')
    (d / 'x.safetensors').write_bytes(b'abc')
    assert cli_main(['info', str(d), '--json']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['tier'] == '2.50' and out['text_bytes'] == 31002134974
    assert out['sha256sums_entries'] == 1
    assert out['expert_rate_counts'] == {'2.0': 2, '2.5': 1}
    assert 'welq_config.json' in out['metadata_sha256']


def test_exp163_parity_results_when_present():
    p = EXP / 'results' / 'step1_parity163.jsonl'
    if not p.exists():
        import pytest
        pytest.skip('exp163 parity results not available')
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    sums = {r['tier']: r for r in rows if r.get('kind') == 'parity_summary163'}
    if not sums:
        import pytest
        pytest.skip('exp163 parity results incomplete')
    for t, s in sums.items():
        assert s['pass_'] and s['graph_eager_maxdiff'] == 0.0
        assert s['matches'] == 384 and s['total'] == 384
        assert s['auto_resolved'] == 'lookup' and s['auto_raw_headroom_gib'] < 1.0
