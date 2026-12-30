"""exp162 checks: spec-session VRAM clamp defaults + calibration v2 leakage audit."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt162'


def test_exp162_spec_session_vram_defaults():
    from welq.engine.nemochonk_dflash_spec import (
        SPEC_SESSION_SAFETY_MB, install_spec_session_vram_defaults,
    )
    assert SPEC_SESSION_SAFETY_MB == 64
    env = {}
    install_spec_session_vram_defaults(env, 'lookup')
    assert env['WELQ_DYN_T1_BUDGET_GIB'] == '14.80'
    assert env['WELQ_DYN_T1_SAFETY_MB'] == '64'
    # Explicit user/benchmark settings must be preserved.
    env2 = {'WELQ_DYN_T1_BUDGET_GIB': '14.58', 'WELQ_DYN_T1_SAFETY_MB': '32'}
    install_spec_session_vram_defaults(env2, 'auto')
    assert env2 == {'WELQ_DYN_T1_BUDGET_GIB': '14.58', 'WELQ_DYN_T1_SAFETY_MB': '32'}
    # off mode does not force the clamp.
    env3 = {}
    install_spec_session_vram_defaults(env3, 'off')
    assert env3 == {}


def test_exp162_cal_v2_leakage_audit_when_present():
    p = EXP / 'results' / 'cal_leakage_audit162.json'
    if not p.exists():
        import pytest
        pytest.skip('exp162 calibration audit not built yet')
    a = json.loads(p.read_text())
    assert a['zero_leakage'] is True
    assert a['overlap_char64'] == 0 and a['overlap_sha256'] == 0
    assert a['total_tokens'] == 307200
    assert a['h_tokens'] >= 266240
    assert 0.82 <= a['chat_fraction'] <= 0.85
    assert 0.15 <= a['prose_fraction'] <= 0.18
    assert a['cal_val_chat_tokens'] == 1280
    assert a['cal_val_prose_tokens'] == 1280
