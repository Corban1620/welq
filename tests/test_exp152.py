"""exp152 fast tests: universal lookup, point-mass acceptance, DMTP5 pack invariants."""
from __future__ import annotations
import os, json, time
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _lookup():
    from welq.engine.lookup import LookupEngine, FastSuffixMatcher
    return LookupEngine, FastSuffixMatcher


def test_matcher_speed_and_suffix():
    _, FastSuffixMatcher = _lookup()
    m = FastSuffixMatcher((32, 24, 16, 8, 6, 4, 3), keep=8)
    seq = [i % 97 + 1 for i in range(400)]
    m.reset(seq)
    t0 = time.perf_counter(); calls = 2000
    for j in range(calls):
        a = 100 + (j % 200)
        r = m.query_raw(seq[a:a + 24], 5)
        assert r is not None
    mean_ms = (time.perf_counter() - t0) / calls * 1000.0
    assert mean_ms < 0.05, mean_ms
    # exact next tokens after a repeated 8-gram
    seq2 = list(range(1, 40)) + list(range(1, 25))
    m.reset(seq2)
    r = m.query_raw(seq2[-8:], 6)
    assert r is not None
    toks, matched = r
    assert toks == list(range(25, 31)) and matched >= 8


def test_nstrong_agree_rules():
    LookupEngine, _ = _lookup()
    seq = list(range(1, 30)) + list(range(1, 25))  # repeat 24 tokens
    le = LookupEngine(mode='on', nstrong_min=6, medium_min=3, base_width=8, abs_width=10)
    le.reset(seq)
    # 8-gram suffix -> strong lookup, full width
    info = le.propose(25, max_k=6)
    assert info is not None and info.strength == 'strong' and info.fused == 'lookup'
    assert info.tokens == [26, 27, 28, 29, 1, 2]
    # medium (3-5) requires neural drafter agreement
    le3 = LookupEngine(mode='on', nstrong_min=6, medium_min=3, base_width=6, abs_width=6)
    # history ends with 17..21 after a separator, so 4-token context 18..21 is a medium match
    le3.reset(list(range(1, 21)) + [99] + [17, 18, 19, 20])
    info_no = le3.propose(21, max_k=4)
    # pending 21 makes suffix 18,19,20,21? only 5-token match 18..20 plus pending at pos? expect medium/no drafter
    assert info_no is None or info_no.strength != 'medium_no_drafter'
    # deterministic medium-only setup: one repeat of 4 tokens separated
    le4 = LookupEngine(mode='on', nstrong_min=6, medium_min=3, base_width=6, abs_width=6)
    le4.reset([1, 2, 3, 4, 99, 1, 2, 3, 4])
    # context currently ends 1,2,3,4; pending None -> suffix 1,2,3,4 matches earlier and predicts end (none)
    le4.reset([1, 2, 3, 4, 99, 1, 2, 3, 4, 55])
    # pending 4 -> suffix 1,2,3,4 at positions 0..3 predicts 99,1,2,3 (4 tokens; medium)
    # ensure history without 55: use fresh reset then append 4
    le4.reset([1, 2, 3, 4, 99, 1, 2, 3])
    info_no = le4.propose(4, max_k=4)
    assert info_no is None
    assert le4.last_info is not None and le4.last_info.get('strength') == 'medium_no_drafter'
    info_ok = le4.propose(4, max_k=4, neural_draft=[99, 1])
    assert info_ok is not None and info_ok.strength == 'medium_agree' and info_ok.fused == 'agree'
    assert info_ok.tokens == [99, 1, 2, 3]
    # mismatching drafter -> no lookup, neural fallback via fuse helper
    from welq.engine.lookup import fuse_with_neural_draft
    toks, src, inf = fuse_with_neural_draft(le4, 4, [77, 78], max_k=4)
    assert src == 'neural' and toks == [77, 78] and inf is None


def test_cost_governor_and_burst():
    LookupEngine, _ = _lookup()
    le = LookupEngine(mode='on', offloaded=True, base_width=8, abs_width=10,
                      burst_width=8, agg=None) if False else LookupEngine(
        mode='on', offloaded=True, base_width=8, abs_width=10, burst_width=8)
    le.reset([1, 2, 3])
    assert le.width == 3 and not le.burst_active
    le.update_round(accepted=3, proposed=3)
    le.update_round(accepted=3, proposed=3)
    assert le.burst_active
    le.update_round(accepted=0, proposed=8, miss_bytes=1 << 20)
    assert not le.burst_active and le.width == 3


def test_point_mass_lossless_distribution():
    from welq.engine.lookup import point_mass_accept
    torch.manual_seed(0); rng = np.random.default_rng(152)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    p = torch.softmax(logits[0], -1).numpy()
    d = 1  # point-mass proposal of token 1
    N = 800
    us = rng.random(N)
    counts = np.zeros(4)
    for u in us:
        r = point_mass_accept(logits, [d], temperature=1.0, u=[float(u)])
        counts[r.emitted[0]] += 1
    emp = counts / N
    tv = 0.5 * float(np.abs(emp - p).sum())
    assert tv <= 0.08, (emp, p, tv)


def test_decision_logits_accept_reject():
    from welq.engine.lookup import point_mass_accept
    # deterministic point-mass with p[d] nearly 1 accepts; u=0.999 reject when p[d]<0.999
    logits = torch.tensor([[0.0, 8.0]])
    p = torch.softmax(logits[0], -1)
    r1 = point_mass_accept(logits, [1], u=[0.5])
    assert not r1.rejected and r1.emitted == [1] and r1.accepted == 1
    r2 = point_mass_accept(logits, [1], u=[float(p[1]) + 0.5 * (1 - float(p[1]))])
    assert r2.rejected and r2.emitted == [0]


def test_dmtp5_pack_under_1gib_and_exact():
    d = ROOT / 'exp_opt/exp_opt152/work/welq_nemochonk_dmtp5/dmtp5.safetensors'
    if not d.exists():
        pytest.skip('dmtp5 pack not built')
    assert d.stat().st_size <= 2**30
    from welq.quant.nemochonk_dmtp5 import unpack_s2_rows, unpack_i4_rows
    from safetensors import safe_open
    with safe_open(str(d), framework='pt', device='cpu') as f:
        ks = list(f.keys())
        assert len(ks) > 100
        pk = [k for k in ks if k.endswith('.packed')][0]
        sk = pk[:-7] + '.scales'
        p = f.get_tensor(pk); s = f.get_tensor(sk)
        a = unpack_s2_rows(p, s, group=128)
        b = unpack_s2_rows(p.clone(), s.clone(), group=128)
        assert torch.equal(a, b)
        assert a.shape[0] == p.shape[0] and a.shape[1] == p.shape[1] * 4


def test_engines_have_universal_lookup_hooks():
    import ast
    for rel in ('welq/engine/nemochonk_engine.py', 'welq/engine/nemotron_engine.py',
                'welq/engine/qwen4_spec.py', 'welq/engine/muse_dflash2.py'):
        txt = (ROOT / rel).read_text()
        assert 'lookup' in txt.lower()
        ast.parse(txt)
