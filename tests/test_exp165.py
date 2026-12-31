"""exp165 fast checks: raw-headroom spec_mode, Muse T=1 guard, M=16 staged verify, exact rejection."""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'exp_opt' / 'exp_opt165' / 'results'


def rows(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def test_exp165_source_symbols_and_guardrails():
    spec = (ROOT / 'welq/engine/muse_spec.py').read_text()
    for sym in ('SPEC_MODES', 'normalize_spec_mode', 'project_post_dflash_headroom_gib',
                'resolve_spec_mode', 'SPEC_AUTO_LOOKUP_HEADROOM_GIB'):
        assert sym in spec, sym
    df = (ROOT / 'welq/engine/muse_dflash2.py').read_text()
    for sym in ('_lookup_probe', '_verify_staged', '_verify_logits', '_run_target_m1',
                '_update_guard', '_update_lookup_state', 'calibrate_m1', 'ensure_m1_calibrated',
                'spec_mode_requested', 'resolved_spec_mode', '_breakeven_enabled',
                '_breakeven_margin', '_m8_cooldown_left', '_lookup_confirmed',
                'capture_mr_graphs((2, 4, 8, 16)', 'assert 1 <= self.max_draft <= 15',
                '_staged_m16', 'fuzzy', 'target_m1'):
        assert sym in df, sym
    eng = (ROOT / 'welq/engine/muse_engine.py').read_text()
    assert 'max(33280, 19968, H) // 2 * 16' in eng
    assert "self.embed_cpu.index_select(0, idx).float()" in eng
    assert 'muse_attn_wmma_mr_v2_launch' in eng
    wmma = (ROOT / 'welq/kernels/muse_wmma.hip').read_text()
    assert 'muse_attn_wmma_mr_v2_launch' in wmma
    assert 'new_k!=nullptr && tokk>=pbase' in wmma
    assert 'new_v!=nullptr && tok2>=pbase' in wmma
    assert '_lookup_min_eff_ratio' in df and '_lookup_cooldown_left' in df and 'lookup_confirmed_draft' in df
    srv = (ROOT / 'welq/engine/muse_server.py').read_text()
    for sym in ('raw_post_dflash_headroom_gib', 'lookup_enabled', 'resolved_spec_mode',
                'requested_spec_mode', 'lookup_stats', 'dflash_loaded'):
        assert sym in srv, sym
    cli = (ROOT / 'welq/engine/muse_cli.py').read_text()
    assert 'resolve_spec_mode' in cli and 'raw_headroom' in cli and 'spec:' in cli
    for rel in ('welq/engine/muse_spec.py', 'welq/engine/muse_dflash2.py',
                'welq/engine/muse_engine.py', 'welq/engine/muse_cli.py',
                'welq/engine/muse_server.py'):
        txt = (ROOT / rel).read_text()
        assert ('expandable_' + 'segments:True') not in txt
        assert ('exp' + '_opt') not in txt
    for p in sorted((ROOT / 'exp_opt/exp_opt165/scripts').glob('*.py')):
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt
        assert "PYTORCH_CUDA_ALLOC_CONF" in txt, p.name


def test_exp165_spec_mode_resolution(monkeypatch):
    from welq.engine.muse_spec import (normalize_spec_mode, resolve_spec_mode,
                                       project_post_dflash_headroom_gib)
    assert normalize_spec_mode('dflash2') == 'dflash'
    assert normalize_spec_mode('dmtp') == 'dflash'
    assert normalize_spec_mode('none') == 'off'
    assert normalize_spec_mode(None) == 'off'
    for m in ('auto', 'dflash', 'lookup', 'off'):
        assert normalize_spec_mode(m) == m
    with pytest.raises(ValueError):
        normalize_spec_mode('bogus')
    class Dummy:
        def vram_gib(self):
            return dict(reserved=8.8)
    d = Dummy()
    # budget 14.80 - reserved 8.8 - safety 0.0625 - footprint 2.3 = 3.6375
    raw = project_post_dflash_headroom_gib(d)
    assert abs(raw - 3.6375) < 1e-6, raw
    monkeypatch.setenv('WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB', '1.0')
    f = lambda: object()
    assert resolve_spec_mode(d, 'auto', dflash_factory=f, projected=3.6375) == 'dflash'
    assert resolve_spec_mode(d, 'auto', dflash_factory=f, projected=0.99) == 'lookup'
    assert resolve_spec_mode(d, 'auto', dflash_factory=f, projected=1.0) == 'dflash'
    assert resolve_spec_mode(d, 'auto', dflash_factory=None, projected=3.0) == 'lookup'
    for m in ('dflash', 'lookup', 'off'):
        assert resolve_spec_mode(d, m, dflash_factory=f) == m
    assert resolve_spec_mode(d, 'dflash2', dflash_factory=f) == 'dflash'
    monkeypatch.setenv('WELQ_MUSE_DYN_T1_BUDGET_GIB', '10.0')
    raw2 = project_post_dflash_headroom_gib(d)
    assert abs(raw2 - max(0.0, 10.0 - 8.8 - 0.0625 - 2.3)) < 1e-6
    with pytest.raises(ValueError):
        resolve_spec_mode(d, 'bogus')


def test_exp165_topk_support_and_rejection_exact_cpu():
    from welq.engine.muse_dflash2 import MuseDFlashSession, filtered_probs
    sess = object.__new__(MuseDFlashSession)
    torch.manual_seed(165)
    V = 64
    logits = torch.randn(4, V) * 2.0
    ii, pr = sess._topk_support(logits, 1.0, 0.95, 16)
    ref = torch.stack([filtered_probs(logits[i], 1.0, 0.95, 16) for i in range(4)], 0)
    fast = torch.zeros_like(ref); fast.scatter_(1, ii, pr)
    assert float((fast - ref).abs().sum()) < 1e-5
    # exact rejection distribution test for one low-probability draft token
    lm = torch.randn(2, 32) * 1.5
    draft = int(torch.argmin(lm[0]).item())
    p = filtered_probs(lm[0], 1.0, 0.95, 32)
    gen = torch.Generator().manual_seed(1651)
    N = 1200
    hist = torch.zeros(32, dtype=torch.float64)
    rejected = 0
    for _ in range(N):
        acc, rej, bonus = sess._verify_logits(lm, [draft], True, 1.0, 0.95, 32, gen)
        if rej:
            rejected += 1
            tok = int(bonus)
        else:
            tok = draft
        hist[tok] += 1.0
    h = hist / float(N)
    tv = 0.5 * float((h - p).abs().sum().item())
    assert rejected > 0
    assert tv < 0.06, tv
    # greedy verify semantics
    lm0 = torch.tensor([[0.1, 3.0, 2.0, 0.0], [0.0, 0.2, 4.0, 1.0]])
    acc, rej, bonus = sess._verify_logits(lm0, [1], True, 0.0, 0.95, 0, None)
    assert acc == 1 and not rej and bonus == 2
    acc2, rej2, bonus2 = sess._verify_logits(lm0, [2], True, 0.0, 0.95, 0, None)
    assert acc2 == 0 and rej2 and bonus2 == 1


@pytest.mark.gpu
def test_exp165_gpu_topk_rejection():
    if os.environ.get('WELQ_RUN_GPU_TESTS') != '1':
        pytest.skip('set WELQ_RUN_GPU_TESTS=1 for GPU test')
    from welq.engine.muse_dflash2 import MuseDFlashSession, filtered_probs
    sess = object.__new__(MuseDFlashSession)
    dev = 'cuda:0'
    torch.manual_seed(165)
    lm = torch.randn(2, 4096, device=dev) * 1.7
    draft = int(torch.argmin(lm[0]).item())
    p = filtered_probs(lm[0], 1.0, 0.95, 64)
    gen = torch.Generator(device=dev).manual_seed(1652)
    N = 600
    hist = torch.zeros(4096, dtype=torch.float64)
    for _ in range(N):
        acc, rej, bonus = sess._verify_logits(lm, [draft], True, 1.0, 0.95, 64, gen)
        tok = int(bonus) if (rej and acc == 0) else draft
        hist[tok] += 1.0
    h = hist.to(dev) / float(N)
    tv = 0.5 * float((h - p).abs().sum().item())
    assert tv < 0.12, tv


def test_exp165_evidence_if_present():
    p = rows('step2_lossless165.jsonl')
    if p:
        g = [r for r in p if r.get('kind') == 'greedy_parity165']
        assert {r['mode'] for r in g} >= {'lookup', 'dflash_m16', 'auto'}
        assert all(r['pass_256'] for r in g)
        mc = [r for r in p if r.get('kind') == 'lossless_mc165']
        assert mc and all(r['pass_all'] for r in mc)
    mp = rows('step2_mr_parity165.jsonl')
    if mp:
        s = [r for r in mp if r.get('kind') == 'staged_m16_parity165']
        assert len(s) >= 4 and all(r['pass_all'] for r in s)
        g = [r for r in mp if r.get('kind') == 'mr_parity_summary_global165'][-1]
        assert g['pass_all']
    ka = rows('step4_kernel_audit165.jsonl')
    if ka:
        g = [r for r in ka if r.get('kind') == 'resource_global_summary165'][-1]
        assert g['zero_spills_priv'] and g['n_functions'] > 0
        assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0
                   for r in ka if r.get('kind') == 'resource165')
