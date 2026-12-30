"""exp164 checks: strict >16K 64-split gate, zero-padding 2D Hadamard, ReLU^2 Stage3 guards."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt164'
RES = EXP / 'results'


def test_exp164_strict_gt16k_gate_sources():
    src = (ROOT / 'welq/engine/nemotron_engine.py').read_text()
    assert 'if self.pos > 16384:' in src
    assert 'if self.pos >= 16384:' not in src
    assert 'self.graph_long if (self.pos > 16384' in src
    assert '_capture_one_graph(16385)' in src
    # fast verify uses captured graph + device argmax, no eager per-token loop
    assert 'def verify_greedy_tokens' in src
    assert 'use_graph=False' not in src[src.index('def verify_tokens'):src.index('def rollback_verify')]
    hip = (ROOT / 'welq/kernels/nemotron_decode151.hip').read_text()
    for sym in ('col128_prep_x_v2_b64', 'col128_prep_x1_v2_b64',
                'col128_row_transform_512_b64', 'dequant_col128_wprime_b64',
                'prefill_had_in_b64', 'prefill_moe_down_had_b64'):
        assert sym in hip, sym
    pf = (ROOT / 'welq/engine/nemotron_prefill.py').read_text()
    assert 'dequant_col128_wprime_b64' in pf and 'prefill_moe_down_had_b64' in pf


def test_exp164_2d_hadamard_orthogonality_and_zero_padding():
    from welq.quant.col128_quant import (choose_hadamard_blocks, had2d_block,
                                         had2d_zero_padded)
    assert choose_hadamard_blocks(1920, 2688, 1856, 2688) == (64, 128)
    assert choose_hadamard_blocks(2688, 1920, 2688, 1856) == (128, 64)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    g = torch.Generator(device=dev).manual_seed(164)
    # exact 2D orthogonality / involution on padded expert geometry with zero pad block
    for M, N, am, an in ((1920, 2688, 1856, 2688), (2688, 1920, 2688, 1856)):
        bm, bn = choose_hadamard_blocks(M, N, am, an)
        x = torch.randn((1, M, N), device=dev, generator=g, dtype=torch.float32)
        if am < M: x[:, am:, :] = 0
        if an < N: x[:, :, an:] = 0
        y = had2d_block(x, bm, bn)
        if am < M:
            assert float(y[:, am:, :].abs().max()) == 0.0
        if an < N:
            assert float(y[:, :, an:].abs().max()) == 0.0
        z = had2d_block(y, bm, bn)
        assert float((z - x).abs().max()) < 1e-5
        assert abs(float(y.square().sum()) - float(x.square().sum())) <= 1e-4 * float(x.square().sum())
    # zero-padded helper on unaligned shape matches exact active block transform
    xa = torch.randn((1, 1856, 2688), device=dev, generator=g, dtype=torch.float32)
    yz = had2d_zero_padded(xa, 64, 128)
    ye = had2d_block(xa, 64, 128)
    assert float((yz - ye).abs().max()) < 1e-5


def test_exp164_relu2_stage3_helpers():
    from welq.quant.relu2_stage3 import (post_relu2_grid_errors, post_relu2_block_alpha,
                                         linear_block_alpha)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    yq = torch.ones((8, 256), device=dev, dtype=torch.float32)
    yt = yq * 1.10
    wch = torch.ones(256, device=dev)
    errs, M = post_relu2_grid_errors(yq, yt, wch, block=128)
    assert M == 256 and errs.shape == (9, 2)
    a = post_relu2_block_alpha(errs, damping=0.5, clamp=0.15)
    assert a.shape == (2,)
    assert np.allclose(a, 1.05, atol=1e-3), a
    # dead / all-zero block stays 1 (poorly-conditioned guard)
    errs2 = np.zeros((9, 3)); errs2[3, 1] = 1.0; errs2[4, 1] = 2.0; errs2[:, 2] = 0.0
    a2 = post_relu2_block_alpha(errs2)
    assert a2[0] == 1.0 and a2[1] != 1.0 and a2[2] == 1.0
    # linear damp/clamp + dead channel guard
    num = np.array([120.0, 0.0, 0.0, -5.0])
    den = np.array([100.0, 0.0, 1e-12, 100.0])
    al = linear_block_alpha(num, den, damping=0.5, clamp=0.15)
    assert abs(float(al[0]) - 1.075) < 1e-5
    assert al[1] == 1.0 and al[2] == 1.0 and abs(float(al[3]) - 0.925) < 1e-5


def test_exp164_cal_audit_and_alloc_when_present():
    ap = RES / 'cal_leakage_audit164.json'
    if not ap.exists():
        pytest.skip('exp164 cal audit not yet generated')
    a = json.loads(ap.read_text())
    assert a['zero_leakage'] and a['overlap_eval_char64'] == 0 and a['overlap_wt2_char64'] == 0
    assert a['overlap_eval_alnum'] == 0 and a['overlap_wt2_alnum'] == 0
    assert a['sha256_text_overlap'] == 0
    ap2 = RES / 'step1_alloc164.jsonl'
    if ap2.exists():
        for l in ap2.read_text().splitlines():
            if not l.strip(): continue
            r = json.loads(l)
            if r.get('kind') == 'allocation164':
                assert r['total_text_bytes'] <= r['text_ceiling']
                assert r['slack_bytes'] <= 2_000_000
                assert sum(int(v) for v in r['expert_counts'].values()) == 5888
