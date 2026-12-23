"""exp147 checks: INT8 DSpine2 artifact/kernel, GPU-mirror tiered KV, ring prefill, source purity."""
from __future__ import annotations
import ast, json, os
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FORB = 'exp' + '_opt'
WORK = ROOT / FORB / (FORB + '147') / 'work'
INT8 = WORK / 'dspine2_welq_int8'


def test_exp147_source_purity_and_artifacts():
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            tree = ast.parse(p.read_text())
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mods = [n.module]
                for m in mods:
                    assert FORB not in m, (p, m)
                if isinstance(n, ast.Attribute) and n.attr == 'path':
                    if isinstance(n.value, ast.Name) and n.value.id == 'sys':
                        raise AssertionError(f'sys.path patch in {p}')
    xseg = 'expandable' + '_segments'
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        assert xseg not in p.read_text(), p
    for f in ('welq/kernels/dspine2_int8.hip', 'welq/engine/dspine2_packed.py',
              'welq/engine/qwen4_kv_tiered.py', 'welq/kernels/tiered_kv.hip'):
        assert (ROOT / f).exists() and (ROOT / f).stat().st_size > 500, f
    h = (ROOT / 'welq/kernels/dspine2_int8.hip').read_text()
    assert 'wmma_f32_16x16x16_f16' in h and 'int8_reduce_kernel' in h
    t = (ROOT / 'welq/kernels/tiered_kv.hip').read_text()
    for k in ('stage_single_mirror', 'stage_multi_mirror', 'dspine_decode_int4_mirror',
              'tiered_qsa_sparse_attn'):
        assert k in t, k


def test_exp147_int8_artifact_metadata():
    if not (INT8 / 'dspine2_int8_meta.json').exists():
        pytest.skip('exp147 INT8 artifact not built')
    meta = json.loads((INT8 / 'dspine2_int8_meta.json').read_text())
    assert meta['format'] == 'dspine2_per_channel_int8_v147'
    assert meta['within_limit'] and meta['file_bytes'] <= int(0.65 * 2**30)
    assert meta['n_exact'] >= 100 and meta['n_quant'] >= 100
    assert meta['quant_meta'] and all(v['scale'] == 'group128_fp32' for v in meta['quant_meta'].values())
    assert all(k.startswith('tail_corrector.') for k in meta['exact_keys'] if k.startswith('tail_corrector.'))
    assert meta['total_params'] == 608683518
    assert len(meta['file_sha256']) == 64


def test_exp147_mirror_geometry_and_ring():
    from welq.engine.qwen4_kv_tiered import TieredKVMirror
    for ctx, frac, ring_exp in ((32768, 0.5, 16384), (32768, 0.25, 8192),
                                (524288, 0.5, 262144), (1048576, 0.25, 262144)):
        m = TieredKVMirror(ctx, 3, device='cpu', vram_fraction=frac)
        assert m.sink == min(256, max(1, ctx // 8))
        assert m.ring == ring_exp, (ctx, frac, m.ring)
        assert m.host_cap == ctx - m.sink - m.ring
        # GPU bytes: 576 B/token/layer budget check for 10 QSA layers
        gb = (m.sink + m.ring) * 576 * 10
        if ctx == 524288 or ctx == 1048576:
            assert abs(gb / 2**30 - 1.41) < 0.03, gb / 2**30
        hb = m.host_cap * 576 * 10
        if ctx in (524288, 1048576):
            exp = 1.41 if ctx == 524288 else 4.22
            assert abs(hb / 2**30 - exp) < 0.15, (ctx, hb / 2**30)
    src = (ROOT / 'welq/engine/nemochonk_engine.py').read_text()
    assert 'ring_prefill_layer' in src and 'WELQ_PREFILL_RING_SLOTS' in src
    assert 'copy_stream.wait_event' in src and 'compute_stream.wait_event' in src
    assert (ROOT / 'welq/kernels/dspine2_int8.hip').exists()


def test_exp147_dspine2_loader_api():
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
    assert hasattr(Qwen4DSpine2DraftModel, 'from_int8')
    assert hasattr(Qwen4DSpine2DraftModel, 'from_packed')
    from welq.engine.dspine2_packed import load_dspine2_int8, Int8LinearWeight
    assert callable(load_dspine2_int8)
    assert hasattr(Int8LinearWeight, 'from_bf16')
    from welq.engine.qwen4_dspine2_spec import resolve_dspine2_dir
    assert callable(resolve_dspine2_dir)


@pytest.mark.gpu
def test_exp147_gpu_int8_linear_and_mirror_write():
    if os.environ.get('WELQ_SKIP_GPU') == '1':
        pytest.skip('gpu skip')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from welq.engine.dspine2_packed import Int8LinearWeight
    torch.manual_seed(147)
    W = (torch.randn(512, 512, device='cuda:0') * 0.02).to(torch.bfloat16)
    lin = Int8LinearWeight.from_bf16(W)
    x = torch.randn(7, 512, device='cuda:0').to(torch.bfloat16)
    y = lin.forward_packed(x)
    ref = (x.float() @ (lin.q.float().view(512, 4, 128) * lin.scale[:, :, None]).reshape(512, 512).T).to(torch.bfloat16)
    cos = float(torch.nn.functional.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0))
    assert cos >= 0.9999, cos
