"""dense8 + lm8 checks: metadata-driven INT8 dense spine dispatch and T1/T2 sizing.

Fast tests exercise the metadata reader and the dynamic tier sizing math.
The GPU test verifies exact FP32-reference parity (max|d| <= 1e-4, cos >= 0.99999)
for every dense-spine matrix shape via captured K=0 graphed decode, M=4/8 MR
verify, and prefill, plus a full-size INT8 lm_head.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# Representative production dense-spine (output M, input N) shapes: GDP/DSA
# mixer projections, dense MLP, shared experts and routed down/up projections.
DENSE_SHAPES = [
    (768, 3072), (3072, 768), (1536, 3072), (3072, 1536),
    (256, 3072), (3072, 3072), (3072, 4096), (4096, 3072),
    (4608, 3072), (9216, 3072), (12288, 3072), (3072, 12288),
]


def test_dense8_metadata_reader(tmp_path):
    from safetensors.torch import save_file
    from welq.quant.nemochonk_packed import read_layer_file
    info = dict(
        layer=0, raw_rels=['mixer.A_log'],
        dense={
            'explicit_int8': dict(kind='int8', shape=[4, 8], stored_bytes=36),
            'format_int8': dict(format='int8_row_symmetric_hweighted', shape=[4, 8], stored_bytes=36),
            'int6': dict(kind='int6', shape=[2, 8], stored_bytes=16),
        },
        experts={'w1': {}, 'w2': {}},
    )
    tensors = {
        'raw::mixer.A_log': torch.zeros(2, dtype=torch.bfloat16),
        'dense::explicit_int8::q': torch.arange(32, dtype=torch.int8).reshape(4, 8),
        'dense::explicit_int8::scale': torch.ones(4, dtype=torch.float16),
        # format-tagged uint8 storage must be viewed (not saturated) as int8
        'dense::format_int8::q': torch.arange(32, dtype=torch.uint8).reshape(4, 8),
        'dense::format_int8::scale': torch.ones(4, dtype=torch.float16),
        'dense::int6::payload': torch.zeros((2, 6), dtype=torch.uint8),
        'dense::int6::scale': torch.ones(2, dtype=torch.float16),
    }
    path = tmp_path / 'layer_00.safetensors'
    save_file(tensors, str(path), metadata={'welq_format': 'nemochonk_layer146',
                                             'layer': '0', 'info': json.dumps(info)})
    raw, dense, exps, info2 = read_layer_file(path)
    assert list(raw) == ['mixer.A_log']
    assert dense['explicit_int8']['kind'] == 'int8'
    assert dense['format_int8']['kind'] == 'int8'
    assert dense['format_int8']['q'].dtype == torch.uint8
    assert dense['format_int8']['shape'] == [4, 8]
    assert dense['int6']['kind'] == 'int6' and dense['int6']['shape'] == [2, 8]
    assert exps == {'w1': {}, 'w2': {}}

    # Engine loader dispatch: uint8 INT8 payloads are viewed as signed int8.
    from welq.engine.nemochonk_engine import NemoChonkEngine
    eng = object.__new__(NemoChonkEngine)
    eng.dev = torch.device('cpu')
    eng.specs = [dict(mixer_type='none', ffn_type='none')]
    eng.layers = []
    eng._load_layer(0, path, info2)
    loaded = eng.layers[0]['dense']['format_int8']
    assert loaded['kind'] == 'int8' and (loaded['M'], loaded['N']) == (4, 8)
    assert torch.equal(loaded['q'], tensors['dense::format_int8::q'].view(torch.int8))
    assert loaded['scale'].dtype == torch.float16


def test_dense8_sizing_reserves_trunk_and_keeps_t3_zero(monkeypatch):
    from welq.engine import nemochonk_engine as ne
    from welq.engine.nemochonk_engine import (
        NemoChonkEngine, _dense_gpu_bytes_from_infos, _DENSE_GPU_BASELINE_BYTES,
        _LM_GPU_BASELINE_BYTES)
    from welq.engine.offload.nemochonk_tiered import plan_flat_tier

    # Synthetic metadata matching the 2.80/3.00 frozen dense spine footprint:
    # 213 WELQ4 (1.36 GB), 87 INT8 (0.52 GB), 12 INT6 (61.4 MB).
    welq = {(768, 3072): 17, (4096, 3072): 35, (3072, 4096): 21,
            (12288, 3072): 4, (3072, 12288): 4, (9216, 3072): 30,
            (256, 3072): 2, (1536, 3072): 28, (3072, 1536): 28,
            (3072, 3072): 15, (4608, 3072): 29}
    int8 = {(3072, 768): 28, (3072, 4096): 15, (3072, 1536): 4,
            (256, 3072): 12, (768, 3072): 11, (3072, 3072): 12,
            (4096, 3072): 1, (4608, 3072): 2, (9216, 3072): 2}
    int6 = {(256, 3072): 2, (1536, 3072): 4, (3072, 3072): 5, (4608, 3072): 1}
    assert (sum(welq.values()), sum(int8.values()), sum(int6.values())) == (213, 87, 12)
    dense = {}
    i = 0
    for (M, N), c in welq.items():
        stored = M * N // 2 + 2 * (M + N) + 4
        for _ in range(c):
            dense[f'w{i}'] = dict(kind='welq', shape=[M, N], stored_bytes=stored); i += 1
    for (M, N), c in int8.items():
        for _ in range(c):
            dense[f'i{i}'] = dict(kind='int8', shape=[M, N], stored_bytes=M * N + 2 * M); i += 1
    for (M, N), c in int6.items():
        for _ in range(c):
            dense[f'x{i}'] = dict(kind='int6', shape=[M, N], stored_bytes=M * N * 6 // 8 + 2 * M); i += 1
    infos = [{'dense': dense}]
    assert _dense_gpu_bytes_from_infos(infos) == _DENSE_GPU_BASELINE_BYTES
    dense8_infos = []
    nd = {}
    for rel, d in dense.items():
        M, N = d['shape']
        nd[rel] = dict(kind='int8', shape=[M, N], stored_bytes=M * N + 2 * M)
    dense8_infos = [{'dense': nd}]

    eng = object.__new__(NemoChonkEngine)
    eng.ckpt = ROOT
    eng._offload_cfg = SimpleNamespace(prefill_head_alias=False)
    monkeypatch.setattr(ne, '_lm_head_gpu_bytes', lambda ck: _LM_GPU_BASELINE_BYTES)
    assert eng._fixed_trunk_extra_bytes(infos) == 0
    monkeypatch.setattr(ne, '_lm_head_gpu_bytes', lambda ck: 262144 * 3072 + 2 * 262144)
    extra = eng._fixed_trunk_extra_bytes(dense8_infos)
    assert extra == 1_574_347_264
    assert abs(extra / 2**30 - 1.4662) < 0.002

    # Synthetic one-rate expert scan with the 3.00 expert payload footprint.
    pair = int(30.044 * 2**30) // (28 * 512)
    combo = dict(gu_bytes=pair // 2, dn_bytes=pair - pair // 2)
    scan = dict(rates_of_layer=np.zeros((28, 512), dtype=np.int32), combos=[combo])
    freq = np.ones((28, 512), dtype=np.float32)
    total_gib = 17095983104 / 2**30
    t1_gib = min(8.20, total_gib - (7.70 + extra / 2**30))
    assert 6.7 < t1_gib < 6.82, t1_gib
    t1_cap = int(t1_gib * 2**30)
    trim = int(0.90 * 2**30)
    main = t1_cap - trim
    pl22 = plan_flat_tier(scan, freq, main, trim, int(22.0 * 2**30))
    assert pl22['n_t3'] > 0  # naive 22 GiB T2 budget would spill to SSD
    pl_full = plan_flat_tier(scan, freq, main, trim, 1 << 60)
    assert pl_full['n_t3'] == 0
    assert int(pl_full['t2_total_bytes']) <= int(24.0 * 2**30)


def _mock_dense8_engine(dev):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.nemochonk_kernels import get_nemochonk_ext
    from welq.kernels.col256_gemv import get_gemv_ext
    ext = get_nemochonk_ext()
    gemv_root = Path(os.environ.get('WELQ_GEMV_BUILD_DIR',
                                    str(ROOT / '.welq_build' / 'nemochonk_gemv')))
    eng = object.__new__(NemoChonkEngine)
    eng.dev = dev
    eng.ext = ext
    eng.gemv = {10: get_gemv_ext(1 << 10, str(gemv_root / 'l10'))}
    eng._pf_slab_n = 12288 * 3072
    eng._pf_wslab_hi = torch.empty(eng._pf_slab_n, dtype=torch.float16, device=dev)
    eng._pf_wslab_lo = torch.empty(eng._pf_slab_n, dtype=torch.float16, device=dev)
    eng._pf_pair_mode = 2
    eng._dense8_trunk = True
    return eng


def _cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a.flatten().float(),
                                                       b.flatten().float(), dim=0))


@pytest.mark.gpu
def test_dense8_lm8_gpu_parity():
    if os.environ.get('WELQ_SKIP_GPU') == '1':
        pytest.skip('WELQ_SKIP_GPU=1')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from welq.engine.nemochonk_engine import VOCAB, HIDDEN
    dev = torch.device('cuda:0')
    eng = _mock_dense8_engine(dev)
    torch.manual_seed(158)

    for M, N in DENSE_SHAPES:
        # Random int8 row-symmetric weights; reference is exact FP32 matmul of
        # BF16-rounded decoded int8 weights (same semantics as the decode kernels).
        qu = torch.randint(0, 256, (M, N), dtype=torch.uint8, device=dev)
        q = qu.view(torch.int8).contiguous()
        scale = (torch.rand(M, device=dev, dtype=torch.float32) * 0.001 + 0.0002).to(torch.float16)
        W = (q.float() * scale.float()[:, None]).to(torch.bfloat16).float()
        e = dict(kind='int8', q=q, scale=scale, M=M, N=N,
                 _out1d=torch.empty(M, device=dev))
        lay = {'dense': {'w': e}}
        x = torch.randn(N, device=dev, dtype=torch.float32) * 0.05
        ref1 = W @ x

        # K=0 graphed decode through _linear / int8_gemv_v2
        eng._linear(lay, 'w', x)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            yg = eng._linear(lay, 'w', x)
        g.replay(); torch.cuda.synchronize()
        md = float((yg - ref1).abs().max()); cos = _cos(yg, ref1)
        assert md <= 1e-4 and cos >= 0.99999, (M, N, 'graph', md, cos)

        # M=4/8 MR verify through _ver_linear / int8_mr
        for mr in (4, 8):
            xm = torch.randn(mr, N, device=dev, dtype=torch.float32) * 0.05
            ym = eng._ver_linear(lay, 'w', xm)
            ref = xm @ W.t()
            md = float((ym - ref).abs().max()); cos = _cos(ym, ref)
            assert md <= 1e-4 and cos >= 0.99999, (M, N, mr, md, cos)

        # prefill (2K/8K pmode=2 and short-prompt pmode=5)
        T = 8
        xt = torch.randn(T, N, device=dev, dtype=torch.float32) * 0.05
        ref = xt @ W.t()
        for pm in (2, 5):
            eng._pf_pair_mode = pm
            yt = eng._pf_linear(lay, 'w', xt)
            md = float((yt - ref).abs().max()); cos = _cos(yt, ref)
            assert md <= 1e-4 and cos >= 0.99999, (M, N, 'prefill', pm, md, cos)
        del q, qu, scale, W, e, lay, x, ref1, yg, g
        torch.cuda.empty_cache()

    # Full-size INT8 lm_head: 1D decode, graphed decode, MR4/MR8
    V, H = VOCAB, HIDDEN
    q = torch.randint(0, 256, (V, H), dtype=torch.uint8, device=dev).view(torch.int8).contiguous()
    scale = (torch.rand(V, device=dev, dtype=torch.float32) * 0.001 + 0.0002).to(torch.float16)
    eng.lm_format = 'int8'; eng.lm_q = q; eng.lm_scale = scale

    def ref_metrics(out, x, mr):
        md = 0.0; dot = 0.0; na = 0.0; nb = 0.0
        for r0 in range(0, V, 16384):
            r1 = min(V, r0 + 16384)
            Wr = (q[r0:r1].float() * scale[r0:r1].float()[:, None]).to(torch.bfloat16).float()
            rr = x @ Wr.t()
            oo = out[:, r0:r1] if mr else out[r0:r1]
            md = max(md, float((oo - rr).abs().max()))
            dot += float((oo * rr).sum()); na += float((oo * oo).sum()); nb += float((rr * rr).sum())
        return md, dot / max((na * nb) ** 0.5, 1e-30)

    x = torch.randn(H, device=dev) * 0.02
    out = torch.empty(V, device=dev)
    eng._lm_gemv_1d(x, out); torch.cuda.synchronize()
    md, cos = ref_metrics(out, x, 0)
    assert md <= 1e-4 and cos >= 0.99999, ('lm8 1d', md, cos)

    outg = torch.empty(V, device=dev)
    eng._lm_gemv_1d(x, outg); torch.cuda.synchronize()
    gl = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gl):
        eng._lm_gemv_1d(x, out)
    gl.replay(); torch.cuda.synchronize()
    md, cos = ref_metrics(out, x, 0)
    assert md <= 1e-4 and cos >= 0.99999, ('lm8 graph', md, cos)

    for mr in (4, 8):
        xp = torch.randn(mr, H, device=dev) * 0.02
        o = torch.empty((mr, V), device=dev)
        eng._lm_gemv_mr(xp, o, mr); torch.cuda.synchronize()
        md, cos = ref_metrics(o, xp, 1)
        assert md <= 1e-4 and cos >= 0.99999, ('lm8 mr', mr, md, cos)
