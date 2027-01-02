"""exp146 checks: NemoChonk packed codecs, engine wiring, offload scan, source purity."""
from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FORB = 'exp' + '_opt'
EXP = ROOT / FORB / (FORB + '146')
WORK = EXP / 'work'
CKPT = WORK / 'welq_nemochonk_v146'


def test_exp146_source_purity_and_dispatch():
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
                        raise AssertionError(f'sys.path patch in {p}:{getattr(n, "lineno", "?")}')
    xseg = 'expandable' + '_segments'
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        assert xseg not in p.read_text(), p
    for name in ('nemochonk_engine.py', 'nemochonk_kernels.py', 'nemochonk_cli.py',
                 'nemochonk_server.py'):
        p = ROOT / 'welq/engine' / name
        assert p.exists() and p.stat().st_size > 500, name
    hip = ROOT / 'welq/kernels/nemochonk_decode.hip'
    txt = hip.read_text()
    for kname in ('gdp_step_kernel', 'gdp_scan_kernel', 'sparse_mqa_attn_kernel',
                  'dsa_scores_kernel', 'dsa_topk_mask_kernel', 'int8_gemv_kernel',
                  'int6_gemv_kernel'):
        assert kname in txt, kname


def test_exp146_registry_family_and_tokenizer_dir():
    from welq.models.registry import detect_model_family, MODEL_FAMILIES
    assert MODEL_FAMILIES == ('qwen4_moe', 'muse_glimmer_dense', 'nemotron_h', 'sage_a15', 'qwen3_5_moe')
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / 'welq_config.json').write_text(json.dumps({'model_family': 'nemochonk'}))
        assert detect_model_family(d) == 'nemochonk'
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / 'config.json').write_text(json.dumps({'model_type': 'nemochonk'}))
        assert detect_model_family(d) == 'nemochonk'
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        assert detect_model_family(d) == 'qwen4_moe'
        (d / 'welq_config.json').write_text(json.dumps({'model_family': 'nemotron_h'}))
        assert detect_model_family(d) == 'nemotron_h'


def test_exp146_int6_int8_packed_decode_repack():
    from welq.quant.nemochonk_packed import (
        packed_to_words_np, quantize_int6_rows_packed, quantize_int8_rows_packed,
        decode_int6_packed, decode_int8_packed, decode_entry,
    )
    from welq.codebooks.col256 import words_to_packed
    rng = np.random.default_rng(146)
    packed = rng.integers(0, 2 ** 32, size=(1, 1, 2, 32, 4), dtype=np.uint64).astype(np.uint32)
    words = packed_to_words_np(packed, 1, 16, 4)
    rp = words_to_packed(words, 1, 16, 4).reshape(packed.shape)
    assert np.array_equal(rp, packed)
    W = torch.randn(8, 16, dtype=torch.bfloat16)
    p6, s6, deq6, rec6 = quantize_int6_rows_packed(W)
    assert rec6['bit_error_max'] == 0.0
    assert p6.shape == (8, 12) and s6.shape == (8,) and s6.dtype == torch.float16
    dec6 = decode_int6_packed(p6, s6, out_device='cpu')
    assert torch.equal(dec6, deq6)
    e6 = dict(kind='int6', payload=p6, scale=s6, shape=[8, 16])
    assert torch.equal(decode_entry(e6), deq6)
    qi, si, deq8, rec8 = quantize_int8_rows_packed(W)
    assert rec8['bit_error_max'] == 0.0
    dec8 = decode_int8_packed(qi, si, out_device='cpu')
    assert torch.equal(dec8, deq8)
    e8 = dict(kind='int8', q=qi, scale=si, shape=[8, 16])
    assert torch.equal(decode_entry(e8), deq8)


def test_exp146_read_layer_file_synthetic():
    from safetensors.torch import save_file
    from welq.quant.nemochonk_packed import read_layer_file
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / 'layer_00.safetensors'
        info = dict(
            layer=0, raw_rels=['mixer.A_log'],
            dense={'ffn.w1.weight': dict(kind='int8', stored_bytes=0, shape=[4, 8]),
                   'ffn.w2.weight': dict(kind='int6', stored_bytes=0, shape=[2, 8])},
            experts={
                'w1': {'2.0': dict(expert_ids=[0], k=4, L=10, n_lut=128, bpw=2.0,
                                   M=4096, N=768, stored_bytes=0)},
                'w2': {'2.0': dict(expert_ids=[0], k=4, L=10, n_lut=128, bpw=2.0,
                                   M=768, N=4096, stored_bytes=0)},
            })
        tensors = {
            'raw::mixer.A_log': torch.zeros(2, dtype=torch.bfloat16),
            'dense::ffn.w1.weight::q': torch.zeros((4, 8), dtype=torch.int8),
            'dense::ffn.w1.weight::scale': torch.ones(4, dtype=torch.float16),
            'dense::ffn.w2.weight::payload': torch.zeros((2, 6), dtype=torch.uint8),
            'dense::ffn.w2.weight::scale': torch.ones(2, dtype=torch.float16),
            'experts::w1::2.0::packed': torch.zeros((1, 16, 96, 32, 4), dtype=torch.uint32),
            'experts::w1::2.0::su': torch.ones((1, 4096), dtype=torch.float16),
            'experts::w1::2.0::sv': torch.ones((1, 768), dtype=torch.float16),
            'experts::w1::2.0::Delta': torch.ones((1,), dtype=torch.float32),
        }
        save_file(tensors, str(path),
                  metadata={'welq_format': 'nemochonk_layer146', 'layer': '0',
                            'info': json.dumps(info)})
        raw, dense, exp, info2 = read_layer_file(path)
        assert list(raw) == ['mixer.A_log']
        assert dense['ffn.w1.weight']['kind'] == 'int8'
        assert dense['ffn.w2.weight']['kind'] == 'int6'
        assert exp['w1']['2.0']['expert_ids'] == [0]
        assert exp['w1']['2.0']['packed'].shape[0] == 1


def test_exp146_int4_pack_unpack_and_scan():
    from welq.engine.nemochonk_engine import NemoChonkEngine, _int4_pack_rows, _int4_unpack_rows
    from welq.models.nemochonk import parse_hybrid_layer_pattern
    torch.manual_seed(146)
    x = torch.randn(4, 256)
    p, s = _int4_pack_rows(x)
    y = _int4_unpack_rows(p, s)
    assert p.shape == (4, 128) and p.dtype == torch.uint8
    err = (y - x).abs()
    assert float(err.max()) <= float((s * 0.5).max()) + 1e-5
    # synthetic prescan metadata (no GPU, no checkpoint)
    pattern = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
    specs = parse_hybrid_layer_pattern(pattern)
    infos = []
    for L, sp in enumerate(specs):
        if sp['ffn_type'] == 'moe':
            def gi(ids, k, Lc, nl, M, N):
                return dict(expert_ids=ids, k=k, L=Lc, n_lut=nl, bpw=0.0,
                            M=M, N=N, stored_bytes=0)
            infos.append(dict(experts={
                'w1': {'2.0': gi(list(range(0, 256)), 4, 10, 128, 4096, 768),
                       '2.5': gi(list(range(256, 384)), 5, 9, 1024, 4096, 768),
                       '3.0': gi(list(range(384, 512)), 6, 8, 1024, 4096, 768)},
                'w2': {'2.0': gi(list(range(0, 256)), 4, 10, 128, 768, 4096),
                       '2.5': gi(list(range(256, 384)), 5, 9, 1024, 768, 4096),
                       '3.0': gi(list(range(384, 512)), 6, 8, 1024, 768, 4096)},
            }))
        else:
            infos.append({})

    class Dummy:
        pass
    d = Dummy()
    d.specs = specs
    d.n_layers = len(specs)
    scan = NemoChonkEngine._prescan(d, infos)
    assert len(scan['moe_Ls']) == 28
    assert 3 <= len(scan['combos']) <= 9
    assert all(c['gu_bytes'] > 0 and c['dn_bytes'] > 0 for c in scan['combos'])
    assert scan['rates_of_layer'].shape == (28, 512)
    assert len(scan['layout'].layer_spans) == 28
    assert scan['layout'].total_bytes > 0
    assert all(int(scan['off_w1'][0][e]) <= int(scan['off_w1'][0][511])
               for e in range(512))
    # engine signature / methods
    sig = inspect.signature(NemoChonkEngine.__init__)
    for k in ('offload', 'vram_budget_gb', 'ram_budget_gb', 'offload_cpu_threads',
              'prefill_head_alias', 'engram_direct_io', 'offload_experts',
              'offload_admit_margin', 'offload_policy', 'kv_dtype', 'max_ctx'):
        assert k in sig.parameters, k
    for m in ('reset_state', 'prefill_layer_major', 'step', 'get_argmax', 'sample_next',
              'capture_graph', 'generate_greedy', 'logits_for_ids', 'vram_gib',
              'offload_stats', 'forward_fp32_reference'):
        assert hasattr(NemoChonkEngine, m), m


def test_exp146_config_buckets_if_present():
    cfgp = WORK / 'src_root' / 'config.json'
    if cfgp.exists():
        from welq.models.nemochonk import NemoChonkTextConfig
        cfg = NemoChonkTextConfig.from_json(cfgp)
        counts = cfg.layer_counts()
        assert counts['n_layers'] == 40 and counts['n_gdp'] == 32
        assert counts['n_sparse_mqa'] == 8 and counts['n_dense'] == 4
        assert counts['n_moe'] == 28 and counts['n_no_ffn'] == 8
    wc = CKPT / 'welq_config.json'
    if wc.exists():
        w = json.loads(wc.read_text())
        assert w['model_family'] == 'nemochonk'
        assert w['n_layers'] == 40 and w['hidden'] == 3072 and w['vocab'] == 262144
        assert set(w['buckets']) >= {'embed_tokens', 'lm_head', 'text_final', 'text_layers'}
        assert set(w['ceilings']) >= {'embed_tokens', 'lm_head', 'text_final', 'text_layers'}
        assert len(w['layer_rate_counts']) == 40


@pytest.mark.gpu
def test_exp146_gpu_int6_int8_kernel_parity():
    if os.environ.get('WELQ_SKIP_GPU') == '1' or os.environ.get('WELQ_BUILD_BUSY') == '1':
        pytest.skip('gpu busy / WELQ_SKIP_GPU=1')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from welq.engine.nemochonk_kernels import get_nemochonk_ext
    from welq.quant.nemochonk_packed import (quantize_int6_rows_packed,
                                             quantize_int8_rows_packed, decode_int6_packed,
                                             decode_int8_packed)
    dev = torch.device('cuda:0')
    ext = get_nemochonk_ext()
    torch.manual_seed(146)
    W = torch.randn(16, 64, dtype=torch.bfloat16)
    x = torch.randn(64, dtype=torch.float32, device=dev)
    p6, s6, deq6, _ = quantize_int6_rows_packed(W)
    p6 = p6.to(dev); s6 = s6.to(dev)
    y6 = torch.empty(16, dtype=torch.float32, device=dev)
    ext.int6_gemv(p6, s6, x, y6, 16, 64)
    ref6 = torch.mv(decode_int6_packed(p6.cpu(), s6.cpu(), out_device='cpu').float(), x.cpu()).to(dev)
    assert torch.allclose(y6, ref6, atol=1e-3, rtol=1e-3)
    qi, si, deq8, _ = quantize_int8_rows_packed(W)
    qi = qi.to(dev); si = si.to(dev)
    y8 = torch.empty(16, dtype=torch.float32, device=dev)
    ext.int8_gemv(qi, si, x, y8, 16, 64)
    ref8 = torch.mv(decode_int8_packed(qi.cpu(), si.cpu(), out_device='cpu').float(), x.cpu()).to(dev)
    assert torch.allclose(y8, ref8, atol=1e-3, rtol=1e-3)
