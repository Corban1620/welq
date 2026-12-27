"""High-BPW (3.5/4.0 bpw, k=7/8) Col256 quantizer + native NemoChonk engine checks.

Fast tests cover source/dispatch contracts, audit-report gating and the zero-regression
low-rate engine dispatch path.  GPU tests (opt-in via WELQ_RUN_GPU_TESTS=1) cover the
mixed-rate {2.5,3.0,3.5,4.0} MoE layer single-token decode, MR verify M=4/8, and
prefill dequant parity against an exact FP32 reference.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FORB = 'exp' + '_opt'
RATES = (2.5, 3.0, 3.5, 4.0)
AUDIT_CACHE = ROOT / '.welq_build' / 'high_bpw_audit.json'


def test_nemo_high_bpw_source_contract_and_purity():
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

    dec = (ROOT / 'welq/kernels/nemochonk_decode.hip').read_text()
    for sym in ('nemo_hash_emit', 'nemo_lds64_row_high_kernel',
                'nemo_lds64_mr_high_kernel', 'nemo_lds64_mr_f32_high_kernel',
                'nemo_lds64_row_batched_high_kernel',
                'nemo_lds64_row_batched_all_high_kernel',
                'launch_nemo_lds64_row_batched_all_high',
                'ver_moe_group_row_high_kernel', 'launch_ver_moe_group_row_high'):
        assert sym in dec, sym
    gemv = (ROOT / 'welq/kernels/gemv_col256.hip').read_text()
    for sym in ('prefill_dq_expert_high_kernel', 'prefill_dq_raw_expert_high_kernel',
                'prefill_dq_tile<7, 8, 10', 'prefill_dq_tile<8, 9, 10',
                'prefill_dq_tile<7, 8, 7', 'prefill_dq_tile<8, 8, 7'):
        assert sym in gemv, sym
    vit = (ROOT / 'welq/kernels/viterbi_col256_151.hip').read_text()
    for sym in ('viterbi_exp_fwd_opt_high', 'viterbi_exp_bwd_opt',
                'launch_viterbi_mode_g4_ex', 'DISP_OPT_H(8,7)', 'DISP_OPT_H(8,8)',
                'DISP_OPT_H(9,8)'):
        assert sym in vit, sym
    eng = (ROOT / 'welq/engine/nemochonk_engine.py').read_text()
    for sym in ('nemo_lds64_row_batched_all_low', 'nemo_lds64_row_batched_all_high',
                'ver_moe_group_row_low', 'ver_moe_group_row_high',
                'nemo_lds64_mr_f32_high', 'has_high_w1', 'has_high_w2'):
        assert sym in eng, sym


def _audit_one(src: Path, work: Path):
    tag = src.stem
    gen = work / f'{tag}_audit.hip'
    text = src.read_text().replace('#include <ATen/cuda/CUDAContext.h>',
                                   '#include <ATen/hip/HIPContext.h>')
    gen.write_text(text)
    from torch.utils.cpp_extension import include_paths
    incs = []
    for p in include_paths('cuda'):
        incs += ['-isystem', p]
    incs += ['-isystem', '/opt/rocm/include', '-isystem', '/usr/include/python3.14']
    hipcc = '/opt/rocm/bin/hipcc'
    cmd = [hipcc, '-DWITH_HIP', f'-DTORCH_EXTENSION_NAME={tag}',
           '-DTORCH_API_INCLUDE_EXTENSION_H'] + incs + [
           '-D__HIP_PLATFORM_AMD__=1', '-DUSE_ROCM=1', '-DHIPBLAS_V2', '-fPIC',
           '-DCUDA_HAS_FP16=1', '-D__HIP_NO_HALF_OPERATORS__=1',
           '-D__HIP_NO_HALF_CONVERSIONS__=1', '-DHIP_ENABLE_WARP_SYNC_BUILTINS=1',
           '-std=c++20', '--offload-arch=gfx1201', '-fno-gpu-rdc', '-O3',
           '-DWELQ_LOGN=10', '-Rpass-analysis=kernel-resource-usage',
           '-c', str(gen.resolve()), '-o', str((work / f'{tag}_audit.o').resolve())]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    txt = r.stderr + r.stdout
    assert r.returncode == 0, (tag, txt[-2000:])
    rows = []
    for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)', txt, re.S):
        nm, body = m.group(1), m.group(2)
        def grab(pat):
            mm = re.search(pat, body)
            return int(mm.group(1)) if mm else None
        d = dict(vgpr=grab(r'VGPRs:\s*(\d+)'), sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
                 priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
                 spillV=grab(r'VGPRs Spill:\s*(\d+)'),
                 spillS=grab(r'SGPRs Spill:\s*(\d+)'))
        assert all(v is not None for v in d.values()), (tag, nm, d)
        assert d['priv'] == 0 and d['spillV'] == 0 and d['spillS'] == 0, (tag, nm, d)
        rows.append((nm, d))
    assert rows, tag
    return rows


def test_nemo_high_bpw_resource_audit():
    files = [ROOT / 'welq/kernels/nemochonk_decode.hip',
             ROOT / 'welq/kernels/gemv_col256.hip',
             ROOT / 'welq/kernels/viterbi_col256_151.hip']
    if AUDIT_CACHE.exists():
        data = json.loads(AUDIT_CACHE.read_text())
        for p in files:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            rec = data.get(str(p.relative_to(ROOT)), {})
            if rec.get('sha256') == sha:
                assert rec['functions'] > 0 and rec['zero_spills_priv'], (p, rec)
                continue
            break
        else:
            return
    if os.environ.get('WELQ_RUN_HIP_AUDIT') != '1':
        pytest.skip('set WELQ_RUN_HIP_AUDIT=1 or create .welq_build/high_bpw_audit.json')
    work = ROOT / '.welq_build' / 'high_bpw_audit_work'
    work.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in files:
        rows = _audit_one(p, work)
        out[str(p.relative_to(ROOT))] = dict(
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            functions=len(rows), zero_spills_priv=True)
    AUDIT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_CACHE.write_text(json.dumps(out, indent=2, sort_keys=True))


def test_nemo_high_bpw_zero_regression_dispatch_contract():
    from welq.engine.nemochonk_engine import NemoChonkEngine
    calls = []

    class _Ext:
        def nemo_lds64_row_batched_all_low(self, *a):
            calls.append('row_low')

        def nemo_lds64_row_batched_all_high(self, *a):
            calls.append('row_high')

        def ver_moe_group_row_low(self, *a):
            calls.append('ver_low')

        def ver_moe_group_row_high(self, *a):
            calls.append('ver_high')

    eng = object.__new__(NemoChonkEngine)
    eng.ext = _Ext()
    lay_low = {'exp': {'k1': np.array([4, 5, 6, 6]), 'k2': np.array([4, 5, 6, 6]),
                       'has_high_w1': False, 'has_high_w2': False}}
    lay_high = {'exp': {'k1': np.array([4, 5, 7, 8]), 'k2': np.array([4, 5, 7, 8]),
                        'has_high_w1': True, 'has_high_w2': True}}
    assert not eng._layer_dir_high(lay_low, 'w1') and not eng._layer_dir_high(lay_low, 'w2')
    assert eng._layer_dir_high(lay_high, 'w1') and eng._layer_dir_high(lay_high, 'w2')
    calls.clear()
    eng._moe_row_batched_all(lay_low, None, 0, 1, 4096, 768, 1, None, None)
    eng._moe_row_batched_all(lay_low, None, 8, 1, 768, 4096, 1, None, None)
    assert calls == ['row_low', 'row_low'], calls
    calls.clear()
    eng._moe_row_batched_all(lay_high, None, 0, 1, 4096, 768, 1, None, None)
    eng._ver_group_row(lay_low, None, None, None, 0, 1, 4096, 768, 1, None, None)
    assert calls == ['row_low', 'row_high', 'ver_low'], calls
    # frozen v146 checkpoint must remain present and untouched by extra high kernels;
    # the low-only layer path is the historical kernel launch sequence.
    ck = ROOT / FORB / (FORB + '146') / 'work' / 'welq_nemochonk_v146'
    if ck.exists():
        assert (ck / 'welq_config.json').exists()
        assert len(list(ck.glob('layer_*.safetensors'))) == 40


# --------------------------------------------------------------------- GPU tests
def _signs(n: int, dev):
    from welq.quant.moe_quant import deterministic_signs
    return deterministic_signs(n, 42, dev).float()


def _u16_lut(n: int, dev):
    from welq.codebooks.col256 import build_lut
    return torch.from_numpy(build_lut(n).view(np.uint16).copy()).to(dev)


def _mock_engine(dev):
    from welq.engine.nemochonk_engine import NemoChonkEngine, N_EXPERTS
    from welq.engine.nemochonk_kernels import get_nemochonk_ext
    from welq.kernels.col256_gemv import get_gemv_ext
    from welq.quant.moe_quant import deterministic_signs, choose_blk
    from welq.codebooks.col256 import build_lut
    from welq.quant.muse_packed import build_direct_pair_table
    eng = object.__new__(NemoChonkEngine)
    eng.dev = dev
    eng.ext = get_nemochonk_ext()
    gemv_root = Path(os.environ.get('WELQ_GEMV_BUILD_DIR',
                                    str(ROOT / '.welq_build' / 'nemochonk_gemv')))
    eng.gemv = {7: get_gemv_ext(1 << 7, str(gemv_root / 'l7')),
                10: get_gemv_ext(1 << 10, str(gemv_root / 'l10'))}
    eng.luts_u16 = {n: torch.from_numpy(
        np.ascontiguousarray(build_lut(n).view(np.uint16).copy())).to(dev).contiguous()
        for n in (128, 1024)}
    eng.tabs_direct = {n: build_direct_pair_table(n).to(dev).contiguous()
                       for n in (128, 1024)}
    eng.signs = {n: deterministic_signs(n, 42, dev).float().contiguous()
                 for n in (768, 4096)}
    eng.partials = torch.empty(4_000_000, dtype=torch.float32, device=dev)
    eng.xrot_buf = torch.empty(8 * 4096 + 256, dtype=torch.float32, device=dev)
    eng._pb_max_rows = 16
    eng._pb_xrot = torch.empty(eng._pb_max_rows * 4096, dtype=torch.float32, device=dev)
    eng._pb_xp = torch.empty(eng._pb_max_rows * (4096 // 2), dtype=torch.uint32, device=dev)
    eng._pb_part = torch.empty(16 * 4096, dtype=torch.float32, device=dev)
    eng._pb_out = {}
    eng.scan = dict(
        layer_to_moe={0: 0},
        rates_of_layer=np.zeros((1, N_EXPERTS), dtype=np.int32),
        combos=[dict(w1=dict(M=4096, N=768, sk1=1, grid1=8, sk8=1, grid8=8),
                     w2=dict(M=768, N=4096, sk1=1, grid1=8, sk8=1, grid8=8))])
    return eng


def _make_layer(eng, entries, M1=4096, N1=768, M2=768, N2=4096):
    """entries: list of (rate, packed1, su1, sv1, delta1, packed2, su2, sv2, delta2)."""
    from welq.engine.nemochonk_engine import N_EXPERTS
    from welq.codebooks.col256 import cfg, rate_n_lut
    from welq.quant.moe_quant import choose_blk
    exp = dict(
        su1=torch.zeros(N_EXPERTS, M1, device=eng.dev),
        sv1=torch.zeros(N_EXPERTS, N1, device=eng.dev),
        su2=torch.zeros(N_EXPERTS, M2, device=eng.dev),
        sv2=torch.zeros(N_EXPERTS, N2, device=eng.dev),
        k1=np.zeros(N_EXPERTS, dtype=np.int32), L1=np.zeros(N_EXPERTS, dtype=np.int32),
        nl1=np.zeros(N_EXPERTS, dtype=np.int32), logn1=np.zeros(N_EXPERTS, dtype=np.int32),
        k2=np.zeros(N_EXPERTS, dtype=np.int32), L2=np.zeros(N_EXPERTS, dtype=np.int32),
        nl2=np.zeros(N_EXPERTS, dtype=np.int32), logn2=np.zeros(N_EXPERTS, dtype=np.int32),
        blk1=np.full(N_EXPERTS, choose_blk(N1), dtype=np.int32),
        blk2=np.full(N_EXPERTS, choose_blk(N2), dtype=np.int32),
        gid={'w1': [None] * N_EXPERTS, 'w2': [None] * N_EXPERTS},
        gpu={'w1': {}, 'w2': {}})
    packed1, packed2 = {}, {}
    for eid, ent in enumerate(entries):
        rate, p1, su1, sv1, d1, p2, su2, sv2, d2 = ent
        k = cfg(rate)['k']; L = cfg(rate)['L']; nl = rate_n_lut(rate)
        logn = 7 if nl == 128 else 10
        exp['su1'][eid] = su1 * d1; exp['sv1'][eid] = sv1
        exp['su2'][eid] = su2 * d2; exp['sv2'][eid] = sv2
        exp['k1'][eid] = k; exp['L1'][eid] = L; exp['nl1'][eid] = nl; exp['logn1'][eid] = logn
        exp['k2'][eid] = k; exp['L2'][eid] = L; exp['nl2'][eid] = nl; exp['logn2'][eid] = logn
        packed1[eid] = p1; packed2[eid] = p2
    return {'L': 0, 'exp': exp}, packed1, packed2


def _decode_ref(packed, su, sv, delta, M, N, k, L, nl, dev):
    from welq.quant.nemochonk_packed import decode_welq_packed_float
    return decode_welq_packed_float(
        packed.cpu(), su.reshape(1, -1).cpu(), sv.reshape(1, -1).cpu(),
        torch.tensor([float(delta)]).cpu(), M, N, k, L, nl, device=dev)[0]


@pytest.mark.gpu
def test_nemo_high_bpw_gpu_mixed_decode_mr_prefill():
    if os.environ.get('WELQ_SKIP_GPU') == '1' or os.environ.get('WELQ_BUILD_BUSY') == '1':
        pytest.skip('gpu busy / WELQ_SKIP_GPU=1')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from welq.quant.moe_quant import choose_blk, had_cols_block
    from welq.codebooks.col256 import cfg, rate_n_lut
    from welq.kernels.col256_gemv import get_gemv_ext
    from welq.quant.nemochonk_packed import decode_welq_packed_float
    dev = torch.device('cuda:0')
    torch.manual_seed(157)
    M1, N1 = 4096, 768
    M2, N2 = 768, 4096
    SCALE = 0.25
    eng = _mock_engine(dev)
    entries = []
    refs = []
    for rate in RATES:
        k = cfg(rate)['k']; L = cfg(rate)['L']; nl = rate_n_lut(rate)
        nt1, ncg1 = M1 // 256, N1 // 8
        nt2, ncg2 = M2 // 256, N2 // 8
        p1 = torch.randint(0, 2 ** 30, (1, nt1, ncg1, 32, k), device=dev,
                           dtype=torch.int64).to(torch.uint32)
        p2 = torch.randint(0, 2 ** 30, (1, nt2, ncg2, 32, k), device=dev,
                           dtype=torch.int64).to(torch.uint32)
        su1 = (torch.rand(M1, device=dev) * 0.5 + 0.5) * SCALE
        sv1 = (torch.rand(N1, device=dev) * 0.5 + 0.5) * SCALE
        su2 = (torch.rand(M2, device=dev) * 0.5 + 0.5) * SCALE
        sv2 = (torch.rand(N2, device=dev) * 0.5 + 0.5) * SCALE
        d1 = torch.rand(1, device=dev) * 0.4 + 0.8
        d2 = torch.rand(1, device=dev) * 0.4 + 0.8
        W1 = _decode_ref(p1, su1, sv1, float(d1), M1, N1, k, L, nl, dev)
        W2 = _decode_ref(p2, su2, sv2, float(d2), M2, N2, k, L, nl, dev)
        refs.append((W1, W2))
        entries.append((rate, p1, su1, sv1, d1, p2, su2, sv2, d2))
    lay, pk1, pk2 = _make_layer(eng, entries)
    # ---- M=1 engine _expert_gemv parity for every rate ----
    for e, rate in enumerate(RATES):
        x1 = torch.randn(1, N1, device=dev) * 0.2
        pv1 = pk1[e].permute(0, 1, 2, 4, 3).contiguous()[0]
        y1 = eng._expert_gemv(lay, 'w1', e, x1, packed_view=pv1)
        yr1 = x1 @ refs[e][0].T
        md = float((y1 - yr1).abs().max())
        cos = float(torch.nn.functional.cosine_similarity(y1.flatten(), yr1.flatten(), dim=0))
        assert md <= 1e-4 and cos >= 0.99999, (rate, 'w1 M=1', md, cos)
        # MR verify M=2..8 through engine (fp32 high path for k>=7, native low MR otherwise)
        for mr in (2, 4, 8):
            xb = torch.randn(mr, N1, device=dev) * 0.2
            yb = eng._expert_gemv(lay, 'w1', e, xb, packed_view=pv1)
            ybr = xb @ refs[e][0].T
            cos = float(torch.nn.functional.cosine_similarity(yb.flatten(), ybr.flatten(), dim=0))
            md = float((yb - ybr).abs().max())
            assert cos >= 0.99999, (rate, 'w1', mr, cos)
            if rate >= 3.5:
                assert md <= 1e-4, (rate, 'w1', mr, md)
    # ---- mixed-rate full MoE layer single-token decode via row_batched_all low+high ----
    E = len(RATES)
    desc = torch.zeros((E, 16), dtype=torch.int64)
    sign1 = _signs(M1, dev); sign2 = _signs(M2, dev)
    din1 = _signs(N1, dev)
    blk1, blk2 = choose_blk(N1), choose_blk(N2)
    x = torch.randn(N1, device=dev) * 0.2
    xrot1 = torch.empty(N1, device=dev)
    eng.ext.prewht_sign(x.contiguous(), din1, xrot1, 1, N1, blk1)
    part1 = [torch.empty(M1, device=dev) for _ in range(E)]
    hout = [torch.empty(M1, device=dev) for _ in range(E)]
    x2 = torch.empty(E, N2, device=dev)
    part2 = [torch.empty(M2, device=dev) for _ in range(E)]
    yout = [torch.empty(M2, device=dev) for _ in range(E)]
    pkp1 = [pk1[e].permute(0, 1, 2, 4, 3).contiguous()[0] for e in range(E)]
    pkp2 = [pk2[e].permute(0, 1, 2, 4, 3).contiguous()[0] for e in range(E)]
    keep = []
    for e, ent in enumerate(entries):
        rate, p1, su1, sv1, d1, p2, su2, sv2, d2 = ent
        k = cfg(rate)['k']; L = cfg(rate)['L']; nl = rate_n_lut(rate)
        logn = 7 if nl == 128 else 10
        meta = int(k | (L << 4) | (logn << 8) | (1 << 16))
        su1s = (su1 * d1).contiguous(); su2s = (su2 * d2).contiguous()
        keep += [su1s, su2s]
        desc[e, 0] = pkp1[e].data_ptr(); desc[e, 1] = sv1.data_ptr()
        desc[e, 2] = xrot1.data_ptr(); desc[e, 3] = part1[e].data_ptr()
        desc[e, 4] = su1s.data_ptr(); desc[e, 5] = sign1.data_ptr()
        desc[e, 6] = hout[e].data_ptr(); desc[e, 7] = meta
        desc[e, 8] = pkp2[e].data_ptr(); desc[e, 9] = sv2.data_ptr()
        desc[e, 10] = x2[e].data_ptr(); desc[e, 11] = part2[e].data_ptr()
        desc[e, 12] = su2s.data_ptr(); desc[e, 13] = sign2.data_ptr()
        desc[e, 14] = yout[e].data_ptr(); desc[e, 15] = meta
    desc_dev = desc.to(dev).contiguous()
    t7 = eng.tabs_direct[128]; t10 = eng.tabs_direct[1024]
    eng.ext.nemo_lds64_row_batched_all_low(desc_dev, 0, E, M1, N1, 8, t7, t10)
    eng.ext.nemo_lds64_row_batched_all_high(desc_dev, 0, E, M1, N1, 8)
    clamp = 2.0
    eng.ext.nemo_lds64_w1_epi_batched_all(desc_dev, E, M1, clamp)
    eng.ext.prewht_batched_w2(desc_dev, E, sign1, N2, 2048)
    eng.ext.nemo_lds64_row_batched_all_low(desc_dev, 8, E, M2, N2, 8, t7, t10)
    eng.ext.nemo_lds64_row_batched_all_high(desc_dev, 8, E, M2, N2, 8)
    eng.ext.nemo_lds64_w2_epi_batched_all(desc_dev, E, M2)
    torch.cuda.synchronize()
    for e, rate in enumerate(RATES):
        W1, W2 = refs[e]
        h_lin = W1 @ x
        z = clamp * torch.tanh(h_lin / clamp)
        h_ref = torch.relu(z) ** 2
        y_ref = W2 @ h_ref
        dh = float((hout[e] - h_ref).abs().max())
        dy = float((yout[e] - y_ref).abs().max())
        ch = float(torch.nn.functional.cosine_similarity(hout[e], h_ref, dim=0))
        cy = float(torch.nn.functional.cosine_similarity(yout[e], y_ref, dim=0))
        assert dh <= 1e-4 and ch >= 0.99999, (rate, 'w1 act', dh, ch)
        assert dy <= 1e-4 and cy >= 0.99999, (rate, 'w2 out', dy, cy)
    # ---- prefill dequant parity (pair hi+lo reconstructs FP32 W_mid^T) ----
    gemv = get_gemv_ext(1 << 10)
    mag7 = _u16_lut(128, dev); mag10 = _u16_lut(1024, dev)
    cls_map = {2.5: 1, 3.0: 2, 3.5: 4, 4.0: 3}
    for shape, M, N, pks in (('w1', M1, N1, pk1), ('w2', M2, N2, pk2)):
        nt, ncg = M // 256, N // 8
        flat, offs, cur = [], [], 0
        pks_perm = []
        for e, ent in enumerate(entries):
            rate = ent[0]
            k = cfg(rate)['k']
            q = pks[e].permute(0, 1, 2, 4, 3).contiguous().reshape(-1)
            pks_perm.append(q)
            offs.append(cur); cur += q.numel()
        base = torch.cat(pks_perm).contiguous()
        word_offs = torch.tensor(offs, device=dev, dtype=torch.int64)
        eids_t = torch.arange(E, device=dev, dtype=torch.int64)
        cls_t = torch.tensor([cls_map[r] for r in RATES], device=dev, dtype=torch.int32)
        if shape == 'w1':
            su_all = torch.stack([ent[2] * ent[4] for ent in entries]).contiguous()
            sv_all = torch.stack([ent[3] for ent in entries]).contiguous()
            dout = _signs(M1, dev)
        else:
            su_all = torch.stack([ent[6] * ent[8] for ent in entries]).contiguous()
            sv_all = torch.stack([ent[7] for ent in entries]).contiguous()
            dout = _signs(M2, dev)
        outT = torch.empty(E, N, M, dtype=torch.uint16, device=dev)
        outlo = torch.empty_like(outT)
        gemv.prefill_dequant_experts(base, word_offs, su_all, sv_all, eids_t, cls_t,
                                     dout, outT, outlo, mag7, mag10, M, N, E, True)
        torch.cuda.synchronize()
        din = _signs(N, dev); blk = choose_blk(N)
        for e, rate in enumerate(RATES):
            k = cfg(rate)['k']; L = cfg(rate)['L']; nl = rate_n_lut(rate)
            ent = entries[e]
            p = ent[1] if shape == 'w1' else ent[5]
            su = ent[2] if shape == 'w1' else ent[6]
            sv = ent[3] if shape == 'w1' else ent[7]
            dlt = ent[4] if shape == 'w1' else ent[8]
            W = decode_welq_packed_float(p.cpu(), su.reshape(1, -1).cpu(),
                                         sv.reshape(1, -1).cpu(), dlt.cpu(),
                                         M, N, k, L, nl, device=dev)
            Wmid = had_cols_block(W / din[None, None, :], blk)
            y = outT[e].view(torch.float16).float() + outlo[e].view(torch.float16).float()
            yr = Wmid[0].T
            md = float((y - yr).abs().max())
            cos = float(torch.nn.functional.cosine_similarity(y.flatten(), yr.flatten(), dim=0))
            assert md <= 1e-4 and cos >= 0.99999, (shape, rate, 'prefill dq', md, cos)


@pytest.mark.gpu
def test_nemo_high_bpw_v146_zero_regression_gate():
    """Optional heavy frozen-v146 K0 speed + 64-token parity gate (WELQ_RUN_V146_REGRESSION=1)."""
    if os.environ.get('WELQ_RUN_V146_REGRESSION') != '1':
        pytest.skip('set WELQ_RUN_V146_REGRESSION=1 to run full frozen v146 regression gate')
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    ck = ROOT / FORB / (FORB + '146') / 'work' / 'welq_nemochonk_v146'
    if not ck.exists():
        pytest.skip('frozen v146 checkpoint missing')
    eng = NemoChonkEngine(ck, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    tok = AutoTokenizer.from_pretrained(str(ck), trust_remote_code=True)
    base_ids = tok('The capital of France is', add_special_tokens=False)['input_ids']
    logits, _ = eng.prefill_layer_major(base_ids)
    cur = int(logits.argmax().item())
    for _ in range(8):
        eng.step(cur); cur = eng.get_argmax()
    logits, _ = eng.prefill_layer_major(base_ids)
    cur = int(logits.argmax().item())
    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
    t0 = torch.cuda.Event(enable_timing=True)
    import time
    st = time.time(); ev0.record()
    gen = []
    for _ in range(128):
        gen.append(cur); eng.step(cur); cur = eng.get_argmax()
    ev1.record(); torch.cuda.synchronize(); wall = time.time() - st
    tok_s = 128 / max(wall, 1e-9)
    assert tok_s >= 89.5, tok_s
    full = list(base_ids) + gen[:64]
    eng_logits = eng.logits_for_ids(full)
    if getattr(eng, 'offload', None) is not None:
        eng.offload.close(); eng.offload = None
        torch.cuda.empty_cache()
    ref_logits = eng.forward_fp32_reference(full)
    em = int(eng_logits[:len(base_ids) + 64].argmax(-1).eq(ref_logits.argmax(-1)).sum().item())
    # compare only generated positions: prompt tokens are context, generated token matches
    e_np = eng_logits.float().cpu().numpy(); r_np = ref_logits.float().cpu().numpy()
    matches = 0
    for k in range(64):
        p = len(base_ids) - 1 + k
        if int(e_np[p].argmax()) == int(r_np[p].argmax()) == int(gen[k]):
            matches += 1
        a = e_np[p]; b = r_np[p]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        assert cos >= 0.99995, (k, cos)
    assert matches == 64, matches
    eng.close()
