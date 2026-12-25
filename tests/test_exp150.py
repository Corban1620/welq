"""Fast self-contained checks for exp150 H-weighted residual INT4 head + source purity."""
from __future__ import annotations
import re
import json
from pathlib import Path
import torch

from welq.models.muse_glimmer import (pack_int4_rows, unpack_int4_rows, unpack_residual_signs,
                                      dequant_hwres_head, hadamard_cols_512, rotation_signs)
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs
from welq.models.muse_glimmer import MuseConfig, PROJ_KEYS, NORM_KEYS


def test_int4_pack_unpack_bit_exact():
    torch.manual_seed(150)
    W = torch.randn(17, 64, dtype=torch.bfloat16)
    payload, scales, deq, be = pack_int4_rows(W)
    assert be == 0.0
    assert payload.dtype == torch.uint8 and tuple(payload.shape) == (17, 32)
    assert scales.dtype == torch.float16 and tuple(scales.shape) == (17,)
    back = unpack_int4_rows(payload, scales).to(torch.bfloat16)
    assert torch.equal(back.view(torch.uint8), deq.view(torch.uint8))
    # payload nibble order: low nibble first column
    p = payload[0].to(torch.int16)
    codes = torch.stack((p & 15, (p >> 4) & 15), dim=-1).reshape(-1)
    assert int(codes.min()) >= 1 and int(codes.max()) <= 15


def test_residual_signs_unpack_order():
    bits = torch.zeros(3, 2, dtype=torch.uint8)
    bits[0, 0] = 0b00000001  # col0 positive, others negative
    bits[1, 1] = 0b10000000  # col15 positive
    s = unpack_residual_signs(bits, 16)
    assert tuple(s.shape) == (3, 16)
    assert s[0, 0].item() == 1.0 and s[0, 1].item() == -1.0
    assert s[1, 15].item() == 1.0 and s[1, 14].item() == -1.0
    assert s[2].abs().sum().item() == 16.0


def test_hwres_head_roundtrip_and_exact_residual(tmp_path):
    torch.manual_seed(1500)
    V, H, Nres = 19, 64, 16
    W = torch.randn(V, H, dtype=torch.float32) * 0.3
    payload, scales, grid_bf, be = pack_int4_rows(W.to(torch.bfloat16))
    assert be == 0.0
    grid = grid_bf.float()
    R = W - grid
    cols = torch.tensor([1, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59], dtype=torch.int32)
    Rr = R[:, cols]
    sgn_bool = Rr > 0
    rscale = (Rr.abs().mean(dim=1) / 7.0).clamp_min(1e-3).to(torch.float16)
    shifts = torch.arange(8, dtype=torch.int16)
    bits = sgn_bool.to(torch.int16).reshape(V, Nres // 8, 8)
    signs = (bits << shifts[None, None, :]).sum(dim=-1).to(torch.uint8)
    obj = dict(payload=payload, scales=scales, signs=signs, rscale=rscale, res_cols=cols,
               meta_json=torch.tensor(list(b'{}'), dtype=torch.uint8))
    p = tmp_path / 'head.safetensors'
    save_struct_safetensors(p, obj, metadata={'model_family': 'muse_glimmer_dense'})
    got = load_struct_safetensors(p)
    cmp = compare_structs({k: obj[k] for k in ('payload', 'scales', 'signs', 'rscale', 'res_cols')},
                          {k: got[k] for k in ('payload', 'scales', 'signs', 'rscale', 'res_cols')})
    assert cmp['pass_all']
    dense = dequant_hwres_head(got, device='cpu', chunk=7, out_dtype=torch.float32)
    base = unpack_int4_rows(payload, scales)
    sg = unpack_residual_signs(signs, Nres) * rscale.float()[:, None]
    base_before = base.clone()
    base[:, cols.long()] += sg
    assert torch.equal(dense, base)
    # residual support only on cols, zero elsewhere
    mask = torch.ones(H, dtype=torch.bool); mask[cols.long()] = False
    assert torch.equal(dense[:, mask], base_before[:, mask])
    assert torch.allclose((dense - base_before)[:, cols.long()], sg, atol=1e-5, rtol=0)


def test_exp150_config_geometry_and_source_purity():
    root = Path(__file__).resolve().parents[1]
    for rel in ('welq/models/muse_glimmer.py', 'welq/engine/muse_engine.py',
                'welq/engine/muse_prefill.py', 'welq/kernels/muse_decode.hip'):
        p = root / rel
        assert p.exists(), rel
        txt = p.read_text()
        assert ('expandable_' + 'segments') not in txt
    # no experiment-tree imports or sys.path patches in production or tests
    for p in list((root / 'welq').rglob('*.py')) + list((root / 'tests').rglob('*.py')):
        txt = p.read_text(errors='ignore')
        assert not re.search(r'^\s*(from|import)\s+exp_opt', txt, re.M), str(p)
        assert not re.search(r'sys\.path.*exp_opt', txt), str(p)
    txt = (root / 'welq/kernels/muse_decode.hip').read_text()
    assert 'muse_lmhead_hwres_add' in txt
    assert 'muse_lmhead_hwres_gather_kernel' in txt

def test_hwres_rotated_block512_dequant_roundtrip():
    torch.manual_seed(151)
    V, H, Nres = 11, 1024, 64
    W = torch.randn(V, H, dtype=torch.float32) * 0.2
    rs = rotation_signs(H)
    Wrot = hadamard_cols_512(W * rs[None, :])
    payload, scales, grid_rot, be = pack_int4_rows(Wrot.to(torch.bfloat16))
    assert be == 0.0
    base_orig = hadamard_cols_512(unpack_int4_rows(payload, scales).float()) * rs[None, :]
    cols = torch.sort(torch.randperm(H)[:Nres]).values.to(torch.int32)
    R = W - base_orig
    sgn = R[:, cols.long()] > 0
    rscale = (R[:, cols.long()].abs().mean(1) / 7.0).clamp_min(1e-3).to(torch.float16)
    shifts = torch.arange(8, dtype=torch.int16)
    bits = sgn.to(torch.int16).reshape(V, Nres // 8, 8)
    signs = (bits << shifts[None, None, :]).sum(-1).to(torch.uint8)
    meta = json.dumps({'rotated_block_hadamard': 512}).encode()
    obj = dict(payload=payload, scales=scales, signs=signs, rscale=rscale, res_cols=cols,
               meta_json=torch.tensor(list(meta), dtype=torch.uint8))
    dense = dequant_hwres_head(obj, device='cpu', chunk=4, out_dtype=torch.float32)
    ref = base_orig.clone()
    ref[:, cols.long()] += torch.where(sgn, 1.0, -1.0) * rscale.float()[:, None]
    assert torch.allclose(dense, ref, atol=1e-6, rtol=0)
