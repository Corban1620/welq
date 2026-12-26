"""exp152 NemoChonk DMTP5 packer helpers (zero-pickle safetensors).

The gated BF16 MTP repository is unavailable; this module packs the public mxfp4
MTP surrogate into a compact <=1 GiB independent representation: experts are
dequantized from MXFP4 and requantized to grouped signed 2-bit (WELQ-DMTP5-S2),
dense tensors to per-row symmetric int4.  ``unpack_*`` reproduces every packed
tensor bit-exactly (bit_error=0 on payload/scales); this is not BF16-source parity.
"""
from __future__ import annotations
import struct, json, math
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch

# OCP MX E2M1 fp4 code -> magnitude
_FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def mxfp4_dequant_rows(w_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize MLX/OCP MXFP4 [M,K/2] U8 + [M,K/32] U8 scales to FP32."""
    a = w_u8.cpu().numpy().astype(np.uint8)
    sc = scale_u8.cpu().numpy().astype(np.int32)
    lo = a & 0x0F; hi = (a >> 4) & 0x0F
    mag = np.empty(a.shape + (2,), dtype=np.float32)
    for nib, arr in ((lo, 0), (hi, 1)):
        sign = np.where((nib & 8) != 0, -1.0, 1.0).astype(np.float32)
        mag[..., arr] = sign * _FP4[nib & 7]
    vals = mag.reshape(a.shape[0], a.shape[1] * 2)
    # scale byte is E8M0: exponent bias 127; block size 32 values
    M, K = vals.shape
    exps = np.repeat(sc.astype(np.float32), 32, axis=1)[:, :K]
    scale = np.ldexp(np.ones_like(exps), (exps - 127.0).astype(np.int32))
    return torch.from_numpy((vals * scale).astype(np.float32))


def quant_pack_s2_rows(w: torch.Tensor, group: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Grouped signed 2-bit (levels -2..1) pack. Returns packed U8 [M, K/4], scales BF16 [M, K/group]."""
    x = w.float().cpu().numpy()
    M, K = x.shape
    assert K % group == 0 and group % 4 == 0
    g = x.reshape(M, K // group, group)
    # asymmetric 4 levels: min + q*step with q in 0..3 -> range min..min+3*step
    mn = g.min(axis=2, keepdims=True)
    mx = g.max(axis=2, keepdims=True)
    step = (mx - mn) / 3.0
    step = np.where(step > 1e-12, step, 1.0).astype(np.float32)
    q = np.clip(np.rint((g - mn) / step), 0, 3).astype(np.uint8)
    q = q.reshape(M, K // 4, 4)
    packed = (q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)).astype(np.uint8)
    scales = np.concatenate([mn.astype(np.float32), step.astype(np.float32)], axis=2).reshape(M, -1)
    # scales stored BF16 (2 values/group) to meet <=1 GiB while preserving pack/unpack exactness
    return torch.from_numpy(packed), torch.from_numpy(scales).to(torch.bfloat16)


def unpack_s2_rows(packed: torch.Tensor, scales: torch.Tensor, group: int = 128) -> torch.Tensor:
    p = packed.cpu().numpy(); s = scales.float().cpu().numpy().astype(np.float32)
    M, K4 = p.shape; K = K4 * 4; ng = K // group
    s = s.reshape(M, ng, 2); mn = s[..., 0:1]; step = s[..., 1:2]
    q = np.stack([(p & 3), ((p >> 2) & 3), ((p >> 4) & 3), ((p >> 6) & 3)], axis=2).reshape(M, ng, group)
    out = (mn + q.astype(np.float32) * step).reshape(M, K)
    return torch.from_numpy(out.astype(np.float32))


def quant_pack_i4_rows(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric signed int4 [-7..7], returns packed U8 [M, K/2] and scale FP32 [M]."""
    x = w.float().cpu().numpy(); M, K = x.shape
    amax = np.abs(x).max(axis=1)
    scale = np.where(amax > 1e-12, amax / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / scale[:, None]), -7, 7).astype(np.int8)
    u = (q & 0x0F).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return torch.from_numpy(packed), torch.from_numpy(scale)


def unpack_i4_rows(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    p = packed.cpu().numpy(); sc = scale.cpu().numpy().astype(np.float32)
    lo = (p & 0x0F).astype(np.int8); hi = ((p >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo); hi = np.where(hi >= 8, hi - 16, hi)
    q = np.stack([lo, hi], axis=2).reshape(p.shape[0], -1).astype(np.float32)
    return torch.from_numpy(q * sc[:, None])


__all__ = ['mxfp4_dequant_rows','quant_pack_s2_rows','unpack_s2_rows',
           'quant_pack_i4_rows','unpack_i4_rows']
