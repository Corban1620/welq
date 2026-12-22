"""Tiered SPARSE INT4 KV storage for long-context Qwen4 engine (exp145).

Host pinned arena (hipHostMalloc via offload_ops.PinnedArena) holds the logical
per-QSA-layer K/V + per-group-32 scales.  ROCm gfx1201 fine-grained mapped host
memory lets the existing decode/verify/prefill QSA kernels address the pinned
tensors directly; optional GPU sink/recent + <=12 MiB staging buffers are
managed separately by the engine.
"""
from __future__ import annotations
import numpy as np
import torch


class TieredKVHost:
    def __init__(self, max_ctx: int, kv_mode: int, device=None):
        from welq.engine.offload.hip_ext import PinnedArena
        self.max_ctx = int(max_ctx)
        self.kv_mode = int(kv_mode)
        self.device = torch.device(device) if device is not None else torch.device('cuda:0')
        self._arenas = []
        self._views = {}
        self.total_bytes = 0
        self._PinnedArena = PinnedArena

    def _tensors_for_layer(self):
        L = self.max_ctx
        mode = self.kv_mode
        d = 128 if mode == 3 else 256
        kv_dt = {0: np.float32, 1: np.int16, 2: np.uint8, 3: np.uint8}[mode]
        sc_shape = (L, 2, 8) if mode == 3 else (L, 2)
        specs = [
            ('kcache', (L, 2, d), kv_dt),
            ('vcache', (L, 2, d), kv_dt),
            ('kscale', sc_shape, np.float16),
            ('vscale', sc_shape, np.float16),
        ]
        return specs

    def layer_tensors(self, layer_id):
        if layer_id in self._views:
            return self._views[layer_id]
        specs = self._tensors_for_layer()
        align = 4096
        offs = {}
        total = 0
        for name, shape, dt in specs:
            nb = int(np.prod(shape)) * np.dtype(dt).itemsize
            total = (total + align - 1) // align * align
            offs[name] = (total, nb, shape, dt)
            total += nb
        total = (total + align - 1) // align * align
        arena = self._PinnedArena(total)
        self._arenas.append(arena)
        out = {}
        for name, shape, dt in specs:
            off, nb, shape, dt = offs[name]
            arr = arena.np[off:off + nb].view(dt).reshape(shape)
            out[name] = torch.from_numpy(arr)
        self._views[layer_id] = out
        self.total_bytes += total
        return out


_TIER_EXT = None


def get_tiered_ext():
    global _TIER_EXT
    if _TIER_EXT is None:
        import os
        from pathlib import Path
        from torch.utils.cpp_extension import load
        root = Path(__file__).resolve().parents[2]
        bd = Path(os.environ.get('WELQ_TIERED_BUILD', str(root / '.welq_build' / 'tiered_kv')))
        bd.mkdir(parents=True, exist_ok=True)
        _TIER_EXT = load(name='tiered_kv', sources=[str(root / 'welq/kernels/tiered_kv.hip')],
                         extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
                         build_directory=str(bd), verbose=False)
    return _TIER_EXT


class TieredKVStage:
    """<=12 MiB reusable GPU staging for QSA top-2048 sparse INT4 rows.

    Row capacity = 8 * 2051 tokens (verify M=8); each row stores 2x128 uint8 K/V
    + 2x8 fp16 scales = 576 B -> 9.46 MB (9.02 MiB), under the 12 MiB ceiling.
    """
    MAX_M = 8
    ROW = 2051

    def __init__(self, device):
        import torch as _torch
        self.device = _torch.device(device)
        dev = self.device
        rows = self.MAX_M * self.ROW
        self.k = _torch.empty((rows, 2, 128), dtype=_torch.uint8, device=dev)
        self.v = _torch.empty((rows, 2, 128), dtype=_torch.uint8, device=dev)
        self.ks = _torch.empty((rows, 2, 8), dtype=_torch.float16, device=dev)
        self.vs = _torch.empty((rows, 2, 8), dtype=_torch.float16, device=dev)
        self.bytes = rows * (256 + 256 + 32 + 32)
        assert self.bytes <= 12 * 1024 * 1024, self.bytes
        self.sel_seq1 = _torch.arange(self.ROW, dtype=_torch.int32, device=dev)
        selm = (_torch.arange(self.MAX_M, dtype=_torch.int32, device=dev).view(-1, 1) * self.ROW
                + _torch.arange(self.ROW, dtype=_torch.int32, device=dev).view(1, -1)).contiguous()
        self.sel_seq_m = selm
        self.ext = get_tiered_ext()

    def stage_single(self, src_tensors, sel, pos_buf):
        sk, sv, sks, svs = src_tensors
        self.ext.stage_single(self.k, self.v, self.ks, self.vs, sk, sv, sks, svs, sel, pos_buf)
        return self.k, self.v, self.ks, self.vs, self.sel_seq1

    def stage_multi(self, src_tensors, sel_m, pos_m, M):
        sk, sv, sks, svs = src_tensors
        self.ext.stage_multi(self.k, self.v, self.ks, self.vs, sk, sv, sks, svs,
                             sel_m, pos_m, int(M), self.ROW)
        return (self.k[:int(M) * self.ROW], self.v[:int(M) * self.ROW],
                self.ks[:int(M) * self.ROW], self.vs[:int(M) * self.ROW],
                self.sel_seq_m[:int(M)])
