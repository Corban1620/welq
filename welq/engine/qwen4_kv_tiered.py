"""Tiered SPARSE INT4 KV storage for long-context Qwen4 engine (exp145).

Host pinned arena (hipHostMalloc via offload_ops.PinnedArena) holds the logical
per-QSA-layer K/V + per-group-32 scales.  ROCm gfx1201 fine-grained mapped host
memory lets the existing decode/verify/prefill QSA kernels address the pinned
tensors directly; optional GPU sink/recent + <=12 MiB staging buffers are
managed separately by the engine.
"""
from __future__ import annotations
import math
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

    def stage_single_mirror(self, tier, sel, pos_buf, stats):
        gk, gv, gks, gvs = tier['gpu_k'], tier['gpu_v'], tier['gpu_ks'], tier['gpu_vs']
        hk, hv, hks, hvs = tier['host_k'], tier['host_v'], tier['host_ks'], tier['host_vs']
        self.ext.stage_single_mirror(self.k, self.v, self.ks, self.vs,
                                     gk, gv, gks, gvs, hk, hv, hks, hvs,
                                     sel, pos_buf, int(tier['sink']), int(tier['ring']),
                                     int(tier['max_ctx']), stats)
        return self.k, self.v, self.ks, self.vs, self.sel_seq1

    def stage_multi_mirror(self, tier, sel_m, pos_m, M, stats):
        gk, gv, gks, gvs = tier['gpu_k'], tier['gpu_v'], tier['gpu_ks'], tier['gpu_vs']
        hk, hv, hks, hvs = tier['host_k'], tier['host_v'], tier['host_ks'], tier['host_vs']
        self.ext.stage_multi_mirror(self.k, self.v, self.ks, self.vs,
                                    gk, gv, gks, gvs, hk, hv, hks, hvs,
                                    sel_m, pos_m, int(M), self.ROW,
                                    int(tier['sink']), int(tier['ring']),
                                    int(tier['max_ctx']), stats)
        return (self.k[:int(M) * self.ROW], self.v[:int(M) * self.ROW],
                self.ks[:int(M) * self.ROW], self.vs[:int(M) * self.ROW],
                self.sel_seq_m[:int(M)])


class TieredKVMirror:
    """True two-tier INT4 KV: VRAM sink+recent mirror + compact pinned-host middle.

    GPU layout per QSA layer: rows [0..sink) are the protected initial attention sinks;
    rows [sink..sink+ring) form a ring holding the most-recent `ring` tokens.  Tokens
    that age out of the ring are copied to the compact host arena at slot tok-sink,
    which stores only the evicted older middle (max_ctx - sink - ring rows).
    """
    def __init__(self, max_ctx: int, kv_mode: int, device=None, vram_fraction: float = 0.5):
        assert int(kv_mode) == 3, 'TieredKVMirror is the INT4 (kv_mode=3) mirror'
        self.max_ctx = int(max_ctx)
        self.kv_mode = int(kv_mode)
        self.device = torch.device(device) if device is not None else torch.device('cuda:0')
        self.sink = min(256, max(1, self.max_ctx // 8))
        ring = int(math.floor(self.max_ctx * float(vram_fraction)))
        ring = max(1, min(self.max_ctx - self.sink, ring))
        self.ring = int(ring)
        self.host_cap = max(0, self.max_ctx - self.sink - self.ring)
        self._arenas = []
        self._layers = {}
        self.gpu_bytes = 0
        self.host_bytes = 0
        from welq.engine.offload.hip_ext import PinnedArena
        self._PinnedArena = PinnedArena

    @property
    def total_bytes(self):
        return self.gpu_bytes + self.host_bytes

    def layer_tensors(self, layer_id):
        if layer_id in self._layers:
            return self._layers[layer_id]
        S = self.sink; R = self.ring; cap = S + R; H = self.host_cap
        dev = self.device
        gpu_k = torch.empty((cap, 2, 128), dtype=torch.uint8, device=dev)
        gpu_v = torch.empty((cap, 2, 128), dtype=torch.uint8, device=dev)
        gpu_ks = torch.empty((cap, 2, 8), dtype=torch.float16, device=dev)
        gpu_vs = torch.empty((cap, 2, 8), dtype=torch.float16, device=dev)
        specs = [('host_k', (H, 2, 128), np.uint8),
                 ('host_v', (H, 2, 128), np.uint8),
                 ('host_ks', (H, 2, 8), np.float16),
                 ('host_vs', (H, 2, 8), np.float16)]
        align = 4096; offs = {}; total = 0
        for name, shape, dt in specs:
            nb = int(np.prod(shape)) * np.dtype(dt).itemsize
            total = (total + align - 1) // align * align
            offs[name] = (total, nb, shape, dt)
            total += nb
        total = (total + align - 1) // align * align
        arena = self._PinnedArena(total) if total > 0 else None
        if arena is not None:
            self._arenas.append(arena)
        host = {}
        for name, shape, dt in specs:
            if arena is None or H == 0:
                host[name] = torch.empty(shape, dtype=torch.float16 if dt is np.float16 else torch.uint8)
            else:
                off, nb, shape, dt = offs[name]
                arr = arena.np[off:off + nb].view(dt).reshape(shape)
                host[name] = torch.from_numpy(arr)
                if dt is np.float16:
                    host[name] = host[name].to(torch.float16)
        tier = dict(gpu_k=gpu_k, gpu_v=gpu_v, gpu_ks=gpu_ks, gpu_vs=gpu_vs,
                    host_k=host['host_k'], host_v=host['host_v'],
                    host_ks=host['host_ks'], host_vs=host['host_vs'],
                    sink=S, ring=R, max_ctx=self.max_ctx, host_cap=H,
                    device=dev, arena=arena)
        self._layers[layer_id] = tier
        self.gpu_bytes += (gpu_k.numel() + gpu_v.numel() + gpu_ks.numel() * 2 + gpu_vs.numel() * 2)
        self.host_bytes += total
        return tier

    @torch.no_grad()
    def reset_gpu(self):
        for t in self._layers.values():
            t['gpu_k'].zero_(); t['gpu_v'].zero_()
            t['gpu_ks'].zero_(); t['gpu_vs'].zero_()

    @torch.no_grad()
    def write_chunk(self, tier, pk, pv, sk, sv, c0, c1):
        """Write packed INT4 chunk [c0,c1) to GPU ring; evict aged rows to host."""
        c0 = int(c0); c1 = int(c1)
        if c1 <= c0:
            return
        S = int(tier['sink']); R = int(tier['ring']); dev = tier['device']
        gk, gv, gks, gvs = tier['gpu_k'], tier['gpu_v'], tier['gpu_ks'], tier['gpu_vs']
        hk, hv, hks, hvs = tier['host_k'], tier['host_v'], tier['host_ks'], tier['host_vs']
        pk = pk.contiguous(); pv = pv.contiguous()
        sk = sk.contiguous().to(torch.float16); sv = sv.contiguous().to(torch.float16)
        # Split long attention chunks into <=R subchunks so ring eviction is ordered.
        step = max(1, R)
        for s0 in range(c0, c1, step):
            s1 = min(c1, s0 + step)
            pk_s = pk[s0 - c0:s1 - c0]; pv_s = pv[s0 - c0:s1 - c0]
            sk_s = sk[s0 - c0:s1 - c0]; sv_s = sv[s0 - c0:s1 - c0]
            # 1) tokens overwritten at p>=S+R are copied to their compact host slots.
            ev0 = max(s0, S + R); ev1 = s1
            if ev1 > ev0:
                op = np.arange(ev0 - R, ev1 - R, dtype=np.int64)
                slots = S + ((op - S) % R)
                idx = torch.from_numpy(slots).to(dev)
                hs0 = int(op[0] - S); hs1 = int(op[-1] - S) + 1
                hk[hs0:hs1].copy_(gk.index_select(0, idx))
                hv[hs0:hs1].copy_(gv.index_select(0, idx))
                hks[hs0:hs1].copy_(gks.index_select(0, idx))
                hvs[hs0:hs1].copy_(gvs.index_select(0, idx))
            # 2) write the new rows into VRAM sink/ring slots.
            p = np.arange(s0, s1, dtype=np.int64)
            slots = np.where(p < S, p, S + ((p - S) % R))
            idx = torch.from_numpy(slots).to(dev)
            gk.index_copy_(0, idx, pk_s); gv.index_copy_(0, idx, pv_s)
            gks.index_copy_(0, idx, sk_s); gvs.index_copy_(0, idx, sv_s)

    def read_packed_rows(self, tier, slots_t):
        """Debug/parity helper: return packed K/V/scales for logical positions (CPU)."""
        return None
