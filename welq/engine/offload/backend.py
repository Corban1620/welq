from __future__ import annotations
import ctypes
import os
import sys
from pathlib import Path
import numpy as np
from .hip_ext import get_offload_ext, PinnedArena


class RamExpertSource:
    """Pinned host arena backing: exact packed bytes, direct async H2D copies."""
    kind = 'ram'

    def __init__(self, host_arena):
        self.host = host_arena
        self.arena = host_arena.arena
        self.pinned = host_arena.arena
        self.arena_ptr = host_arena.ptr
        self.n_reads = 0
        self.n_bytes = 0

    def copy_expert_to_gpu(self, dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr):
        self.ext_h2d(dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr)
        self.n_reads += 1
        self.n_bytes += int(nbytes)

    def copy_batch_to_gpu(self, dst_tensor, items, stream_ptr):
        """Parallel O_DIRECT reads into the pinned ring then ordered async H2D copies."""
        if not items:
            return
        jobs = []
        with self._ring_lock:
            for dst_off, src_off, nbytes in items:
                slot = self.ring_idx % self.ring_slots
                self.ring_idx += 1
                base = slot * self.ring_stride
                start = int(src_off); nb = int(nbytes)
                mis = start & (self.align - 1); aligned = start - mis
                jobs.append((slot, base, start, nb, mis, aligned, int(dst_off)))
        def do_read(job):
            slot, base, start, nb, mis, aligned, _ = job
            if self.direct:
                rbytes = ((mis + nb + self.align - 1) // self.align) * self.align
                rbytes = min(rbytes, self.ring_stride)
                dst_mv = memoryview(self.ring.np[base:base + self.ring_stride]).cast('B')
                self._pread_exact(dst_mv[:rbytes], aligned, rbytes)
                if mis:
                    self.ring.np[base:base + nb] = self.ring.np[base + mis:base + mis + nb].copy()
            else:
                dst_mv = memoryview(self.ring.np[base:base + self.ring_stride]).cast('B')
                self._pread_exact(dst_mv[:nb], start, nb)
            return job
        futs = [self._pread_pool.submit(do_read, j) for j in jobs]
        for f in futs:
            f.result()
        for slot, base, start, nb, mis, aligned, dst_off in jobs:
            self.ext.hip_copy_h2d(dst_tensor, dst_off, int(self.ring.ptr + base), nb, int(stream_ptr))
            self.n_reads += 1; self.n_bytes += nb

    def copy_range_to_gpu(self, dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr):
        self.ext_h2d(dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr)
        self.n_reads += 1
        self.n_bytes += int(nbytes)

    def ext_h2d(self, dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr):
        self.pinned.copy_h2d(dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr)

    def read_bytes(self, dst_np: np.ndarray, src_byte_off: int, nbytes: int):
        src = self.arena.np[src_byte_off:src_byte_off + nbytes]
        np.copyto(dst_np[:nbytes], src)

    def close(self):
        pass


class DiskExpertSource:
    """Tier-3 .experts NVMe reader: 4 KiB-aligned O_DIRECT/preadv into a bounded pinned
    staging ring, then async H2D copy to the GPU slot.  Falls back to buffered preadv
    with a graceful log line if O_DIRECT is unavailable."""
    kind = 'disk'

    def __init__(self, path, max_chunk_bytes: int, ring_slots: int = 32, log=None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f'.experts pack not found: {self.path}')
        self.ext = get_offload_ext()
        self.max_chunk = int(max_chunk_bytes)
        self.align = 4096
        self.ring_stride = ((self.max_chunk + self.align - 1 + self.align) // self.align) * self.align
        self.ring = PinnedArena(self.ring_stride * int(ring_slots))
        self.ring.np = np.ctypeslib.as_array(
            (ctypes.c_uint8 * (self.ring_stride * int(ring_slots))).from_address(self.ring.ptr))
        self.ring_slots = int(ring_slots)
        self.ring_idx = 0
        self.log = log or (lambda s: print(s, file=sys.stderr, flush=True))
        self.direct = False
        self.fd = None
        try:
            self.fd = os.open(str(self.path), os.O_RDONLY | getattr(os, 'O_DIRECT', 0))
            self.direct = True
        except Exception as e:
            self.log(f'[offload.disk] O_DIRECT open failed ({e}); falling back to buffered preadv')
            self.fd = os.open(str(self.path), os.O_RDONLY)
        try:
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        except Exception:
            pass
        self.n_reads = 0
        self.n_bytes = 0
        # bounded pinned staging ring for large layer-range prefetch copies
        self._range_cap = 0
        self._range_ring = [None, None, None, None]
        self._range_idx = 0
        import threading, concurrent.futures
        self._ring_lock = threading.Lock()
        self._pread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)

    def ensure_range_ring(self, max_range_bytes: int):
        stride = ((int(max_range_bytes) + self.align - 1) // self.align) * self.align
        if stride <= self._range_cap:
            return
        self.release_range_ring()
        self._range_cap = stride
        self._range_ring = [PinnedArena(stride) for _ in range(4)]
        for r in self._range_ring:
            r.np = np.ctypeslib.as_array((ctypes.c_uint8 * stride).from_address(r.ptr))

    def release_range_ring(self):
        for r in self._range_ring:
            if r is not None:
                try:
                    r.free()
                except Exception:
                    pass
        self._range_ring = [None, None, None, None]
        self._range_cap = 0

    def copy_range_to_gpu(self, dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr):
        nbytes = int(nbytes)
        if nbytes <= 0:
            return
        if self._range_cap < nbytes + self.align:
            self.ensure_range_ring(nbytes + self.align)
        slot = self._range_idx & 3
        self._range_idx += 1
        ring = self._range_ring[slot]
        start = int(src_byte_off)
        mis = start & (self.align - 1)
        aligned = start - mis
        if self.direct:
            rbytes = ((mis + nbytes + self.align - 1) // self.align) * self.align
            if rbytes > self._range_cap:
                raise RuntimeError('range ring too small')
            mv = memoryview(ring.np[:rbytes]).cast('B')
            if rbytes >= 4 * 1024 * 1024:
                # parallel positional O_DIRECT reads into the bounded pinned range ring
                chunk = 8 * 1024 * 1024
                ranges = []
                off = 0
                while off < rbytes:
                    n = min(chunk, rbytes - off)
                    ranges.append((off, n))
                    off += n
                def rd(a):
                    o, n = a
                    got_total = 0
                    while got_total < n:
                        got = os.preadv(self.fd, [mv[o + got_total:o + n]], aligned + o + got_total)
                        if got <= 0:
                            break
                        got_total += got
                futs = [self._pread_pool.submit(rd, a) for a in ranges]
                for f in futs:
                    f.result()
            else:
                self._pread_exact(mv, aligned, rbytes)
            if mis:
                ring.np[:nbytes] = ring.np[mis:mis + nbytes].copy()
        else:
            mv = memoryview(ring.np[:nbytes]).cast('B')
            self._pread_exact(mv, start, nbytes)
        self.ext.hip_copy_h2d(dst_tensor, int(dst_byte_off), int(ring.ptr), nbytes, int(stream_ptr))
        self.n_reads += 1
        self.n_bytes += nbytes

    def _pread_exact(self, dst_mv: memoryview, off: int, nbytes: int):
        got_total = 0
        while got_total < nbytes:
            got = os.preadv(self.fd, [dst_mv[got_total:got_total + (nbytes - got_total)]],
                            off + got_total)
            if got <= 0:
                raise IOError(f'short .experts preadv at {off + got_total} ({got_total}/{nbytes})')
            got_total += got

    def copy_expert_to_gpu(self, dst_tensor, dst_byte_off, src_byte_off, nbytes, stream_ptr):
        nbytes = int(nbytes)
        slot = self.ring_idx % self.ring_slots
        self.ring_idx += 1
        base = slot * self.ring_stride
        start = int(src_byte_off)
        mis = start & (self.align - 1)
        aligned = start - mis
        if self.direct:
            # read the 4 KiB-aligned range covering [start, start+nbytes)
            rbytes = ((mis + nbytes + self.align - 1) // self.align) * self.align
            rbytes = min(rbytes, self.ring_stride)
            dst_mv = memoryview(self.ring.np[base:base + self.ring_stride]).cast('B')
            self._pread_exact(dst_mv[:rbytes], aligned, rbytes)
            if mis:
                # move exact payload to ring buffer start (dst slot offsets are aligned)
                self.ring.np[base:base + nbytes] = self.ring.np[base + mis:base + mis + nbytes].copy()
                src_ptr = self.ring.ptr + base
            else:
                src_ptr = self.ring.ptr + base
        else:
            dst_mv = memoryview(self.ring.np[base:base + self.ring_stride]).cast('B')
            self._pread_exact(dst_mv[:nbytes], start, nbytes)
            src_ptr = self.ring.ptr + base
        self.ext.hip_copy_h2d(dst_tensor, int(dst_byte_off), int(src_ptr), nbytes, int(stream_ptr))
        self.n_reads += 1
        self.n_bytes += nbytes

    def read_bytes(self, dst_np: np.ndarray, src_byte_off: int, nbytes: int):
        nbytes = int(nbytes)
        off = int(src_byte_off)
        if self.direct:
            aligned = off & ~(self.align - 1)
            mis = off - aligned
            rbytes = ((mis + nbytes + self.align - 1) // self.align) * self.align
            tmp = np.empty(rbytes, dtype=np.uint8)
            mv = memoryview(tmp).cast('B')
            self._pread_exact(mv, aligned, rbytes)
            np.copyto(dst_np[:nbytes], tmp[mis:mis + nbytes])
        else:
            tmp = np.empty(nbytes, dtype=np.uint8)
            mv = memoryview(tmp).cast('B')
            self._pread_exact(mv, off, nbytes)
            np.copyto(dst_np[:nbytes], tmp)

    def close(self):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                pass
            self.fd = None
        try:
            self._pread_pool.shutdown(wait=False)
        except Exception:
            pass
        self.ring.free()
        self.release_range_ring()
