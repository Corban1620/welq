from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from .hip_ext import PinnedArena


class LayerLayout:
    """Exact packed-layer byte layout shared by host arena and Tier-3 .experts packs."""

    def __init__(self, layer_spans: list[tuple[int, int]]):
        self.layer_spans = [(int(a), int(b)) for a, b in layer_spans]
        self.layer_off_gu = []
        self.layer_off_dn = []
        cur = 0
        for gu_b, dn_b in self.layer_spans:
            cur = (cur + 4095) & ~4095
            off_g = cur
            cur += int(gu_b)
            cur = (cur + 4095) & ~4095
            off_d = cur
            cur += int(dn_b)
            self.layer_off_gu.append(off_g)
            self.layer_off_dn.append(off_d)
        self.total_bytes = (cur + 4095) & ~4095
        self.max_layer_bytes = max((g + d for g, d in self.layer_spans), default=0)

    def gu_offset(self, L: int, expert_word_off: int) -> int:
        return self.layer_off_gu[L] + int(expert_word_off) * 4

    def dn_offset(self, L: int, expert_word_off: int) -> int:
        return self.layer_off_dn[L] + int(expert_word_off) * 4


class HostArena(LayerLayout):
    """One contiguous pinned DDR5 arena with exact packed expert byte layout.

    Layer layout: for each layer L, gu_packed bytes followed by dn_packed bytes,
    exactly as the checkpoint's per-layer packed word buffers (no repack)."""

    def __init__(self, layer_spans: list[tuple[int, int]]):
        super().__init__(layer_spans)
        self.arena = PinnedArena(self.total_bytes)
        self.ptr = self.arena.ptr
        self.raw = self.arena.np

    def write_packed(self, L: int, gu_np, dn_np):
        ug = np.ascontiguousarray(gu_np).view(np.uint8).reshape(-1)
        ud = np.ascontiguousarray(dn_np).view(np.uint8).reshape(-1)
        og = self.layer_off_gu[L]
        od = self.layer_off_dn[L]
        assert og + ug.size <= self.total_bytes and od + ud.size <= self.total_bytes
        self.raw[og:og + ug.size] = ug
        self.raw[od:od + ud.size] = ud

    def write_layer_blob(self, L: int, blob_np):
        b = np.ascontiguousarray(blob_np).view(np.uint8).reshape(-1)
        off = self.layer_off_gu[L]
        assert off + b.size <= self.total_bytes
        self.raw[off:off + b.size] = b

    def dump_to_file(self, path: str | Path, progress=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            chunk = 64 * 1024 * 1024
            pos = 0
            while pos < self.total_bytes:
                n = min(chunk, self.total_bytes - pos)
                view = memoryview(self.raw[pos:pos + n]).cast('B')
                off = 0
                while off < n:
                    w = os.write(fd, view[off:])
                    if w <= 0:
                        raise IOError('short write building .experts pack')
                    off += w
                pos += n
                if progress and (pos % (1024**3) == 0):
                    progress(pos)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        return self.total_bytes

    def free(self):
        self.arena.free()

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class DiskPackWriter:
    """Write exact packed-layer bytes directly into a 4 KiB-aligned Tier-3 .experts file."""

    def __init__(self, layout: LayerLayout, path: str | Path):
        self.layout = layout
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_suffix(self.path.suffix + '.tmp')
        self.fd = os.open(str(self.tmp), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(self.fd, layout.total_bytes)

    def write_layer(self, L: int, gu_np, dn_np):
        ug = np.ascontiguousarray(gu_np).view(np.uint8).reshape(-1)
        ud = np.ascontiguousarray(dn_np).view(np.uint8).reshape(-1)
        for off, arr in ((self.layout.layer_off_gu[L], ug),
                         (self.layout.layer_off_dn[L], ud)):
            if arr.size == 0:
                continue
            mv = memoryview(arr).cast('B')
            pos = 0
            while pos < arr.size:
                w = os.pwrite(self.fd, mv[pos:pos + 64 * 1024 * 1024], off + pos)
                if w <= 0:
                    raise IOError('short pwrite building .experts pack')
                pos += w

    def write_layer_blob(self, L: int, blob_np):
        arr = np.ascontiguousarray(blob_np).view(np.uint8).reshape(-1)
        if arr.size == 0:
            return
        off = self.layout.layer_off_gu[L]
        mv = memoryview(arr).cast('B')
        pos = 0
        while pos < arr.size:
            w = os.pwrite(self.fd, mv[pos:pos + 64 * 1024 * 1024], off + pos)
            if w <= 0:
                raise IOError('short pwrite building .experts pack')
            pos += w

    def close(self, remove_partial=False):
        if self.fd is not None:
            try:
                if remove_partial:
                    os.close(self.fd); self.fd = None
                    self.tmp.unlink(missing_ok=True)
                    return
                os.fsync(self.fd)
            finally:
                if self.fd is not None:
                    os.close(self.fd); self.fd = None
        if not remove_partial:
            os.replace(self.tmp, self.path)
