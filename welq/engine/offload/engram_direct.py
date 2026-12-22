from __future__ import annotations
import ctypes
import mmap
import os
import sys
import numpy as np


class EngramDirectReader:
    """True O_DIRECT Engram row reader with a reusable 4 KiB-aligned bounce buffer.

    Engram v2 rows are 66 bytes, so unaligned row offsets are fetched by reading the
    4 KiB block(s) covering the row into a page-aligned mmap buffer and copying out
    the exact 66 bytes.  Falls back gracefully to buffered preadv with a log line if
    O_DIRECT cannot be enabled on the filesystem.
    """

    ROW = 66
    ALIGN = 4096

    def __init__(self, path, log=None):
        self.path = str(path)
        self.log = log or (lambda s: print(s, file=sys.stderr, flush=True))
        self.direct = False
        self.fallback_reason = None
        self.fd = None
        try:
            self.fd = os.open(self.path, os.O_RDONLY | getattr(os, 'O_DIRECT', 0))
            self.direct = True
        except Exception as e:
            self.fallback_reason = f'{type(e).__name__}: {e}'
            self.log(f'[engram-direct] O_DIRECT unavailable ({self.fallback_reason}); '
                     f'falling back to buffered preadv')
            self.fd = os.open(self.path, os.O_RDONLY)
        try:
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        except Exception:
            pass
        self.buf_bytes = 2 * self.ALIGN
        self._mm = mmap.mmap(-1, self.buf_bytes)
        self._mv = memoryview(self._mm)
        self.buf_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        self.n_gathers = 0
        self.n_rows = 0
        self.n_blocks = 0
        # rows can be tiny; keep a reusable aligned block buffer in mmap
        assert self.buf_addr % self.ALIGN == 0

    def _pread_exact(self, off: int, nbytes: int):
        got_total = 0
        while got_total < nbytes:
            got = os.preadv(self.fd, [self._mv[got_total:nbytes]], off + got_total)
            if got <= 0:
                # block past EOF (file length need not be 4 KiB aligned): zero-pad tail
                if got_total < nbytes:
                    self._mv[got_total:nbytes] = bytes(nbytes - got_total)
                break
            got_total += got
        if got_total < nbytes:
            self._mv[got_total:nbytes] = bytes(nbytes - got_total)

    def gather_rows(self, dst_np: np.ndarray, offs_np: np.ndarray):
        n = int(offs_np.size)
        mv = memoryview(dst_np).cast('B')
        if self.direct:
            for i in range(n):
                b = int(offs_np[i]) * self.ROW
                blk = b // self.ALIGN
                mis = b - blk * self.ALIGN
                nblk = 1 if (mis + self.ROW <= self.ALIGN) else 2
                self._pread_exact(blk * self.ALIGN, nblk * self.ALIGN)
                mv[i * self.ROW:(i + 1) * self.ROW] = self._mv[mis:mis + self.ROW]
                self.n_blocks += nblk
        else:
            for i in range(n):
                b = int(offs_np[i]) * self.ROW
                self._pread_exact(b, self.ROW)
                mv[i * self.ROW:(i + 1) * self.ROW] = self._mv[:self.ROW]
        self.n_gathers += 1
        self.n_rows += n

    def close(self):
        try:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
        except Exception:
            pass
        try:
            self._mv.release()
            self._mm.close()
        except Exception:
            pass
