from __future__ import annotations
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as _cpp_load

ROOT = Path(__file__).resolve().parents[3]
_EXT = None


def get_offload_ext():
    global _EXT
    if _EXT is None:
        bd = Path(os.environ.get('WELQ_OFFLOAD_BUILD', str(ROOT / '.welq_build' / 'offload_ops')))
        bd.mkdir(parents=True, exist_ok=True)
        src = ROOT / 'welq/kernels/offload_ops.hip'
        _EXT = _cpp_load(name='offload_ops', sources=[str(src)],
                         extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
                         build_directory=str(bd), verbose=False)
    return _EXT


class PinnedArena:
    """One contiguous pinned DDR5 host arena allocated with hipHostMalloc
    (hipHostRegister fallback), exposed as a writable numpy byte view."""

    def __init__(self, nbytes: int):
        import ctypes
        import numpy as np
        self.ext = get_offload_ext()
        self.nbytes = int(nbytes)
        self.ptr = int(self.ext.arena_alloc(self.nbytes)) if self.nbytes > 0 else 0
        if self.ptr:
            self.np = np.ctypeslib.as_array(
                (ctypes.c_uint8 * self.nbytes).from_address(self.ptr))
        else:
            self.np = np.zeros(0, dtype=np.uint8)
        self._ctypes = ctypes
        self._freed = False

    def view(self, byte_offset: int, nbytes: int):
        import numpy as np
        return self.np[byte_offset:byte_offset + nbytes]

    def free(self):
        if self.ptr and not self._freed:
            self.ext.arena_free(self.ptr)
            self._freed = True
            self.ptr = 0

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    def copy_h2d(self, dst_tensor: torch.Tensor, dst_byte_off: int,
                 src_byte_off: int, nbytes: int, stream_ptr: int):
        self.ext.hip_copy_h2d(dst_tensor, int(dst_byte_off), int(self.ptr + src_byte_off),
                              int(nbytes), int(stream_ptr))

    def copy_d2h(self, src_tensor: torch.Tensor, src_byte_off: int,
                 dst_byte_off: int, nbytes: int, stream_ptr: int):
        self.ext.hip_copy_d2h(src_tensor, int(src_byte_off), int(self.ptr + dst_byte_off),
                              int(nbytes), int(stream_ptr))
