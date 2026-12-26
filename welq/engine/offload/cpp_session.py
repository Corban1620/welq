"""Loader/wrapper for exp152 fetch_blobs.hip + cpp_session.cpp."""
from __future__ import annotations
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[3]
_CACHE = {}

def get_fetch_ext(build_dir=None):
    bd = Path(build_dir or os.environ.get('WELQ_FETCH_BUILD', str(ROOT / '.welq_build' / 'fetch_blobs152')))
    bd.mkdir(parents=True, exist_ok=True)
    key = ('fetch', str(bd))
    if key not in _CACHE:
        _CACHE[key] = load(name='fetch_blobs152', sources=[str(ROOT/'welq/kernels/fetch_blobs.hip')],
                           extra_cuda_cflags=['-O3','--offload-arch=gfx1201'], build_directory=str(bd), verbose=False)
    return _CACHE[key]

def get_cpp_session_ext(build_dir=None):
    bd = Path(build_dir or os.environ.get('WELQ_CSESS_BUILD', str(ROOT / '.welq_build' / 'cpp_session152')))
    bd.mkdir(parents=True, exist_ok=True)
    key = ('cpp', str(bd))
    if key not in _CACHE:
        _CACHE[key] = load(name='cpp_session152', sources=[str(ROOT/'welq/engine/offload/cpp_session.cpp')],
                           extra_cflags=['-O3','-pthread'], extra_ldflags=['-pthread'],
                           build_directory=str(bd), verbose=False)
    return _CACHE[key]

class FetchBlobs:
    def __init__(self, build_dir=None):
        self.ext = get_fetch_ext(build_dir)
    def fetch(self, dst, src_mapped_ptr, dst_offs, src_offs, nbytes, frac=(1,1), stream_ptr=0):
        n = int(nbytes.numel())
        self.ext.fetch_blobs(dst, int(src_mapped_ptr), dst_offs, src_offs, nbytes, n,
                             int(frac[0]), int(frac[1]), int(stream_ptr))
