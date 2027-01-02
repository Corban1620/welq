"""Loader for RDNA4 long-context DSA prefill extension (nemochonk_prefill16.hip)."""
from __future__ import annotations
import os
from pathlib import Path
from torch.utils.cpp_extension import load as _cpp_load

ROOT = Path(__file__).resolve().parents[2]
_EXT = {}


def get_prefill16_ext(build_dir=None):
    bd = Path(build_dir or os.environ.get(
        'WELQ_PF16_BUILD_DIR', str(ROOT / '.welq_build' / 'nemochonk_prefill16')))
    bd.mkdir(parents=True, exist_ok=True)
    key = str(bd.resolve())
    if key not in _EXT:
        _EXT[key] = _cpp_load(
            name='nemochonk_prefill16',
            sources=[str(ROOT / 'welq' / 'kernels' / 'nemochonk_prefill16.hip')],
            extra_cuda_cflags=['-O3', '--offload-arch=gfx1201', '-std=c++20'],
            build_directory=str(bd),
            verbose=False,
        )
    return _EXT[key]
