"""Native gfx1201 NemoChonk decode kernel extension loader (exp146)."""
from __future__ import annotations
import os
from pathlib import Path
from torch.utils.cpp_extension import load as _cpp_load

ROOT = Path(__file__).resolve().parents[2]
_EXT = {}


def get_nemochonk_ext(build_dir=None):
    bd = Path(build_dir or os.environ.get(
        'WELQ_NEMOCHONK_BUILD_DIR', str(ROOT / '.welq_build' / 'nemochonk_decode')))
    bd.mkdir(parents=True, exist_ok=True)
    key = str(bd)
    if key not in _EXT:
        _EXT[key] = _cpp_load(
            name='nemochonk_ext',
            sources=[str(ROOT / 'welq' / 'kernels' / 'nemochonk_decode.hip')],
            extra_cuda_cflags=['-O3', '--offload-arch=gfx1201', '-std=c++20'],
            extra_ldflags=['-lrocblas'],
            build_directory=str(bd),
            verbose=False,
        )
    return _EXT[key]
