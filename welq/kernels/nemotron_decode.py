"""Native gfx1201 Nemotron decode kernel extension loader."""
from __future__ import annotations
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
_EXT = {}


def get_nemotron_ext(build_dir=None):
    bd = Path(build_dir or os.environ.get('WELQ_NEMOTRON_BUILD_DIR',
                                         str(ROOT / '.welq_build' / 'nemotron_decode')))
    bd.mkdir(parents=True, exist_ok=True)
    key = str(bd)
    if key not in _EXT:
        _EXT[key] = load(name='nemotron_decode', sources=[str(ROOT / 'welq' / 'kernels' / 'nemotron_decode151.hip')],
                         extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
                         build_directory=str(bd), verbose=False)
    return _EXT[key]
