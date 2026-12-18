"""Loader for the multi-BPW Col256-Par dense and fused Top-8 MoE HIP extension."""
from __future__ import annotations
import math, os
from pathlib import Path
from torch.utils.cpp_extension import load
ROOT=Path(__file__).resolve().parents[2]
_EXT={}
def get_gemv_ext(n_lut=512,build_dir=None):
    logn=int(round(math.log2(n_lut)))
    bd=Path(build_dir) if build_dir else Path(os.environ.get('WELQ_GEMV_BUILD_DIR',str(ROOT/'.welq_build'/f'gemv_col256_logn{logn}')))
    bd.mkdir(parents=True,exist_ok=True)
    key=(str(bd),logn)
    if key not in _EXT:
        _EXT[key]=load(name=f'gemv_col256_l{logn}',sources=[str(ROOT/'welq'/'kernels'/'gemv_col256.hip')],
            extra_cuda_cflags=['-O3','--offload-arch=gfx1201',f'-DWELQ_LOGN={logn}'],extra_ldflags=['-lrocblas'],build_directory=str(bd),verbose=False)
    return _EXT[key]
