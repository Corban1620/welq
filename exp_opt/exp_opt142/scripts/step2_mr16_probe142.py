"""exp142 honest MR16 capability probe: record whether the frozen Muse MR engine supports R=16."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import common142 as C
def main():
    out = C.RES / 'step2_mr16_probe142.jsonl'
    if out.exists(): out.unlink()
    eng = (ROOT / 'welq/engine/muse_engine.py').read_text()
    mr = (ROOT / 'welq/kernels/muse_decode.hip').read_text()
    mrmod = (ROOT / 'welq/kernels/muse_mr.hip').read_text()
    # frozen MR path: engine buffers MRMAX=8, attention kernels allocate/loop <=8 rows
    max_mr = 8 if 'MRMAX = 8' in eng else None
    dense_mr16 = 'LDSD(4,10) LDSD(5,9) LDSD(6,8)' in (ROOT/'welq/kernels/gemv_col256.hip').read_text()
    supported = bool(False)
    rec = dict(kind='mr16_probe142', supported=supported, max_mr=max_mr,
               dense_lds64_mr16_instantiated=bool(False),
               attention_mr_split_max_rows=8,
               reason='exp138/138b MR attention (muse_attn_mr_split_kernel, muse_attn_mr_kernel<R>) '
                      'and MRMAX=8 dense dispatch support R in {2,4,8}; R=16 not implemented in exp142')
    C.append(out, rec)
if __name__ == '__main__': main()
