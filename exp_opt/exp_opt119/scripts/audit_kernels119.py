"""exp119: compile resource audit for all engine-compiled HIP functions (gemv logn7/10 +
qwen4_engine_kernels) with 0 priv / 0 VGPR spills / 0 SGPR spills hard assertions."""
from __future__ import annotations
import json, re, subprocess, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt119/results'; WORK = ROOT / 'exp_opt/exp_opt119/work/audit_kernels119'
WORK.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'bin' / 'python')
incs = subprocess.run([PY, '-c', "from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"], capture_output=True, text=True).stdout.strip()
incs += ' -isystem ' + str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'include')
hipcc = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'bin' / 'hipcc')
out_path = RES / 'partB_engine_audit119.jsonl'
lf = open(out_path, 'w')
all_ok = True; total_fun = 0
jobs = [
    ('gemv_col256', ROOT / 'welq/kernels/gemv_col256.hip', ['-DWELQ_LOGN=7'], 'gemv_logn7'),
    ('gemv_col256', ROOT / 'welq/kernels/gemv_col256.hip', ['-DWELQ_LOGN=10'], 'gemv_logn10'),
    ('qwen4_engine_kernels', ROOT / 'welq/kernels/qwen4_engine_kernels.hip', [], 'qwen4_engine'),
]
for name, src, extra, label in jobs:
    orig = src.read_text().replace('#include <ATen/cuda/CUDAContext.h>', '#include <ATen/hip/HIPContext.h>')
    gen = WORK / f'{name}_{label}_audit.hip'; gen.write_text(orig)
    obj = WORK / f'{label}.o'
    ex = ' '.join(extra)
    cmd = (f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME={name} {ex} -DTORCH_API_INCLUDE_EXTENSION_H "
           f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC -DCUDA_HAS_FP16=1 "
           "-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 "
           "-std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 -Rpass-analysis=kernel-resource-usage "
           f"-c {gen.resolve()} -o {obj}")
    r = subprocess.run(['bash', '-lc', f"source {ROOT/'exp_opt'/'exp_opt1'/'configs'/'baseline.env'} && {cmd}"], capture_output=True, text=True, timeout=1800)
    txt = r.stderr + r.stdout
    (WORK / f'{label}_raw.txt').write_text(txt)
    nfun = 0; lab_ok = True
    for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)', txt, re.S):
        nm = m.group(1); body = m.group(2)
        def grab(pat):
            mm = re.search(pat, body); return int(mm.group(1)) if mm else None
        d = dict(vgpr=grab(r'VGPRs:\s*(\d+)'), sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
                 lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'), priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
                 spillV=grab(r'VGPRs Spill:\s*(\d+)'), spillS=grab(r'SGPRs Spill:\s*(\d+)'),
                 occ_est=grab(r'Occupancy \[waves/SIMD\]:\s*(\d+)'))
        if all(v is not None for v in d.values()):
            nfun += 1; ok = (d['priv'] == 0 and d['spillV'] == 0 and d['spillS'] == 0)
            lab_ok = lab_ok and ok; all_ok = all_ok and ok
            rec = dict(kind='resource119', label=label, name=nm, compile_rc=r.returncode, **d, zero_spills_priv=bool(ok))
            lf.write(json.dumps(rec, sort_keys=True) + '\n')
    total_fun += nfun
    lf.write(json.dumps(dict(kind='resource_summary119', label=label, compile_rc=r.returncode,
                             n_functions=nfun, zero_spills_priv=bool(lab_ok)), sort_keys=True) + '\n')
    print(label, 'rc', r.returncode, 'functions', nfun, 'ok', lab_ok, flush=True)
lf.write(json.dumps(dict(kind='resource_global_summary119', n_functions=int(total_fun), zero_spills_priv=bool(all_ok)), sort_keys=True) + '\n')
lf.close()
assert all_ok and total_fun > 0
print('AUDIT119 DONE', total_fun, all_ok)
