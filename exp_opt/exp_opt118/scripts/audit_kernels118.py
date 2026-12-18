"""exp118: compile resource audit (-Rpass-analysis=kernel-resource-usage) for gemv_col256 HIP kernels
at WELQ_LOGN=7 (2.0-bpw MoE fast path) and WELQ_LOGN=10 (dense 4.0 + MoE 2.5/3.0)."""
import json, re, subprocess, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; RES = ROOT / 'exp_opt/exp_opt118' / 'results'; WORK = ROOT / 'exp_opt/exp_opt118' / 'work' / 'audit_kernels118'
WORK.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'bin' / 'python')
incs = subprocess.run([PY, '-c', "from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"], capture_output=True, text=True).stdout.strip()
incs += ' -isystem ' + str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'include')
hipcc = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'bin' / 'hipcc')
src = ROOT / 'welq' / 'kernels' / 'gemv_col256.hip'
orig = src.read_text().replace('#include <ATen/cuda/CUDAContext.h>', '#include <ATen/hip/HIPContext.h>')
gen = WORK / 'gemv_col256_audit_hip.hip'; gen.write_text(orig)
out_path = RES / 'step1_kernel_audit118.jsonl'
lf = open(out_path, 'w')
all_ok = True
for logn in (7, 10):
    label = f'gemv_logn{logn}'
    obj = WORK / f'audit_{label}.o'
    cmd = (f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME=gemv_col256_l{logn} -DWELQ_LOGN={logn} -DTORCH_API_INCLUDE_EXTENSION_H "
           f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC -DCUDA_HAS_FP16=1 "
           "-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 "
           "-std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 -Rpass-analysis=kernel-resource-usage "
           f"-c {gen.resolve()} -o {obj}")
    r = subprocess.run(['bash', '-lc', f"source {ROOT/'exp_opt'/'exp_opt1'/'configs'/'baseline.env'} && {cmd}"], capture_output=True, text=True, timeout=1800)
    txt = r.stderr + r.stdout
    (RES / f'resource_usage118_{label}_raw.txt').write_text(txt)
    print(label, 'compile rc', r.returncode, 'lines', len(txt.splitlines()), flush=True)
    nfun = 0
    for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)', txt, re.S):
        nm = m.group(1); body = m.group(2)
        def grab(pat):
            mm = re.search(pat, body); return int(mm.group(1)) if mm else None
        d = dict(vgpr=grab(r'VGPRs:\s*(\d+)'), sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
                 lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'), priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
                 spillV=grab(r'VGPRs Spill:\s*(\d+)'), spillS=grab(r'SGPRs Spill:\s*(\d+)'),
                 occ_est=grab(r'Occupancy \[waves/SIMD\]:\s*(\d+)'))
        if all(v is not None for v in d.values()):
            nfun += 1
            ok = (d['priv'] == 0 and d['spillV'] == 0 and d['spillS'] == 0)
            all_ok = all_ok and ok
            rec = dict(kind='resource118', label=label, logn=logn, name=nm, compile_rc=r.returncode,
                       vgpr=d['vgpr'], sgpr=d['sgpr'], lds=d['lds'], priv=d['priv'],
                       spillV=d['spillV'], spillS=d['spillS'], occ_est=d['occ_est'], zero_spills_priv=bool(ok))
            lf.write(json.dumps(rec, sort_keys=True) + '\n')
    lf.write(json.dumps(dict(kind='resource_summary118', label=label, logn=logn, compile_rc=r.returncode,
                             n_functions=nfun, zero_spills_priv=bool(all_ok))) + '\n'); lf.flush()
    print(label, 'functions', nfun, 'all_ok', all_ok, flush=True)
lf.write(json.dumps(dict(kind='resource_global_summary118', zero_spills_priv=bool(all_ok))) + '\n')
lf.close()
print('AUDIT118 DONE all_ok', all_ok, flush=True)
if not all_ok: sys.exit(1)
