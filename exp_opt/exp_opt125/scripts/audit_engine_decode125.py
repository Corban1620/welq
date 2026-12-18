"""exp122: compile resource audit (-Rpass-analysis=kernel-resource-usage) for all
qwen4_decode HIP kernels; asserts 0 private bytes / 0 VGPR spills / 0 SGPR spills."""
import json, re, subprocess, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt125' / 'results'
WORK = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/audit_decode125')
WORK.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'bin' / 'python')
incs = subprocess.run([PY, '-c', "from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"], capture_output=True, text=True).stdout.strip()
incs += ' -isystem ' + str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'include')
hipcc = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'bin' / 'hipcc')
src = ROOT / 'welq' / 'kernels' / 'qwen4_decode.hip'
orig = src.read_text().replace('#include <ATen/cuda/CUDAContext.h>', '#include <ATen/hip/HIPContext.h>')
gen = WORK / 'qwen4_decode_audit.hip'
gen.write_text(orig)
obj = WORK / 'qwen4_decode_audit.o'
cmd = (f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME=qwen4_decode -DTORCH_API_INCLUDE_EXTENSION_H "
       f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC "
       "-DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 "
       "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 "
       f"-Rpass-analysis=kernel-resource-usage -c {gen.resolve()} -o {obj.resolve()}")
r = subprocess.run(['bash', '-lc', f"source {ROOT/'exp_opt'/'exp_opt1'/'configs'/'baseline.env'} && {cmd}"],
                   capture_output=True, text=True, timeout=1800)
txt = r.stderr + r.stdout
(WORK / 'compile.out').write_text(txt)
print('compile rc', r.returncode, 'lines', len(txt.splitlines()), flush=True)
out_path = RES / 'step2_kernel_audit_decode125.jsonl'
lf = open(out_path, 'w')
all_ok = (r.returncode == 0)
nfun = 0
for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)', txt, re.S):
    nm = m.group(1); body = m.group(2)
    def grab(pat):
        mm = re.search(pat, body)
        return int(mm.group(1)) if mm else None
    d = dict(vgpr=grab(r'VGPRs:\s*(\d+)'), sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
             lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'), priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
             spillV=grab(r'VGPRs Spill:\s*(\d+)'), spillS=grab(r'SGPRs Spill:\s*(\d+)'),
             occ_est=grab(r'Occupancy \[waves/SIMD\]:\s*(\d+)'))
    if all(v is not None for v in d.values()):
        nfun += 1
        ok = (d['priv'] == 0 and d['spillV'] == 0 and d['spillS'] == 0)
        all_ok = all_ok and ok
        rec = dict(kind='resource_decode125', name=nm, compile_rc=r.returncode, **d, zero_spills_priv=bool(ok))
        lf.write(json.dumps(rec, sort_keys=True) + '\n')
        if not ok or d['vgpr'] > 256:
            print('BAD', nm, d, flush=True)
    else:
        print('UNPARSED', nm, d, flush=True)
lf.write(json.dumps(dict(kind='resource_decode_summary125', compile_rc=r.returncode, n_functions=nfun,
                         zero_spills_priv=bool(all_ok))) + '\n')
lf.write(json.dumps(dict(kind='resource_decode_global_summary125', zero_spills_priv=bool(all_ok))) + '\n')
lf.close()
print('AUDIT_DECODE125 DONE functions', nfun, 'all_ok', all_ok, flush=True)
if not all_ok or nfun == 0:
    sys.exit(1)
