"""exp126 compile resource audit (-Rpass-analysis=kernel-resource-usage) for ALL HIP
kernel sources used by the engine: welq/kernels/qwen4_decode.hip and
welq/kernels/gemv_col256.hip (-DWELQ_LOGN=10).  Asserts compile rc==0 and zero
private bytes / zero VGPR spills / zero SGPR spills for every compiled function."""
import json, re, subprocess, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt128' / 'results'; RES.mkdir(exist_ok=True)
WORK = ROOT / 'exp_opt/exp_opt128' / 'work' / 'audit_kernels128'; WORK.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'bin' / 'python')
incs = subprocess.run([PY, '-c', "from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],
                      capture_output=True, text=True).stdout.strip()
incs += ' -isystem ' + str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'include')
hipcc = str(ROOT / 'exp_opt' / 'exp_opt1' / '.venv' / 'lib' / 'python3.14' / 'site-packages' / '_rocm_sdk_devel' / 'bin' / 'hipcc')
if not Path(hipcc).exists():
    hipcc = '/opt/rocm/bin/hipcc'
TARGETS = [('qwen4_decode.hip', [], 'qwen4_decode'),
           ('gemv_col256.hip', ['-DWELQ_LOGN=10'], 'gemv_col256_l10')]
out_path = RES / 'step2_kernel_audit128.jsonl'
rows = []; all_ok = True; total_fun = 0
for fname, extra_defs, tag in TARGETS:
    src = ROOT / 'welq' / 'kernels' / fname
    orig = src.read_text().replace('#include <ATen/cuda/CUDAContext.h>', '#include <ATen/hip/HIPContext.h>')
    gen = WORK / f'{tag}_audit.hip'; gen.write_text(orig)
    obj = WORK / f'{tag}_audit.o'
    defs = ' '.join(extra_defs)
    cmd = (f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME={tag} -DTORCH_API_INCLUDE_EXTENSION_H "
           f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC "
           "-DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 "
           "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 "
           f"{defs} -Rpass-analysis=kernel-resource-usage -c {gen.resolve()} -o {obj.resolve()}")
    r = subprocess.run(['bash', '-lc', f"source {ROOT/'exp_opt'/'exp_opt1'/'configs'/'baseline.env'} && {cmd}"],
                       capture_output=True, text=True, timeout=1800)
    txt = r.stderr + r.stdout
    (WORK / f'{tag}_compile.out').write_text(txt)
    print('AUDIT compile', fname, 'rc', r.returncode, 'lines', len(txt.splitlines()), flush=True)
    nfun = 0; ok_all = (r.returncode == 0)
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
            ok_all = ok_all and ok
            rows.append(dict(kind='resource128', file=fname, name=nm, compile_rc=r.returncode, **d,
                             zero_spills_priv=bool(ok)))
            if not ok: print('BAD', fname, nm, d, flush=True)
        else:
            print('UNPARSED', fname, nm, d, flush=True)
            ok_all = False
    rows.append(dict(kind='resource_file_summary128', file=fname, compile_rc=r.returncode,
                     n_functions=nfun, zero_spills_priv=bool(ok_all),
                     source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    total_fun += nfun; all_ok = all_ok and ok_all and nfun > 0
rows.append(dict(kind='resource_global_summary128', n_functions=total_fun, files=len(TARGETS),
                 zero_spills_priv=bool(all_ok)))
with open(out_path, 'w') as f:
    for x in rows: f.write(json.dumps(x, sort_keys=True) + '\n')
print('AUDIT128 DONE total_functions', total_fun, 'all_ok', all_ok, flush=True)
if not all_ok or total_fun == 0:
    raise SystemExit(1)
