"""exp147 kernel audit: compile all touched/new HIP sources with resource usage; assert 0 spills/priv."""
import json, re, subprocess, hashlib, os, sys
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt147/results'; WORK = ROOT / 'exp_opt/exp_opt147/work/audit'
WORK.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')


def main():
    incs = subprocess.run([PY, '-c', "from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"], capture_output=True, text=True).stdout.strip()
    incs += ' -isystem ' + str(ROOT / 'exp_opt/exp_opt1/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/include')
    hipcc = str(ROOT / 'exp_opt/exp_opt1/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/bin/hipcc')
    if not Path(hipcc).exists(): hipcc = '/opt/rocm/bin/hipcc'
    changed = subprocess.run(['git', 'diff', '--name-only', '--', 'welq/kernels'], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    untracked = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'welq/kernels'], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    files = sorted(set(x.strip() for x in changed + untracked if x.strip().endswith('.hip')))
    for req in ['welq/kernels/qwen4_decode.hip', 'welq/kernels/tiered_kv.hip', 'welq/kernels/dspine2_int8.hip']:
        if req not in files and (ROOT / req).exists(): files.append(req)
    out_path = RES / 'step5_kernel_audit147.jsonl'
    if out_path.exists(): out_path.unlink()
    rows = []; all_ok = True; total_fun = 0
    for rel in files:
        src = ROOT / rel; fname = src.name
        tag = fname.replace('.hip', '') + '_audit147'
        orig = src.read_text()
        if '#include <ATen/cuda/CUDAContext.h>' in orig:
            orig = orig.replace('#include <ATen/cuda/CUDAContext.h>', '#include <ATen/hip/HIPContext.h>')
        gen = WORK / f'{tag}.hip'; gen.write_text(orig); obj = WORK / f'{tag}.o'
        cmd = (f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME={tag} -DTORCH_API_INCLUDE_EXTENSION_H "
               f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC "
               "-DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 "
               "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 "
               f"-Rpass-analysis=kernel-resource-usage -c {gen.resolve()} -o {obj.resolve()}")
        env = os.environ.copy(); env['PYTORCH_CUDA_ALLOC_CONF'] = ''
        r = subprocess.run(['bash', '-lc', f"source {ROOT / 'exp_opt/exp_opt1/configs/baseline.env'} && {cmd}"],
                           capture_output=True, text=True, timeout=3600, env=env)
        txt = r.stderr + r.stdout
        (WORK / f'{tag}_compile.out').write_text(txt)
        print('AUDIT compile', rel, 'rc', r.returncode, 'lines', len(txt.splitlines()), flush=True)
        nfun = 0; ok_all = (r.returncode == 0)
        for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)', txt, re.S):
            nm = m.group(1); body = m.group(2)
            def grab(pat):
                mm = re.search(pat, body); return int(mm.group(1)) if mm else None
            d = dict(vgpr=grab(r'VGPRs:\s*(\d+)'), sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
                     lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'), priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
                     spillV=grab(r'VGPRs Spill:\s*(\d+)'), spillS=grab(r'SGPRs Spill:\s*(\d+)'))
            if all(v is not None for v in d.values()):
                nfun += 1
                ok = (d['priv'] == 0 and d['spillV'] == 0 and d['spillS'] == 0)
                ok_all = ok_all and ok
                rows.append(dict(kind='resource147', file=fname, target=tag, name=nm, compile_rc=r.returncode, **d,
                                 zero_spills_priv=bool(ok)))
                if not ok: print('BAD', rel, nm, d, flush=True)
            else:
                print('UNPARSED', rel, nm, d, flush=True); ok_all = False
        rows.append(dict(kind='resource_file_summary147', file=fname, target=tag, compile_rc=r.returncode,
                         n_functions=nfun, zero_spills_priv=bool(ok_all),
                         source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
        total_fun += nfun; all_ok = all_ok and ok_all and nfun > 0
    rows.append(dict(kind='resource_global_summary147', n_files=len(files), files=files,
                     n_functions=total_fun, zero_spills_priv=bool(all_ok)))
    with open(out_path, 'w') as f:
        for x in rows: f.write(json.dumps(x, sort_keys=True) + '\n')
    print('AUDIT147 DONE files', files, 'total_functions', total_fun, 'all_ok', all_ok, flush=True)
    if not all_ok or total_fun == 0: raise SystemExit(1)

if __name__ == '__main__':
    main()
