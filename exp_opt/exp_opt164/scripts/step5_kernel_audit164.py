"""exp159 HIP resource audit: gemv_col256.hip + nemochonk_decode.hip + viterbi_col256_151.hip."""
from __future__ import annotations
import os, sys, json, re, subprocess, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import common164 as C


def main():
    out = C.RES / 'step5_kernel_audit164.jsonl'; out.unlink(missing_ok=True)
    work = ROOT / '.welq_build/audit164'; work.mkdir(parents=True, exist_ok=True)
    incs = subprocess.run([C.PY, '-c', "from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],
                          capture_output=True, text=True).stdout.strip()
    incs += ' -isystem ' + str(ROOT / 'exp_opt/exp_opt1/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/include')
    hipcc = str(ROOT / 'exp_opt/exp_opt1/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/bin/hipcc')
    if not Path(hipcc).exists(): hipcc = '/opt/rocm/bin/hipcc'
    targets = [('gemv_col256.hip', ['-DWELQ_LOGN=7']), ('gemv_col256.hip', ['-DWELQ_LOGN=10']),
               ('nemochonk_decode.hip', ['-DWELQ_LOGN=10']),
               ('viterbi_col256_151.hip', ['-DWELQ_LOGN=10']), ('nemotron_decode151.hip', ['-DWELQ_LOGN=10'])]
    rows = []; all_ok = True; total_fun = 0
    for fname, extra in targets:
        src = ROOT / 'welq/kernels' / fname
        orig = src.read_text().replace('#include <ATen/cuda/CUDAContext.h>', '#include <ATen/hip/HIPContext.h>')
        tag = fname.replace('.', '_') + ('_l7' if '7' in ' '.join(extra) else '_l10')
        gen = work / f'{tag}_audit.hip'; gen.write_text(orig); obj = work / f'{tag}_audit.o'
        cmd = (f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME={tag} -DTORCH_API_INCLUDE_EXTENSION_H "
               f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC "
               "-DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 "
               "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 "
               + ' '.join(extra) + " -Rpass-analysis=kernel-resource-usage "
               f"-c {gen.resolve()} -o {obj.resolve()}")
        env = os.environ.copy(); env['PYTORCH_CUDA_ALLOC_CONF'] = ''
        r = subprocess.run(['bash', '-lc', f"source {ROOT / 'exp_opt/exp_opt1/configs/baseline.env'} && {cmd}"],
                           capture_output=True, text=True, timeout=3600, env=env)
        txt = r.stderr + r.stdout
        (work / f'{tag}_compile.out').write_text(txt)
        nfun = 0; ok_all = (r.returncode == 0); bad = []
        seen = set()
        for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)', txt, re.S):
            nm = m.group(1); body = m.group(2)
            def grab(pat):
                mm = re.search(pat, body); return int(mm.group(1)) if mm else None
            d = dict(vgpr=grab(r'VGPRs:\s*(\d+)'), sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
                     priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
                     spillV=grab(r'VGPRs Spill:\s*(\d+)'), spillS=grab(r'SGPRs Spill:\s*(\d+)'))
            if all(v is not None for v in d.values()):
                if nm in seen: continue
                seen.add(nm); nfun += 1
                ok = d['priv'] == 0 and d['spillV'] == 0 and d['spillS'] == 0
                if not ok: ok_all = False; bad.append((nm, d))
                rows.append(dict(kind='resource164', file=fname, target=tag, name=nm,
                                 compile_rc=r.returncode, **d, zero_spills_priv=bool(ok)))
            else:
                ok_all = False; bad.append((nm, d))
        total_fun += nfun; all_ok = all_ok and ok_all
        rows.append(dict(kind='resource_file_summary164', file=fname, target=tag, compile_rc=r.returncode,
                         n_functions=nfun, zero_spills_priv=bool(ok_all), bad=bad[:3],
                         source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
        print('AUDIT164', tag, 'rc', r.returncode, 'funcs', nfun, 'ok', ok_all, 'bad', bad[:2], flush=True)
    rows.append(dict(kind='resource_global_summary164', n_functions=total_fun,
                     files=len(targets), zero_spills_priv=bool(all_ok), all_ok=bool(all_ok)))
    with open(out, 'w') as f:
        for x in rows: f.write(json.dumps(x, sort_keys=True) + '\n')
    print('AUDIT164_DONE total', total_fun, 'all_ok', all_ok, flush=True)
    if not all_ok or total_fun == 0: raise SystemExit(1)


if __name__ == '__main__':
    main()
