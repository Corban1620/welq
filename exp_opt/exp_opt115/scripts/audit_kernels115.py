"""exp114 compile resource audit (-Rpass-analysis=kernel-resource-usage) for viterbi/gemv HIP kernels."""
import json,re,subprocess,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; RES=ROOT/'exp_opt/exp_opt115'/'results'; WORK=ROOT/'exp_opt/exp_opt115'/'work'
PY=str(ROOT/'exp_opt'/'exp_opt1'/'.venv'/'bin'/'python')
incs=subprocess.run([PY,'-c',"from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],capture_output=True,text=True).stdout.strip()
incs+=' -isystem '+str(ROOT/'exp_opt'/'exp_opt1'/'.venv'/'lib'/'python3.14'/'site-packages'/'_rocm_sdk_devel'/'include')
hipcc=str(ROOT/'exp_opt'/'exp_opt1'/'.venv'/'lib'/'python3.14'/'site-packages'/'_rocm_sdk_devel'/'bin'/'hipcc')
lf=open(RES/'audit115.jsonl','w')
def run_one(label,src,define,name):
    # produce the HIP-context include variant without committing generated *_hip.hip copies
    orig=Path(src).read_text().replace('#include <ATen/cuda/CUDAContext.h>','#include <ATen/hip/HIPContext.h>')
    gen=WORK/f'audit115_{label}_hip.hip'; gen.write_text(orig)
    CU=str(gen.resolve()); obj=WORK/f'audit115_{label}.o'
    cmd=(f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME={name} {define} -DTORCH_API_INCLUDE_EXTENSION_H "
         f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC -DCUDA_HAS_FP16=1 "
         "-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 "
         "-std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 -Rpass-analysis=kernel-resource-usage "
         f"-c {CU} -o {obj}")
    r=subprocess.run(['bash','-lc',f"source {ROOT/'exp_opt'/'exp_opt1'/'configs'/'baseline.env'} && {cmd}"],capture_output=True,text=True,timeout=1200)
    txt=r.stderr+r.stdout; (RES/f'resource_usage114_{label}_raw.txt').write_text(txt)
    print(label,'compile rc',r.returncode,'lines',len(txt.splitlines()),flush=True)
    res={}
    for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)',txt,re.S):
        name_=m.group(1); body=m.group(2)
        def grab(pat):
            mm=re.search(pat,body); return int(mm.group(1)) if mm else None
        d=dict(vgpr=grab(r'VGPRs:\s*(\d+)'),sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
               lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'),priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
               spillV=grab(r'VGPRs Spill:\s*(\d+)'),spillS=grab(r'SGPRs Spill:\s*(\d+)'),
               occ_est=grab(r'Occupancy \[waves/SIMD\]:\s*(\d+)'))
        if all(v is not None for v in d.values()): res[name_]=d
    if not res:
        lf.write(json.dumps(dict(kind='resource114',label=label,compile_rc=r.returncode,raw_tail=txt.splitlines()[-40:]))+'\n')
    for nm,d in res.items():
        rec=dict(kind='resource114',label=label,name=nm,vgpr=d['vgpr'],sgpr=d['sgpr'],lds=d['lds'],priv=d['priv'],spillV=d['spillV'],spillS=d['spillS'],occ_est=d['occ_est'])
        lf.write(json.dumps(rec,sort_keys=True)+'\n'); print(label,nm[:80],d,flush=True)
for label,src,define,name in [('viterbi',ROOT/'welq'/'kernels'/'viterbi_col256.hip','', 'viterbi_col256'),
                               ('gemv',ROOT/'welq'/'kernels'/'gemv_col256.hip','-DWELQ_LOGN=10','gemv_col256_l10')]:
    run_one(label,src,define,name)
lf.close(); print('AUDIT114 DONE',flush=True)
