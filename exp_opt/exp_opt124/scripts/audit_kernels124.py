"""exp124 compile resource audit (-Rpass-analysis=kernel-resource-usage) for upgraded
viterbi_col256.hip and gemv_col256.hip (WELQ_LOGN=7,10); asserts 0 priv/spills."""
import json,re,subprocess,os,sys
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES=ROOT/'exp_opt/exp_opt124'/'results'
WORK=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/audit124'); WORK.mkdir(parents=True,exist_ok=True)
PY=str(ROOT/'exp_opt'/'exp_opt1'/'.venv'/'bin'/'python')
incs=subprocess.run([PY,'-c',"from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],capture_output=True,text=True).stdout.strip()
incs+=' -isystem '+str(ROOT/'exp_opt'/'exp_opt1'/'.venv'/'lib'/'python3.14'/'site-packages'/'_rocm_sdk_devel'/'include')
hipcc=str(ROOT/'exp_opt'/'exp_opt1'/'.venv'/'lib'/'python3.14'/'site-packages'/'_rocm_sdk_devel'/'bin'/'hipcc')
out_path=RES/'step1_resource_audit124.jsonl'
lf=open(out_path,'w'); all_ok=True
def run_one(label,src,define,name):
    global all_ok
    orig=Path(src).read_text().replace('#include <ATen/cuda/CUDAContext.h>','#include <ATen/hip/HIPContext.h>')
    gen=WORK/f'audit124_{label}_hip.hip'; gen.write_text(orig)
    obj=WORK/f'audit124_{label}.o'
    cmd=(f"{hipcc} -DWITH_HIP -DTORCH_EXTENSION_NAME={name} {define} -DTORCH_API_INCLUDE_EXTENSION_H "
         f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC -DCUDA_HAS_FP16=1 "
         "-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 "
         "-std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 -Rpass-analysis=kernel-resource-usage "
         f"-c {gen.resolve()} -o {obj}")
    r=subprocess.run(['bash','-lc',f"source {ROOT/'exp_opt'/'exp_opt1'/'configs'/'baseline.env'} && {cmd}"],capture_output=True,text=True,timeout=2400)
    txt=r.stderr+r.stdout; (RES/f'resource_usage124_{label}_raw.txt').write_text(txt)
    print(label,'compile rc',r.returncode,'lines',len(txt.splitlines()),flush=True)
    n=0; okall=(r.returncode==0)
    for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)',txt,re.S):
        nm=m.group(1); body=m.group(2)
        def grab(pat):
            mm=re.search(pat,body); return int(mm.group(1)) if mm else None
        d=dict(vgpr=grab(r'VGPRs:\s*(\d+)'),sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
               lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'),priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
               spillV=grab(r'VGPRs Spill:\s*(\d+)'),spillS=grab(r'SGPRs Spill:\s*(\d+)'),
               occ_est=grab(r'Occupancy \[waves/SIMD\]:\s*(\d+)'))
        if all(v is not None for v in d.values()):
            n+=1; ok=(d['priv']==0 and d['spillV']==0 and d['spillS']==0)
            okall=okall and ok; all_ok=all_ok and ok
            rec=dict(kind='resource124',label=label,name=nm,compile_rc=r.returncode,**d,zero_spills_priv=bool(ok))
            lf.write(json.dumps(rec,sort_keys=True)+'\n')
            if not ok: print('BAD',label,nm,d,flush=True)
        else: print('UNPARSED',label,nm,d,flush=True)
    lf.write(json.dumps(dict(kind='resource_summary124',label=label,compile_rc=r.returncode,n_functions=n,zero_spills_priv=bool(okall)))+'\n'); lf.flush()
    print(label,'functions',n,'ok',okall,flush=True)
for label,src,define,name in [
    ('viterbi',ROOT/'welq/kernels/viterbi_col256.hip','','viterbi_col256'),
    ('gemv_l10',ROOT/'welq/kernels/gemv_col256.hip','-DWELQ_LOGN=10','gemv_col256_l10'),
    ('gemv_l7',ROOT/'welq/kernels/gemv_col256.hip','-DWELQ_LOGN=7','gemv_col256_l7'),
]:
    run_one(label,src,define,name)
lf.write(json.dumps(dict(kind='resource_global_summary124',zero_spills_priv=bool(all_ok)))+'\n'); lf.close()
print('AUDIT124 DONE all_ok',all_ok,flush=True)
sys.exit(0 if all_ok else 1)
