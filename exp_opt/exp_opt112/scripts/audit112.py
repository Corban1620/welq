"""exp112: compile welqengine112.cu with kernel-resource-usage and record VGPR/SGPR/priv/spill for all kernels."""
import json,re,subprocess,os
from pathlib import Path
RES=Path('../exp_opt112/results'); WORK=Path('../exp_opt112/work')
PY='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt1/.venv/bin/python'
incs=subprocess.run([PY,'-c',"from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],capture_output=True,text=True).stdout.strip()
incs+=' -isystem /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt1/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/include'
CU=str(Path('scripts/welqengine112.hip').resolve())
cmd=(f"/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt1/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/bin/hipcc "
 "-DWITH_HIP -DTORCH_EXTENSION_NAME=welqengine112 -DTORCH_API_INCLUDE_EXTENSION_H "
 f"{incs} -isystem /usr/include/python3.14 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC -DCUDA_HAS_FP16=1 "
 "-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 "
 "-std=c++20 --offload-arch=gfx1201 -fno-gpu-rdc -O3 -Rpass-analysis=kernel-resource-usage "
 f"-c {CU} -o {WORK}/audit112_engine.o")
r=subprocess.run(['bash','-lc',f"source ../exp_opt1/configs/baseline.env && {cmd}"],capture_output=True,text=True,timeout=900)
txt=r.stderr+r.stdout
(RES/'resource_usage112_raw.txt').write_text(txt)
print('compile rc',r.returncode,'lines',len(txt.splitlines()),flush=True)
# print interesting lines
for l in txt.splitlines():
    if any(k in l for k in ('Function Name','VGPRs','SGPRs','Spilled','private_segment','Occupancy','LDS Size')):
        print(l[:250],flush=True)
# parse blocks
res={}
for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)',txt,re.S):
    name=m.group(1); body=m.group(2)
    def grab(pat):
        mm=re.search(pat,body)
        return int(mm.group(1)) if mm else None
    d=dict(vgpr=grab(r'VGPRs:\s*(\d+)'),sgpr=grab(r'TotalSGPRs:\s*(\d+)'),
           lds=grab(r'LDS Size \[bytes/block\]:\s*(\d+)'),priv=grab(r'ScratchSize \[bytes/lane\]:\s*(\d+)'),
           spillV=grab(r'VGPRs Spill:\s*(\d+)'),spillS=grab(r'SGPRs Spill:\s*(\d+)'),
           occ_est=grab(r'Occupancy \[waves/SIMD\]:\s*(\d+)'))
    if all(v is not None for v in d.values()): res[name]=d
lf=open(RES/'audit112.jsonl','w')
if res:
    for name,d in res.items():
        rec=dict(kind='resource112',name=name,vgpr=d['vgpr'],sgpr=d['sgpr'],lds=d['lds'],
                 priv=d['priv'],spillV=d['spillV'],spillS=d['spillS'],occ_est=d['occ_est'])
        lf.write(json.dumps(rec)+'\n'); print(rec,flush=True)
else:
    lf.write(json.dumps(dict(kind='resource112_raw',compile_rc=r.returncode,lines=[l for l in txt.splitlines() if 'VGPR' in l or 'SGPR' in l or 'Spill' in l or 'Function Name' in l][:100]))+'\n')
lf.close(); print('AUDIT112 DONE',flush=True)
