import json,re,subprocess,os
from pathlib import Path
RES=Path('../exp_opt99/results'); WORK=Path('../exp_opt99/work')
PY='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt1/.venv/bin/python'
lf=open(RES/'audit99.jsonl','a')
incs=subprocess.run([PY,'-c',"from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],capture_output=True,text=True).stdout.strip()
CU=str(Path('../exp_opt98/scripts/gemv98.cu').resolve())
cmd=(f"amdclang++ -isystem /usr/include/python3.14 -O3 --offload-arch=gfx1201 -Rpass-analysis=kernel-resource-usage "
 "-DWITH_HIP -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 "
 f"-DTORCH_EXTENSION_NAME=gemv98ext -DTORCH_API_INCLUDE_EXTENSION_H -std=c++20 -fno-gpu-rdc -fPIC -xc++ {CU} {incs} -c -o {WORK}/audit98_gemv98.o")
r=subprocess.run(['bash','-lc',f"source ../exp_opt1/configs/baseline.env && {cmd}"],capture_output=True,text=True,timeout=900)
txt=r.stderr+r.stdout
(RES/'resource_usage99_raw.txt').write_text(txt)
print('compile rc',r.returncode,'lines',len(txt.splitlines()),flush=True)
for l in txt.splitlines()[:20]: print(repr(l)[:200])
# generic parse: find VGPRs/SGPRs mentions with kernel names nearby
res={}
for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)',txt,re.S):
    name=m.group(1); body=m.group(2); d={}
    for key in ['VGPRs','SGPRs','LDS Size','Spilled VGPRs','Spilled SGPRs','Occupancy','private_segment_fixed_size']:
        mm=re.search(rf'{key}[^\d]*(\d+)',body)
        if mm: d[key]=int(mm.group(1))
    if d: res[name]=d
if res:
    lf.write(json.dumps(dict(kind='resource_usage_98c',kernels=res,compile_rc=r.returncode))+chr(10)); lf.flush()
    print(json.dumps(res,indent=1)[:2500],flush=True)
else:
    # fallback: dump lines containing VGPR
    vlines=[l for l in txt.splitlines() if 'VGPR' in l or 'SGPR' in l or 'Occupancy' in l or 'Spilled' in l][:40]
    lf.write(json.dumps(dict(kind='resource_usage_98c_rawlines',lines=vlines,compile_rc=r.returncode))+chr(10)); lf.flush()
    print('\n'.join(vlines)[:2500],flush=True)
lf.close(); print('AUDIT99C DONE',flush=True)
