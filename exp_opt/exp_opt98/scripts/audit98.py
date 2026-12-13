"""exp98 Step0: compile exp97 kernel with -Rpass-analysis=kernel-resource-usage; grep ISA for div libcalls."""
import sys,os,json,time,subprocess,glob
from pathlib import Path
WORK=Path('../exp_opt98/work'); RES=Path('../exp_opt98/results')
def main():
    t00=time.time()
    inc=subprocess.run(['../exp_opt1/.venv/bin/python','-c','import torch.utils.cpp_extension as e,sysconfig; print(" ".join(f"-I{p}" for p in e.include_paths()+[sysconfig.get_paths()["include"]]))'],capture_output=True,text=True).stdout.strip()
    srcf='../exp_opt97/scripts/gemv97.cu'
    out=subprocess.run(['hipcc','-O3','-std=c++20','--offload-arch=gfx1201','-Rpass-analysis=kernel-resource-usage','-c',srcf,'-o',str(WORK/'gemv97_res.o')]+inc.split(),capture_output=True,text=True)
    txt=out.stdout+out.stderr
    open(RES/'resource_usage_raw.txt','w').write(txt)
    lines=[l for l in txt.splitlines() if 'gemv_kernel' in l or 'wht_' in l or 'VGPR' in l or 'SGPR' in l or 'LDS' in l or 'private' in l or 'Occupancy' in l]
    lf=open(RES/'audit98.jsonl','a')
    cur=None; rec={}
    for l in txt.splitlines():
        if 'gemv_kernel' in l or 'wht_pre_kernel' in l or 'wht_post_kernel' in l:
            if cur: lf.write(json.dumps(cur)+chr(10))
            cur=dict(kernel=l.strip()[-120:])
        elif cur is not None and ('VGPR' in l or 'SGPR' in l or 'LDS' in l.lower() or 'private' in l.lower() or 'Occupancy' in l):
            cur['line_'+l.strip().split(':')[0][-40:]]=l.strip()
    if cur: lf.write(json.dumps(cur)+chr(10))
    # ISA div libcall check
    out2=subprocess.run(['hipcc','-O3','-std=c++20','--offload-arch=gfx1201','-S',srcf,'-o',str(WORK/'gemv97.s')]+inc.split(),capture_output=True,text=True)
    isa=''
    p=WORK/'gemv97.s'
    if p.exists(): isa=p.read_text(errors='ignore')
    divcalls={}
    for sym in ['__udivti3','__umodti3','__udivdi3','__umoddi3']:
        divcalls[sym]=isa.count(sym)
    lf.write(json.dumps(dict(kind='isa_divcalls',**divcalls))+chr(10)); lf.flush()
    waves=dict(k_proj_M1024_blocks=(1024+3)//4,down_M4096_blocks=(4096+3)//4)
    waves['k_waves']=waves['k_proj_M1024_blocks']*4; waves['down_waves']=waves['down_M4096_blocks']*4
    lf.write(json.dumps(dict(kind='waves',**waves))+chr(10)); lf.flush(); lf.close()
    print('divcalls',divcalls,'waves',waves,'%.0fs'%(time.time()-t00),flush=True)
    print('AUDIT98 DONE',flush=True)
if __name__=='__main__': main()
