"""exp100 Step0: Dk9 down_proj with UROLL=1 vs default(unroll8) cold-cache + VGPR audit hook."""
import sys,os,json,time,gc,torch,importlib.util,shutil
sys.path[:0]=['../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
WORK=Path('../exp_opt100/work'); RES=Path('../exp_opt100/results')
def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def median(v):
    v=sorted(v); return v[len(v)//2]
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild100'),ignore_errors=True)
    ext=load(name='gemv100ext',sources=[str(Path('scripts/gemv100.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild100'),verbose=False)
    print('ext100 loaded %.0fs'%(time.time()-t00),flush=True)
    gm97=loadmod('gm97','../exp_opt97/scripts/gemv97.py')
    from sphere79 import LeaderCoder
    coder=LeaderCoder(32); tabs=gm97.build_tables(coder)
    absmod=loadmod('abs98','../exp_opt98/scripts/abs_lut98.py')
    le=[]; lo=[0]; ba=[]
    for k in range(10):
        half,integ=absmod.build_shell(k)
        blk=[128*len(half)]
        for nnz in range(8,-1,-1): blk.append((1<<nnz)*len(integ.get(nnz,[])))
        ba.extend(blk)
        for u in half: le.append(absmod.pack_u32(u))
        for nnz in range(8,-1,-1):
            for u in integ.get(nnz,[]): le.append(absmod.pack_u32(u))
        lo.append(len(le))
    tabs=tabs+[torch.tensor(np.array(le,dtype=np.uint32),device='cuda'),torch.tensor(np.array(lo,dtype=np.int32),device='cuda'),torch.tensor(np.array(ba,dtype=np.int32),device='cuda')]
    t99=torch.load('../exp_opt99/work/tabs99.pt',weights_only=False,map_location='cpu')
    def ct(a,dt): return torch.tensor(a,dtype=dt,device='cuda')
    tabs=tabs+[ct(t99['pairM'],torch.uint64),ct(t99['pairS'],torch.uint8),ct(t99['Q4hiP'],torch.uint64),ct(t99['Q4loP'],torch.uint64),ct(t99['Q2hiP'],torch.uint64),ct(t99['Q2loP'],torch.uint64),ct(t99['PBpad'],torch.uint64),ct(t99['C4invHi'],torch.uint64),ct(t99['sdhi'],torch.uint8),ct(t99['cum4p'],torch.uint64),ct(t99['Q24p'],torch.uint64),ct(t99['PB5p'],torch.uint64),ct(t99['C1t'],torch.uint64),ct(t99['C2t'],torch.uint64),ct(t99['pairM5'],torch.uint64),ct(t99['pairS5'],torch.uint8),ct(t99['C4invLo'],torch.uint64)]
    OFF9=int(lo[10])
    streams=torch.load('../exp_opt99/work/dstreams99.pt',weights_only=False,map_location='cpu')
    st=streams['down_k9']
    pk=torch.from_numpy(np.ascontiguousarray(st['packed'])).to('cuda:0')
    sp=torch.from_numpy(np.ascontiguousarray(np.asarray(st['sparse']))).to('cuda:0')
    M=int(pk.shape[0]); N=int(pk.shape[1]*64)
    su_t=torch.ones(M,device='cuda:0'); xhalf=torch.randn(N,device='cuda:0')*0.5
    yrot=torch.zeros(M,device='cuda:0')
    pbytes=int(pk.numel()*8); ncopy=max(2,int(90e6//pbytes)+1)
    copies=[pk.clone() for _ in range(ncopy)]
    lf=open(RES/'step0_100.jsonl','a')
    for uroll,lab in [(8,'Dk9_unroll8_ref'),(1,'Dk9_unroll1')]:
        def run(pk_,uroll=uroll):
            ext.launch_gemv3(pk_,su_t,xhalf,yrot,2,32,0,0,OFF9,uroll,tabs)
            ext.launch_sparse(sp,su_t,xhalf,yrot)
        for _ in range(5): run(copies[0])
        torch.cuda.synchronize(); ts=[]
        for it in range(50):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); run(copies[it%ncopy]); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
        med=median(ts)
        rec=dict(kind='step0',label=lab,uroll=uroll,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
        # main-only too
        ts=[]
        for it in range(50):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); ext.launch_gemv3(copies[it%ncopy],su_t,xhalf,yrot,2,32,0,0,OFF9,uroll,tabs); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
        rec=dict(kind='step0',label=lab+'_mainonly',uroll=uroll,median_us=round(median(ts),1))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    lf.close(); print('STEP0 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
