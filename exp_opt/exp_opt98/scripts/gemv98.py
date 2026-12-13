"""exp98 driver: build v3 extension, parity + cold-cache bench for load/tree/C1/C2 on 4 shapes (re-encoded L1 weights)."""
import sys,os,json,time,gc,torch,importlib.util
sys.path[:0]=['../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder
from fastcore.pack import unpack8_fast
from pathlib import Path
WORK=Path('../exp_opt98/work'); RES=Path('../exp_opt98/results')
def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def median(v):
    v=sorted(v); return v[len(v)//2]
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    ext=load(name='gemv98ext',sources=[str(Path('scripts/gemv98.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild98'),verbose=False)
    print('ext98 loaded %.0fs'%(time.time()-t00),flush=True)
    gm97=loadmod('gm97','../exp_opt97/scripts/gemv97.py')
    coder=LeaderCoder(32)
    tabs=gm97.build_tables(coder)
    absmod=loadmod('abs98','scripts/abs_lut98.py')
    # build ABS_LUT (magnitude entries, bit31=base_par for half)
    lut_entries=[]; lut_off=[0]; blk_all=[]
    for k in range(10):
        half,integ=absmod.build_shell(k)
        blk=[128*len(half)]
        for nnz in range(8,-1,-1):
            blk.append((1<<nnz)*len(integ.get(nnz,[])))
        blk_all.extend(blk)
        for u in half:
            lut_entries.append(absmod.pack_u32(u))
        for nnz in range(8,-1,-1):
            for u in integ.get(nnz,[]): lut_entries.append(absmod.pack_u32(u))
        lut_off.append(len(lut_entries))
    abs_lut_t=torch.tensor(np.array(lut_entries,dtype=np.uint32),device='cuda')
    abs_off_t=torch.tensor(np.array(lut_off,dtype=np.int32),device='cuda')
    abs_blk_t=torch.tensor(np.array(blk_all,dtype=np.int32),device='cuda')
    tabs=tabs+[abs_lut_t,abs_off_t,abs_blk_t]
    print('tabs ready, lut entries',len(lut_entries),'%.0fs'%(time.time()-t00),flush=True)
    saved=torch.load(str(WORK/'abs_lut98.pt'),weights_only=False,map_location='cpu')
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    torch.manual_seed(7)
    lf=open(RES/'gemv98.jsonl','a')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    for sname,key in shapes:
        ent=saved[key]; pu=ent['packed_u64']
        M=int(ent['su'].numel()); N=int(ent['sv'].numel())
        # reference from ORIGINAL v95 packed (same weights)
        pu0=ckpt['matrices'][key]['packed_u64']
        hi0=pu0[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu0[...,1].numpy().astype(np.uint64).reshape(-1)
        rw0,k0=unpack8_fast(hi0,lo0)
        V=coder.decode(k0.reshape(-1),rw0.reshape(-1)).astype(np.float32)
        su=ent['su'].float(); sv=ent['sv'].float()
        din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
        x=torch.randn(N)
        Vt=torch.from_numpy(V).reshape(M,N).to('cuda:0')
        Dc=torch.ones(N,device='cuda:0')
        Wfull=decode_U85(Vt,su.to('cuda:0'),sv.to('cuda:0'),Dc,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_ref=(Wfull@x.to('cuda:0')).float().cpu()
        packed_t=pu.to('cuda:0'); su_t=su.to('cuda:0'); sv_t=sv.to('cuda:0'); xg=x.to('cuda:0')
        xrot=torch.empty(N,device='cuda:0'); yrot=torch.empty(M,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
        ext.launch_wht_pre(xg,din_t.to('cuda:0'),sv_t,xrot)
        packed_tr=packed_t.permute(1,0,2).contiguous()
        packed_orig=pu0.to('cuda:0')
        for (mode,path,layout,splitk,lab) in [(2,0,0,1,'A'),(2,1,0,1,'C1'),(2,2,0,1,'C2'),(2,1,1,1,'C1T'),(2,2,1,1,'C2T')]:
            pk = packed_orig if lab=='A' else (packed_tr if layout==1 else packed_t)
            yr = torch.empty(M*max(splitk,1),device='cuda:0') if splitk>1 else yrot
            ext.launch_gemv(pk,su_t,xrot,yr,mode,path,layout,splitk,tabs)
            torch.cuda.synchronize()
            if splitk>1: ext.launch_reduce(yr,su_t,yrot,splitk); torch.cuda.synchronize()
            ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
            yk=yout.cpu()
            cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
            rec=dict(kind='parity',shape=sname,key=key,label=lab,mode=mode,path=path,layout=layout,splitk=splitk,cos=cos,rel_L2=rel,maxdiff=mx)
            lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
        # bench: modes list (mode,path,layout,splitk,label)
        bench_cfgs=[(0,0,0,1,'load0'),(0,P0:=0,1,1,'loadT'),(1,0,0,1,'tree0'),(1,0,1,1,'treeT'),
                    (1,0,0,4,'treeSK4'),(1,0,0,16,'treeSK16'),
                    (2,0,0,1,'A'),(2,1,0,1,'C1'),(2,2,0,1,'C2'),(2,1,1,1,'C1T'),(2,2,1,1,'C2T'),(2,1,0,4,'C1SK4'),(2,2,0,4,'C2SK4')]
        pbytes=int(pu.numel()*8)
        ncopy=max(2,int(90e6//max(pbytes,1))+1)
        copies=[packed_t.clone() for _ in range(ncopy)]
        copiesT=[packed_tr.clone() for _ in range(ncopy)]
        for mode,path,layout,splitk,lab in bench_cfgs:
            src_copies = copiesT if layout==1 else copies
            yr = torch.empty(M*max(splitk,1),device='cuda:0') if splitk>1 else yrot
            for _ in range(5): ext.launch_gemv(src_copies[0],su_t,xrot,yr,mode,path,layout,splitk,tabs)
            torch.cuda.synchronize()
            ts=[]
            for it in range(50):
                s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
                s.record(); ext.launch_gemv(src_copies[it%ncopy],su_t,xrot,yr,mode,path,layout,splitk,tabs)
                if splitk>1: ext.launch_reduce(yr,su_t,yrot,splitk)
                e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
            med=median(ts)
            rec=dict(kind='bench',shape=sname,key=key,label=lab,mode=mode,path=path,layout=layout,splitk=splitk,
                     median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1),pct_peak=round(pbytes/(med*1e-6)/640e9*100,1),ncopy=ncopy)
            lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
            del yr; gc.collect(); torch.cuda.empty_cache()
        del copies,copiesT,V,Vt,Wfull,packed_t,packed_tr; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('GEMV98 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
