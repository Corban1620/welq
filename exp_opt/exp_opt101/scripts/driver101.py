"""exp101 Step2 driver: Sym8-256 + Sym8-1024 streams from L1 v95 weights, parity, cold-cache benches."""
import sys,os,json,time,gc,torch,importlib.util,shutil
sys.path[:0]=['../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from fastcore.pack import unpack8_fast, CodecGPU
from quant101 import CB101, quantize_stream_V, pack_codes
from pathlib import Path
WORK=Path('../exp_opt101/work'); RES=Path('../exp_opt101/results')
def median(v):
    v=sorted(v); return v[len(v)//2]
def bench_rot(fn,copies,iters=50,warm=5):
    for _ in range(warm): fn(copies[0])
    torch.cuda.synchronize(); ts=[]
    for it in range(iters):
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record(); fn(copies[it%len(copies)]); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
    return median(ts)
def log(lf,rec):
    lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild101'),ignore_errors=True)
    ext=load(name='gemv101ext',sources=[str(Path('scripts/gemv101.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild101'),verbose=False)
    print('ext101 loaded %.0fs'%(time.time()-t00),flush=True)
    cb=CB101()
    def elig_u32(name):
        h=cb['templates'][name].to(torch.float16).cpu().numpy()
        return torch.from_numpy(np.ascontiguousarray(h).view(np.uint32).copy()).to('cuda:0')
    elig={'Sym8-256':elig_u32('Sym8-256'),'Sym8-1024':elig_u32('Sym8-1024')}
    Cnum={'Sym8-256':256,'Sym8-1024':1024}
    cg=CodecGPU()
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    lf=open(RES/'driver101.jsonl','a')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    for sname,key in shapes:
        ent0=ckpt['matrices'][key]
        pu0=ent0['packed_u64']; M=int(pu0.shape[0]); ng=int(pu0.shape[1]); N=ng*64
        hi0=pu0[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu0[...,1].numpy().astype(np.uint64).reshape(-1)
        rw0,k0=unpack8_fast(hi0,lo0)
        Vt=cg.decode(torch.from_numpy(k0.reshape(-1)).to('cuda:0'),torch.from_numpy(rw0.reshape(-1)).to('cuda:0')).reshape(M,N).float()
        del rw0,k0,hi0,lo0
        din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
        torch.manual_seed(7); x=torch.randn(N); xg=x.to('cuda:0')
        onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0')
        xrot=torch.empty(N,device='cuda:0'); yrot=torch.empty(M,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
        ext.launch_wht_pre(xg,din_t.to('cuda:0'),onesN,xrot); torch.cuda.synchronize()
        xh2=xrot.to(torch.float16).view(torch.int32).contiguous()
        empty=torch.empty(0,dtype=torch.float32,device='cuda:0')
        empty32=torch.empty(0,dtype=torch.int32,device='cuda:0')
        for kind in ['Sym8-256','Sym8-1024']:
            qr=quantize_stream_V(Vt,kind,chunk_rows=512)
            Vhat=qr['Vhat']; beta=qr['beta']
            codes=pack_codes(qr['tidx'].cpu().numpy(),qr['s8'].cpu().numpy(),kind,M,ng)  # [M,ng*8] uint16
            pk=torch.from_numpy(codes.copy()).to('cuda:0')
            pkT=pk.reshape(M,ng,8).permute(1,0,2).reshape(ng*M,8).contiguous().reshape(ng,M,8).reshape(-1) if False else pk.reshape(M,ng,8).permute(1,0,2).contiguous().view(-1)
            su_t=torch.full((M,),beta,device='cuda:0')
            # parity fp16-x
            yrot.zero_()
            ext.launch_sym(pk,su_t,xh2,empty,yrot,1,32,0,1,int(kind.split('-')[1]),0,8,Cnum[kind],elig[kind]); torch.cuda.synchronize()
            ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
            Wref=decode_U85(Vhat,onesM,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
            y_ref=(Wref@xg).float().cpu(); yk=yout.cpu()
            cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
            log(lf,dict(kind='parity',shape=sname,label=f'{kind}_fp16x',cos=cos,rel_L2=rel,maxdiff=mx,beta=round(beta,4)))
            # parity fp32-x
            yrot.zero_()
            ext.launch_sym(pk,su_t,empty32,xrot.contiguous(),yrot,1,32,0,0,int(kind.split('-')[1]),0,8,Cnum[kind],elig[kind]); torch.cuda.synchronize()
            ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
            yk=yout.cpu()
            cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
            log(lf,dict(kind='parity',shape=sname,label=f'{kind}_fp32x',cos=cos,rel_L2=rel,maxdiff=mx))
            # benches
            pbytes=int(pk.numel()*2)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            copiesT=[pkT.clone() for _ in range(nc)]
            K=int(kind.split('-')[1])
            runs=[
                (f'{kind}_load',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,0,32,0,1,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U8g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U8lds',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,1,1,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T16U8g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,16,0,1,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T16U8lds',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,16,1,1,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T8U8g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,8,0,1,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U2g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,K,0,2,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U1g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,K,0,1,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U4g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,K,0,4,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U8fp32x',lambda p: ext.launch_sym(p,su_t,empty32,xrot.contiguous(),yrot,1,32,0,0,K,0,8,Cnum[kind],elig[kind]),copies,pbytes),
                (f'{kind}_T32U8L1',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,K,1,8,Cnum[kind],elig[kind]),copiesT,pbytes),
            ]
            if sname not in ('down','gate'):
                runs=[r for r in runs if r[0].endswith(('_load','T32U8g','T16U8g','T32U1g')) or 'fp32x' in r[0]]
            for lab,fn,cps,pb in runs:
                med=bench_rot(fn,cps)
                log(lf,dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pb/(med*1e-6)/1e9,1),pbytes=pb))
            Wbf=Wref.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
            medbf=bench_rot(lambda w: (w@xb),[Wbf])
            log(lf,dict(kind='bench',shape=sname,label=f'BF16matvec_{kind}',median_us=round(medbf,1)))
            del qr,Vhat,pk,pkT,copies,copiesT,Wref,Wbf; gc.collect(); torch.cuda.empty_cache()
        del Vt; gc.collect(); torch.cuda.empty_cache()
        print(sname,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('DRIVER101 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
