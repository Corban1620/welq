"""exp100 Step2 driver: Prefix8/E8P streams from L1 v95 weights, parity (WHT path), cold-cache benches."""
import sys,os,json,time,gc,torch,importlib.util,shutil
sys.path[:0]=['../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from packed79 import q_e8_fast
from fastcore.pack import unpack8_fast, CodecGPU
from quant100 import CB, encode_prefix_torch, decode_prefix_torch, nearest_points, quantize_initb_prefix, pack_prefix_codes, pack_e8p16_codes
from pathlib import Path
WORK=Path('../exp_opt100/work'); RES=Path('../exp_opt100/results')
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
    shutil.rmtree(str(WORK/'extbuild100'),ignore_errors=True)
    ext=load(name='gemv100ext',sources=[str(Path('scripts/gemv100.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild100'),verbose=False)
    print('ext100 loaded %.0fs'%(time.time()-t00),flush=True)
    cbobj=CB(); best=cbobj.best
    cfg=cbobj.configs[best]; counts=cfg['counts']; widths=cfg['widths']
    bases=[]; b=0
    for c in counts: bases.append(b); b+=c
    lut_entries=int(bases[-1]+counts[-1])
    cfgvec=[bases[0],bases[1],bases[2],bases[3],widths[0],widths[1],widths[2],widths[3]]
    dpt=torch.load(str(WORK/'prefix100.pt'),weights_only=False,map_location='cpu')
    elig_t=torch.tensor(dpt['packed_u32'],dtype=torch.uint32,device='cuda')
    elig256=elig_t[:256].contiguous()
    cg=CodecGPU()
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    lf=open(RES/'driver100.jsonl','a')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    for sname,key in shapes:
        ent0=ckpt['matrices'][key]
        pu0=ent0['packed_u64']; M=int(pu0.shape[0]); ng=int(pu0.shape[1]); N=ng*64
        hi0=pu0[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu0[...,1].numpy().astype(np.uint64).reshape(-1)
        rw0,k0=unpack8_fast(hi0,lo0)
        Vt=cg.decode(torch.from_numpy(k0.reshape(-1)).to('cuda:0'),torch.from_numpy(rw0.reshape(-1)).to('cuda:0')).reshape(M,N).float()
        del rw0,k0,hi0,lo0
        # Prefix stream (InitB per-group Delta)
        qr=quantize_initb_prefix(Vt,best,chunk_rows=512)
        Vhat=qr['Vhat']; tidx=qr['tidx'].cpu().numpy(); s8=qr['s8'].cpu().numpy()
        words=pack_prefix_codes(tidx,s8,best,M,ng,gpg=8)
        pk=torch.from_numpy(words.copy()).to('cuda:0')  # [M,ng,4] uint32 viewed as uint4 stream
        dg_t=qr['Delta'].reshape(-1).contiguous()
        # E8P stream (per-row Delta sweep)
        Xb=Vt.reshape(-1,8)
        rowrms=Vt.square().mean(1).sqrt()
        def e8p_at_c(c):
            Dr=(c*rowrms).clamp_min(1e-6)
            Db=Dr.repeat_interleave(N//8)
            cur=Xb/Db.unsqueeze(-1)
            for _ in range(16):
                P=nearest_points(cur,torch.ones_like(Db))
                # nearest_points expects X/Delta; here cur already scaled: use Delta=1 on cur
                tidx_,s8_,hit_=encode_prefix_torch(P)
                bad=(~hit_)|(tidx_>255)
                if not bool(bad.any()): break
                cur=torch.where(bad.unsqueeze(-1),cur*0.92,cur)
            Vh=(Db.unsqueeze(-1)*P).reshape(M,N)
            mse=float(((Vt-Vh)**2).mean())
            return mse,Dr,P,tidx_,s8_
        bestc=None
        for c in np.exp(np.linspace(np.log(0.55),np.log(1.05),11)):
            mse,Dr,P,tidx_,s8_=e8p_at_c(float(c))
            if bestc is None or mse<bestc[0]: bestc=(mse,float(c),Dr,P,tidx_,s8_)
        mse_e8p,c_e8p,Dr_e8p,P_e8p,tidx_e,s8_e=bestc
        words_e=pack_e8p16_codes(tidx_e.cpu().numpy(),s8_e.cpu().numpy(),M,ng)
        pk_e=torch.from_numpy(words_e.copy()).to('cuda:0')
        # parity (WHT path): ref via decode_U85 on unit/dequant matrices
        din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
        torch.manual_seed(7); x=torch.randn(N)
        xg=x.to('cuda:0')
        onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0')
        WrefP=decode_U85(Vhat,onesM,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_refP=(WrefP@xg).float().cpu()
        xrot=torch.empty(N,device='cuda:0'); yrot=torch.empty(M,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
        ext.launch_wht_pre(xg,din_t.to('cuda:0'),onesN,xrot); torch.cuda.synchronize()
        xhalf=(xrot*0.5).contiguous()
        ext.launch_prefix8(pk,onesM,xhalf,yrot,1,32,0,0,8,lut_entries,cfgvec,elig_t,dg_t); torch.cuda.synchronize()
        ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
        yk=yout.cpu()
        cos=float((yk@y_refP)/(yk.norm()*y_refP.norm())); rel=float((yk-y_refP).norm()/y_refP.norm()); mx=float((yk-y_refP).abs().max())
        log(lf,dict(kind='parity',shape=sname,label=f'Prefix8_{best}',cos=cos,rel_L2=rel,maxdiff=mx))
        # E8P parity
        WrefE=decode_U85(P_e8p.reshape(M,N),Dr_e8p,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_refE=(WrefE@xg).float().cpu()
        ext.launch_e8p16(pk_e,Dr_e8p,xhalf,yrot,1,32,0,elig256); torch.cuda.synchronize()
        ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
        yk=yout.cpu()
        cos=float((yk@y_refE)/(yk.norm()*y_refE.norm())); rel=float((yk-y_refE).norm()/y_refE.norm()); mx=float((yk-y_refE).abs().max())
        log(lf,dict(kind='parity',shape=sname,label='E8P_fixed16',cos=cos,rel_L2=rel,maxdiff=mx,c_e8p=round(c_e8p,3)))
        # benches
        pbytes=int(words.size*4); pbytes_e=int(words_e.size*4)
        def pool(base):
            nc=max(2,int(90e6//max(int(base.numel()*4),1))+1)
            return [base.clone() for _ in range(nc)]
        copiesP=pool(pk); copiesE=pool(pk_e)
        pkT=pk.permute(1,0,2).contiguous(); copiesPT=pool(pkT)
        runs=[]
        runs.append(('prefix_load',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,0,32,0,0,8,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
        runs.append(('prefix_T32_U8_g',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,32,0,0,8,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
        runs.append(('prefix_T32_U8_lds',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,32,1,0,8,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
        runs.append(('prefix_T32_U2_g',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,32,0,0,2,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
        runs.append(('prefix_T32_U1_g',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,32,0,0,1,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
        runs.append(('prefix_T16_U8_g',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,16,0,0,8,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
        runs.append(('e8p_load',lambda p: ext.launch_e8p16(p,Dr_e8p,xhalf,yrot,0,32,0,elig256),copiesE,pbytes_e))
        runs.append(('e8p_T32',lambda p: ext.launch_e8p16(p,Dr_e8p,xhalf,yrot,1,32,0,elig256),copiesE,pbytes_e))
        runs.append(('e8p_T16',lambda p: ext.launch_e8p16(p,Dr_e8p,xhalf,yrot,1,16,0,elig256),copiesE,pbytes_e))
        if sname in ('down','gate'):
            runs.append(('prefix_T8_U8_g',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,8,0,0,8,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
            runs.append(('prefix_T4_U8_g',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,4,0,0,8,lut_entries,cfgvec,elig_t,dg_t),copiesP,pbytes))
            runs.append(('prefix_T32_U8_L1',lambda p: ext.launch_prefix8(p,onesM,xhalf,yrot,1,32,0,1,8,lut_entries,cfgvec,elig_t,dg_t),copiesPT,pbytes))
            runs.append(('e8p_T8',lambda p: ext.launch_e8p16(p,Dr_e8p,xhalf,yrot,1,8,0,elig256),copiesE,pbytes_e))
        for lab,fn,cps,pb in runs:
            med=bench_rot(fn,cps)
            log(lf,dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pb/(med*1e-6)/1e9,1),pbytes=pb))
        # BF16 matvec ref (dequant Vhat bf16 plain GEMV proxy + true W bf16 via Vt scales: use WrefP bf16)
        Wbf=WrefP.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
        medbf=bench_rot(lambda w: (w@xb),[Wbf])
        log(lf,dict(kind='bench',shape=sname,label='BF16matvec',median_us=round(medbf,1)))
        del Vt,Vhat,WrefP,WrefE,pk,pk_e,pkT,copiesP,copiesE,copiesPT,Wbf
        gc.collect(); torch.cuda.empty_cache()
        print(sname,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('DRIVER100 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
