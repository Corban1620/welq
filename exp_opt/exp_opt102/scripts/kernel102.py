"""exp102 Step2: U4-vs-U8 Sym8-1024(-HT LUT), Sym8-2048, GScale2006/2069 benches + shared/fused WHT closure."""
import sys,os,json,time,gc,torch,shutil
sys.path[:0]=['../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from fastcore.pack import unpack8_fast, CodecGPU
from quant101 import quantize_stream_V
from pathlib import Path
WORK=Path('../exp_opt102/work'); RES=Path('../exp_opt102/results')
def median(v):
    v=sorted(v); return v[len(v)//2]
def bench_rot(fn,copies,iters=50,warm=5):
    for _ in range(warm): fn(copies[0])
    torch.cuda.synchronize(); ts=[]
    for it in range(iters):
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record(); fn(copies[it%len(copies)]); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
    return median(ts)
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild102'),ignore_errors=True)
    ext=load(name='gemv102ext',sources=[str(Path('scripts/gemv102.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild102'),verbose=False)
    print('ext102 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel102.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    d102=torch.load(str(WORK/'sym8_102.pt'),weights_only=False,map_location='cpu')
    d101=torch.load('../exp_opt101/work/sym8_101.pt',weights_only=False,map_location='cpu')
    def elig(name,src):
        h=src['templates'][name].to(torch.float16).cpu().numpy()
        return torch.from_numpy(np.ascontiguousarray(h).view(np.uint32).copy()).to('cuda:0')
    elig1024HT=elig('Sym8-1024-HT',d102); elig2048=elig('Sym8-2048-HT',d102)
    elig512HT=elig('Sym8-512-HT',d102)
    from quant102 import gs_table
    gtab2006=torch.tensor(gs_table('GScale2006'),dtype=torch.float32,device='cuda')
    gtab2069=torch.tensor(gs_table('GScale2069'),dtype=torch.float32,device='cuda')
    cg=CodecGPU()
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    # WHT micro-benches first
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.ones(N_,device='cuda:0'); sv=torch.ones(N_,device='cuda:0'); o=torch.empty(N_,device='cuda:0')
        med=bench_rot(lambda p: ext.launch_wht_pre(x,din,sv,o),[x])
        log(dict(kind='wht',what='pre',N=N_,median_us=round(med,1)))
    for M_ in (1024,4096,12288):
        y=torch.randn(M_,device='cuda:0'); dout=torch.ones(M_,device='cuda:0'); o=torch.empty(M_,device='cuda:0')
        med=bench_rot(lambda p: ext.launch_wht_post(y,dout,o),[y])
        log(dict(kind='wht',what='post',M=M_,median_us=round(med,1)))
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); sv=torch.randn(N_,device='cuda:0')
        med=bench_rot(lambda p: (x*sv).to(torch.float16),[x])
        log(dict(kind='wht',what='svscale_half',N=N_,median_us=round(med,1)))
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
        empty=torch.empty(0,dtype=torch.float32,device='cuda:0'); empty32=torch.empty(0,dtype=torch.int32,device='cuda:0')
        # --- Sym8-1024-HT stream (quantize via quant101-style with exp101 templates? use quant102 encode) ---
        from quant102 import encode_unit102, decode_unit102, CB102
        # beta sweep subsample for HT
        Xb=Vt.reshape(-1,8); sub=Xb[::8]
        best=None
        for beta in np.exp(np.linspace(np.log(0.3),np.log(1.6),13)):
            P,c,s=encode_unit102(sub/float(beta),'Sym8-1024-HT')
            mse=float(((sub-P*float(beta))**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        betaHT=best[1]
        P,c,s=encode_unit102(Xb/betaHT,'Sym8-1024-HT')
        Vhat=(P*betaHT).reshape(M,N)
        cod=((c.reshape(M,ng*8).cpu().numpy().astype(np.int64)<<6)|((s.reshape(M,ng*8).cpu().numpy().astype(np.int64)&7))|(((s.reshape(M,ng*8).cpu().numpy().astype(np.int64)>>4)&7)<<3)).astype(np.uint16)
        pk=torch.from_numpy(cod.copy()).to('cuda:0')
        pkT=pk.reshape(M,ng,8).permute(1,0,2).contiguous().view(-1)
        su_t=torch.full((M,),betaHT,device='cuda:0')
        # parity (fp16x + fp32x)
        Wref=decode_U85(Vhat,onesM,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_ref=(Wref@xg).float().cpu()
        for lab,xh,xf_,xmode in [('fp16x',xh2,empty,1),('fp32x',empty32,xrot.contiguous(),0)]:
            yrot.zero_()
            ext.launch_sym(pk,su_t,xh,xf_,yrot,1,32,0,xmode,1024,0,8,1024,elig1024HT); torch.cuda.synchronize()
            ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
            yk=yout.cpu()
            cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
            log(dict(kind='parity',shape=sname,label=f'Sym1024HT_{lab}',cos=cos,rel_L2=rel,maxdiff=mx))
        pbytes=int(pk.numel()*2)
        nc=max(2,int(90e6//max(pbytes,1))+1)
        copies=[pk.clone() for _ in range(nc)]; copiesT=[pkT.clone() for _ in range(nc)]
        runs=[
            ('HT_load',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,0,32,0,1,1024,0,8,1024,elig1024HT),copies),
            ('HT_T32U8g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,1024,0,8,1024,elig1024HT),copies),
            ('HT_T32U4g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,1024,0,4,1024,elig1024HT),copies),
            ('HT_T32U2g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,1024,0,2,1024,elig1024HT),copies),
            ('HT_T16U8g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,16,0,1,1024,0,8,1024,elig1024HT),copies),
            ('HT_T8U8g',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,8,0,1,1024,0,8,1024,elig1024HT),copies),
            ('HT_T32U8lds',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,1,1,1024,0,8,1024,elig1024HT),copies),
            ('HT_T32U8L1',lambda p: ext.launch_sym(p,su_t,xh2,empty,yrot,1,32,0,1,1024,1,8,1024,elig1024HT),copiesT),
        ]
        for lab,fn,cps in runs:
            med=bench_rot(fn,cps)
            log(dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1),pbytes=pbytes))
        # --- Sym8-2048-HT stream ---
        best=None
        for beta in np.exp(np.linspace(np.log(0.3),np.log(1.6),13)):
            P,c,s=encode_unit102(sub/float(beta),'Sym8-2048-HT')
            mse=float(((sub-P*float(beta))**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        beta2=best[1]
        P,c,s=encode_unit102(Xb/beta2,'Sym8-2048-HT')
        Vhat2=(P*beta2).reshape(M,N)
        from quant102 import pack_codes102
        cod2=pack_codes102(c.cpu().numpy(),s.cpu().numpy(),'Sym8-2048-HT',M,ng)
        pk2=torch.from_numpy(np.ascontiguousarray(cod2)).to('cuda:0')
        su2=torch.full((M,),beta2,device='cuda:0')
        yrot.zero_()
        ext.launch_sym(pk2,su2,xh2,empty,yrot,1,32,0,1,2048,0,8,2048,elig2048); torch.cuda.synchronize()
        ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
        Wref2=decode_U85(Vhat2,onesM,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_ref2=(Wref2@xg).float().cpu(); yk=yout.cpu()
        log(dict(kind='parity',shape=sname,label='Sym2048HT_fp16x',cos=float((yk@y_ref2)/(yk.norm()*y_ref2.norm())),rel_L2=float((yk-y_ref2).norm()/y_ref2.norm()),maxdiff=float((yk-y_ref2).abs().max())))
        copies2=[pk2.clone() for _ in range(nc)]
        for lab,fn in [('HT2048_T32U8g',lambda p: ext.launch_sym(p,su2,xh2,empty,yrot,1,32,0,1,2048,0,8,2048,elig2048)),
                       ('HT2048_T32U4g',lambda p: ext.launch_sym(p,su2,xh2,empty,yrot,1,32,0,1,2048,0,4,2048,elig2048)),
                       ('HT2048_T16U8g',lambda p: ext.launch_sym(p,su2,xh2,empty,yrot,1,16,0,1,2048,0,8,2048,elig2048)),
                       ('HT2048_T32U8lds',lambda p: ext.launch_sym(p,su2,xh2,empty,yrot,1,32,1,1,2048,0,8,2048,elig2048))]:
            med=bench_rot(fn,copies2)
            log(dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
        # --- GScale2006 stream (from 512HT encode + per-group scale opt, InitB-style Euclidean) ---
        from quant102 import pack_gs2006
        cbv=CB102()
        # per-group scale: encode at gs candidates per group (coarse): use RMS init + 7 candidates (same as quantizer init)
        Xg=Xb.reshape(M,ng,8,8)
        urms=float(cbv['Sym8-512-HT'].square().mean().sqrt())
        tn=torch.sqrt((Xg**2).mean(dim=(2,3)))
        logt=torch.log(gtab2006)
        idx0=torch.argmin((logt[None,None,:]-torch.log((tn/urms).clamp_min(1e-6)).unsqueeze(-1)).abs(),dim=-1)
        bestGs=None
        for off in (-16,-8,-4,0,4,8,16):
            ci=(idx0+off).clamp(0,255); gs=gtab2006[ci]
            P,c,s=encode_unit102((Xg/gs.view(M,ng,1,1)).reshape(-1,8),'GScale2006')
            Vcand=(P.reshape(M,ng,8,8)*gs.view(M,ng,1,1))
            sse=((Xg-Vcand)**2).sum(dim=(2,3))
            if bestGs is None: bestGs=(sse.clone(),ci.clone(),gs.clone())
            else:
                take=(sse<bestGs[0])
                bs,bi,bg=bestGs
                bestGs=(torch.where(take,sse,bs),torch.where(take,ci,bi),torch.where(take,gs,bg))
        _,gsi,gsv=bestGs
        P,c,s=encode_unit102((Xg/gsv.view(M,ng,1,1)).reshape(-1,8),'GScale2006')
        VhatGS=(P.reshape(M,ng,8,8)*gsv.view(M,ng,1,1)).reshape(M,N)
        wordsGS=pack_gs2006(c.cpu().numpy(),s.cpu().numpy(),gsi.cpu().numpy(),M,ng)
        pkGS=torch.from_numpy(np.ascontiguousarray(wordsGS)).to('cuda:0')
        yrot.zero_()
        ext.launch_gs2006(pkGS,onesM,xh2,yrot,1,32,0,elig512HT,gtab2006); torch.cuda.synchronize()
        ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
        WrefGS=decode_U85(VhatGS,onesM,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_refGS=(WrefGS@xg).float().cpu(); yk=yout.cpu()
        log(dict(kind='parity',shape=sname,label='GScale2006_fp16x',cos=float((yk@y_refGS)/(yk.norm()*y_refGS.norm())),rel_L2=float((yk-y_refGS).norm()/y_refGS.norm()),maxdiff=float((yk-y_refGS).abs().max())))
        copiesGS=[pkGS.clone() for _ in range(nc)]
        for lab,fn in [('GS2006_T32g',lambda p: ext.launch_gs2006(p,onesM,xh2,yrot,1,32,0,elig512HT,gtab2006)),
                       ('GS2006_T32lds',lambda p: ext.launch_gs2006(p,onesM,xh2,yrot,1,32,1,elig512HT,gtab2006)),
                       ('GS2006_T16g',lambda p: ext.launch_gs2006(p,onesM,xh2,yrot,1,16,0,elig512HT,gtab2006))]:
            med=bench_rot(fn,copiesGS)
            log(dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
        del Vt,Vhat,Vhat2,VhatGS,Wref,Wref2,WrefGS,pk,pkT,pk2,pkGS,copies,copiesT,copies2,copiesGS
        gc.collect(); torch.cuda.empty_cache()
        print(sname,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('KERNEL102 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
