"""exp108 Step2: Col256-Par-v4 (2DLUTH-L0/LDS, ALU, Hash4D-L0, pk16, ds_bpermute) parity+bench+graph."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import decode_tiles
from quant107 import get_emit106
from al108 import emit_alu, emit_hash4d
from kernel106 import to_par
from pathlib import Path
WORK=Path('../exp_opt108/work'); RES=Path('../exp_opt108/results')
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
    shutil.rmtree(str(WORK/'extbuild108'),ignore_errors=True)
    ext=load(name='gemv108ext',sources=[str(Path('scripts/gemv108.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201','-Rpass-analysis=kernel-resource-usage'],build_directory=str(WORK/'extbuild108'),verbose=False)
    print('ext108 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel108.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # LUTs
    lut2d_np=torch.load('../exp_opt106/work/nh_luts106.pt',weights_only=False,map_location='cpu')['lut2d']
    lut2d_t=torch.from_numpy(np.ascontiguousarray(lut2d_np.astype(np.float16)).view(np.uint32).copy()).reshape(-1).contiguous().to('cuda:0')
    lut4d_np=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d'].astype(np.float16)
    u32=np.ascontiguousarray(lut4d_np).view(np.uint32).reshape(2048,2)
    u64=(u32[:,0].astype(np.uint64)| (u32[:,1].astype(np.uint64)<<32))
    lut4d_t=torch.from_numpy(u64.copy()).to('cuda:0')
    emptyu=torch.empty(0,dtype=torch.uint32,device='cuda:0')
    empty64=torch.empty(0,dtype=torch.uint64,device='cuda:0')
    # preWHT2 vs pre3 parity + timing
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.tensor(signs(N_),dtype=torch.float32,device='cuda:0')
        sv=torch.rand(N_,device='cuda:0')*1.5+0.25
        o2=torch.empty(N_,device='cuda:0'); o3=torch.empty(N_,device='cuda:0')
        ext.launch_wht_pre2(x,din,sv,o2); ext.launch_wht_pre3(x,din,sv,o3); torch.cuda.synchronize()
        md=float((o2-o3).abs().max())
        m2=bench_rot(lambda p: ext.launch_wht_pre2(x,din,sv,o2),[x])
        m3=bench_rot(lambda p: ext.launch_wht_pre3(x,din,sv,o3),[x])
        log(dict(kind='whtpre',N=N_,pre2_us=round(m2,1),pre3_us=round(m3,1),maxdiff=md))
    emit10,meta10,_=get_emit106('V2-L10-2DLUTH')
    emit_np10=emit10.cpu().numpy()
    emitALU=emit_alu(4); metaALU=dict(L=10,k=4,V=2,Wbits=14)
    lut4d_f=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d']
    emitH4=emit_hash4d(7,lut4d_f); metaH4=dict(L=7,k=8,V=4,Wbits=15)
    rng=np.random.default_rng(7)
    shapes=[('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096),('Down',4096,12288)]
    # variant spec: (VAR, label, emit_np, meta, lut2d_arg, lut4d_arg)
    variants=[(14,'2DLUTH-L0',emit_np10,meta10,lut2d_t,empty64),
              (16,'2DLUTH-LDS',emit_np10,meta10,lut2d_t,empty64),
              (15,'ALU',emitALU,metaALU,emptyu,empty64),
              (11,'Hash4D-L0',emitH4,metaH4,emptyu,lut4d_t)]
    bestcfg={}  # (vlabel,shape) -> (us, config tuple)
    for VAR,vname,emit_np,meta,l2d_t,l4d_t in variants:
        for sname,M,N in shapes:
            ntr=M//256
            words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
            par_np=to_par(words_np.astype(np.uint64),ntr,N)
            pk=torch.from_numpy(par_np.copy()).to('cuda:0')
            din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
            torch.manual_seed(7); x=torch.randn(N); xg=x.to('cuda:0')
            onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0')
            svec=torch.rand(N,device='cuda:0')*1.5+0.25
            xrot=torch.empty(N,device='cuda:0')
            din_g=din_t.to('cuda:0'); dout_c=dout_t.to('cuda:0')
            ext.launch_wht_pre2(xg,din_g,onesN,xrot); torch.cuda.synchronize()
            P=decode_tiles(torch.from_numpy(words_np.copy()).to('cuda:0'),emit_np,meta,ntr*N).reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
            Wref=decode_U85(P,onesM,svec,onesN,din_g,dout_c,4096,128)
            y_ref=(Wref@xg).float().cpu()
            # alpha scaling: decode_U85 expects? exp107 used same; keep identical protocol
            par_configs=[]
            for (lab,SK,SF,PK) in [('SK1_sf0_pk0',1,0,0),('SK1_sf2_pk0',1,2,0),('SK1_sf3_pk0',1,3,0),('SK1_sf0_pk1',1,0,1)]:
                if VAR==16 and PK==1: continue
                yout=torch.empty(M,device='cuda:0') if SK==1 else torch.empty((SK,M),device='cuda:0')
                ext.launch_colpar2(pk,onesM,xrot,svec,dout_c,yout,VAR,8,SK,SF,M,N,l2d_t,l4d_t,emptyu,PK); torch.cuda.synchronize()
                yk=yout.cpu()
                cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); md=float((yk-y_ref).abs().max())
                log(dict(kind='parity',shape=sname,label=f'{vname}_{lab}',cos=cos,rel_L2=rel,maxdiff=md))
            pbytes=int(par_np.size*4)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            ybuf=torch.empty(M,device='cuda:0')
            bench_cfgs=[('W8SK1_sf0',8,1,0,0),('W8SK1_sf3',8,1,3,0),('W8SK1_sf0_pk',8,1,0,1),('W8SK4_sf0',8,4,0,0),('W8SK4_sf3',8,4,3,0),('W8SK8_sf0',8,8,0,0),('W8SK8_sf3',8,8,3,0)]
            if VAR==16:
                bench_cfgs=[c for c in bench_cfgs if c[4]==0]
            for (lab,W,SK,SF,PK) in bench_cfgs:
                pp=None
                if SK==1:
                    med=bench_rot(lambda p: ext.launch_colpar2(p,onesM,xrot,svec,dout_c,ybuf,VAR,W,SK,SF,M,N,l2d_t,l4d_t,emptyu,PK),copies)
                else:
                    pp=torch.empty((SK,M),dtype=torch.float32,device='cuda:0')
                    med=bench_rot(lambda p,pp=pp,SK=SK,SF=SF,PK=PK: (ext.launch_colpar2(p,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,M,N,l2d_t,l4d_t,emptyu,PK), ext.launch_col256_epilogue(pp,onesM,dout_c,ybuf,SK)),copies)
                log(dict(kind='bench',shape=sname,label=f'{vname}_{lab}',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
                key=(vname,sname)
                if med>20 and PK==0 and SF!=2 and (key not in bestcfg or med<bestcfg[key][0]):
                    bestcfg[key]=(med,(VAR,W,SK,SF,PK))
            Wbf=Wref.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
            medbf=bench_rot(lambda w: (w@xb),[Wbf])
            if VAR==14:
                log(dict(kind='bench',shape=sname,label=f'BF16',median_us=round(medbf,1)))
            del pk,copies,P,Wref,Wbf; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
    for k,v in bestcfg.items():
        log(dict(kind='bestcfg',variant=k[0],shape=k[1],median_us=round(v[0],1),cfg=list(v[1])))
    # fused totals from bestcfg (logically; graph below uses winner+ALU+2DLUTH)
    pre_us={4096:None,12288:None}
    # HIP graphs: rotating 2 pool sets, best-SK per shape, for variants 2DLUTH-L0, ALU, Hash4D-L0
    try:
        din4096=torch.tensor(signs(4096),dtype=torch.float32,device='cuda:0')
        din12288=torch.tensor(signs(12288),dtype=torch.float32,device='cuda:0')
        for VAR,vname,l2d_t,l4d_t in [(14,'2DLUTH-L0',lut2d_t,empty64),(15,'ALU',emptyu,empty64),(11,'Hash4D-L0',emptyu,lut4d_t)]:
            graphs=[]; pooled=[]
            cfgs={}
            for sname,M,N in shapes:
                cfgs[sname]=bestcfg.get((vname,sname),(0,(VAR,8,1,0,0)))[1]
            # SF2 allowed only if parity passed for that variant/shape in log; driver enforces in-layer selection below via parity check recompute? Use cfg but force SF=0 if any sf2 parity bad on Down (conservative gate logged)
            ok=True
            for sname,M,N in shapes:
                # handled by post-filter in table gen; here use cfg as-is
                pass
            for pool in range(2):
                packs={}
                for nm,M,N in shapes:
                    ntr=M//256
                    words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
                    par_np=to_par(words_np.astype(np.uint64),ntr,N)
                    packs[nm]=(torch.from_numpy(par_np.copy()).to('cuda:0'),M,N)
                pooled.append(packs)
            onesQ=torch.ones(6144,device='cuda:0'); onesO=torch.ones(4096,device='cuda:0'); onesGU=torch.ones(24576,device='cuda:0'); onesD=torch.ones(4096,device='cuda:0')
            xg=torch.randn(4096,device='cuda:0'); xg12=torch.randn(12288,device='cuda:0')
            svec=torch.ones(4096,device='cuda:0'); svec12=torch.ones(12288,device='cuda:0')
            onesN=torch.ones(4096,device='cuda:0'); onesN12=torch.ones(12288,device='cuda:0')
            xrot=torch.empty(4096,device='cuda:0'); xrot12=torch.empty(12288,device='cuda:0')
            doutM={nm:torch.tensor(signs(packs[nm][1]),dtype=torch.float32,device='cuda:0') for nm in ['QKV','O','GateUp','Down'] for packs in [pooled[0]]}
            ybuf={nm:torch.empty(pooled[0][nm][1],device='cuda:0') for nm in shapes for nm in [nm[0]]} if False else {s:torch.empty(m,device='cuda:0') for s,m,n in shapes}
            partials={s:torch.empty((8,m),device='cuda:0') for s,m,n in shapes}
            def make_layer(packs):
                def layer():
                    ext.launch_wht_pre2(xg,din4096,onesN,xrot)
                    for nm,su_t,xr,sv_t,N in [('QKV',onesQ,xrot,svec,4096),('O',onesO,xrot,svec,4096),('GateUp',onesGU,xrot,svec,4096)]:
                        _,W,SK,SF,PK=cfgs[nm]; MM=packs[nm][1]
                        if SK==1:
                            ext.launch_colpar2(packs[nm][0],su_t,xr,sv_t,doutM[nm],ybuf[nm],VAR,W,SK,SF,MM,N,l2d_t,l4d_t,emptyu,PK)
                        else:
                            ext.launch_colpar2(packs[nm][0],su_t,xr,sv_t,doutM[nm],partials[nm][:SK],VAR,W,SK,SF,MM,N,l2d_t,l4d_t,emptyu,PK)
                            ext.launch_col256_epilogue(partials[nm][:SK],su_t,doutM[nm],ybuf[nm],SK)
                    ext.launch_wht_pre2(xg12,din12288,onesN12,xrot12)
                    _,W,SK,SF,PK=cfgs['Down']; MM=packs['Down'][1]
                    if SK==1:
                        ext.launch_colpar2(packs['Down'][0],onesD,xrot12,svec12,doutM['Down'],ybuf['Down'],VAR,W,SK,SF,MM,12288,l2d_t,l4d_t,emptyu,PK)
                    else:
                        ext.launch_colpar2(packs['Down'][0],onesD,xrot12,svec12,doutM['Down'],partials['Down'][:SK],VAR,W,SK,SF,MM,12288,l2d_t,l4d_t,emptyu,PK)
                        ext.launch_col256_epilogue(partials['Down'][:SK],onesD,doutM['Down'],ybuf['Down'],SK)
                return layer
            for pool in range(2):
                layer=make_layer(pooled[pool])
                for _ in range(3): layer()
                torch.cuda.synchronize()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    layer()
                graphs.append(g)
            # rotating replay timing: 20 replays alternating pools
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); s.record()
            for it in range(20): graphs[it%2].replay()
            e.record(); e.synchronize()
            tot_ms=s.elapsed_time(e); per_layer_us=tot_ms*1000/20
            log(dict(kind='hipgraph',variant=vname,median_us_per_layer=round(per_layer_us,1),ms36=round(per_layer_us*36/1000,2),cfgs={k:list(v) for k,v in cfgs.items()},pools=2,note='best-SK per-shape rotating 2-pool graphs, pre2 (pre3 parity-checked separately)'))
            # raw stream single layer (pool0, best-SK)
            layer0=make_layer(pooled[0])
            ts=[]
            for _ in range(20):
                s2=torch.cuda.Event(enable_timing=True); e2=torch.cuda.Event(enable_timing=True)
                s2.record(); layer0(); e2.record(); e2.synchronize(); ts.append(s2.elapsed_time(e2)*1000)
            log(dict(kind='rawstream',variant=vname,median_us_per_layer=round(median(ts),1),ms36=round(median(ts)*36/1000,2)))
            del graphs,pooled; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex:
        import traceback; traceback.print_exc()
        log(dict(kind='hipgraph',error=str(ex)[:300]))
    lf.close(); print('KERNEL108 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
