"""exp99 driver: div fuzz, tree-v3 unpack parity (100%), GEMV parity, cold-cache benches."""
import sys,os,json,time,gc,torch,importlib.util,shutil
sys.path[:0]=['../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder
from fastcore.pack import unpack8_fast
from pathlib import Path
WORK=Path('../exp_opt99/work'); RES=Path('../exp_opt99/results')
def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def median(v):
    v=sorted(v); return v[len(v)//2]
def bench_rot(fn, copies, iters=50, warm=5):
    for _ in range(warm): fn(copies[0])
    torch.cuda.synchronize()
    ts=[]
    for it in range(iters):
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record(); fn(copies[it%len(copies)]); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e)*1000)
    return median(ts)
def log(lf,rec):
    lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild99'),ignore_errors=True)
    ext=load(name='gemv99ext',sources=[str(Path('scripts/gemv99.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild99'),verbose=False)
    print('ext99 loaded %.0fs'%(time.time()-t00),flush=True)
    gm97=loadmod('gm97','../exp_opt97/scripts/gemv97.py')
    coder=LeaderCoder(32)
    tabs=gm97.build_tables(coder)
    absmod=loadmod('abs98','../exp_opt98/scripts/abs_lut98.py')
    lut_entries=[]; lut_off=[0]; blk_all=[]
    for k in range(10):
        half,integ=absmod.build_shell(k)
        blk=[128*len(half)]
        for nnz in range(8,-1,-1): blk.append((1<<nnz)*len(integ.get(nnz,[])))
        blk_all.extend(blk)
        for u in half: lut_entries.append(absmod.pack_u32(u))
        for nnz in range(8,-1,-1):
            for u in integ.get(nnz,[]): lut_entries.append(absmod.pack_u32(u))
        lut_off.append(len(lut_entries))
    tabs=tabs+[torch.tensor(np.array(lut_entries,dtype=np.uint32),device='cuda'),
               torch.tensor(np.array(lut_off,dtype=np.int32),device='cuda'),
               torch.tensor(np.array(blk_all,dtype=np.int32),device='cuda')]
    t99=torch.load(str(WORK/'tabs99.pt'),weights_only=False,map_location='cpu')
    def ct(a,dt): return torch.tensor(a,dtype=dt,device='cuda')
    tabs=tabs+[ct(t99['pairM'],torch.uint64),ct(t99['pairS'],torch.uint8),
               ct(t99['Q4hiP'],torch.uint64),ct(t99['Q4loP'],torch.uint64),
               ct(t99['Q2hiP'],torch.uint64),ct(t99['Q2loP'],torch.uint64),
               ct(t99['PBpad'],torch.uint64),
               ct(t99['C4invHi'],torch.uint64),ct(t99['sdhi'],torch.uint8),
               ct(t99['cum4p'],torch.uint64),ct(t99['Q24p'],torch.uint64),ct(t99['PB5p'],torch.uint64),
               ct(t99['C1t'],torch.uint64),ct(t99['C2t'],torch.uint64),
               ct(t99['pairM5'],torch.uint64),ct(t99['pairS5'],torch.uint8),ct(t99['C4invLo'],torch.uint64)]
    assert len(tabs)==52, len(tabs)
    print('tabs',len(tabs),'ready %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'gemv99.jsonl','a')
    rng=np.random.default_rng(99)
    # ---- div fuzz ----
    NF=300000
    remh=(rng.random(NF)*(1<<34)).astype(np.uint64); reml=rng.integers(0,1<<64,size=NF,dtype=np.uint64)
    dlo=rng.integers(0,65,size=NF,dtype=np.uint64); dhi=np.zeros(NF,dtype=np.uint64)
    out=torch.zeros(NF,dtype=torch.uint64,device='cuda:0')
    for kind,nm in [(0,'div128_64_bl'),(1,'div64m_pair'),(2,'div128_gen')]:
        if kind==2:
            rh=(rng.random(NF)*(1<<56)).astype(np.uint64); rl=rng.integers(0,1<<64,size=NF,dtype=np.uint64)
            di=rng.integers(18,129,size=NF,dtype=np.uint64)
            ext.launch_div_fuzz(ct(rh,torch.uint64),ct(rl,torch.uint64),ct(di,torch.uint64),ct(di,torch.uint64),kind,out,tabs)
        elif kind==1:
            rl=rng.integers(0,290836724889601,size=NF,dtype=np.uint64)
            # rng.integers bound <2^63 ok (2.9e14)
            ext.launch_div_fuzz(ct(reml,torch.uint64),ct(rl,torch.uint64),ct(dhi,torch.uint64),ct(dlo,torch.uint64),kind,out,tabs)
        else:
            ext.launch_div_fuzz(ct(remh,torch.uint64),ct(reml,torch.uint64),ct(dhi,torch.uint64),ct(dlo,torch.uint64),kind,out,tabs)
        torch.cuda.synchronize()
        fails=int(out.cpu().sum())
        log(lf,dict(kind='divfuzz',what=nm,n=NF,fails=fails))
    del remh,reml,dhi,dlo,out; gc.collect(); torch.cuda.empty_cache()
    streams=torch.load(str(WORK/'dstreams99.pt'),weights_only=False,map_location='cpu')
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    best_tpr={}
    for sname,key in shapes:
        ent0=ckpt['matrices'][key]
        pu0=ent0['packed_u64']
        M=int(pu0.shape[0]); ng=int(pu0.shape[1]); N=ng*64
        su=ent0['su'].float(); sv=ent0['sv'].float()
        # CPU unpack parity data (original packed)
        hi0=pu0[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu0[...,1].numpy().astype(np.uint64).reshape(-1)
        rw0,k0=unpack8_fast(hi0,lo0)
        # tree-v3 unpack test on original packed (100% groups)
        ngroups=M*ng
        outks=torch.zeros(ngroups*8,dtype=torch.int32,device='cuda:0')
        outrr=torch.zeros(ngroups*8,dtype=torch.uint64,device='cuda:0')
        ext.launch_unpack3_test(ct(hi0,torch.uint64),ct(lo0,torch.uint64),outks,outrr,tabs)
        torch.cuda.synchronize()
        gk=outks.cpu().numpy().reshape(-1,8); gr=outrr.cpu().numpy().reshape(-1,8)
        badk=int((gk!=k0.reshape(-1,8)).sum()); badr=int((gr!=rw0.reshape(-1,8)).sum())
        log(lf,dict(kind='unpack3_parity',shape=sname,ngroups=ngroups,bad_k=badk,bad_r=badr,maxK=int(k0.reshape(-1,8).sum(1).max())))
        del outks,outrr,gk,gr
        # reference y
        V=coder.decode(k0.reshape(-1),rw0.reshape(-1)).astype(np.float32)
        din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
        torch.manual_seed(7); x=torch.randn(N)
        Vt=torch.from_numpy(V).reshape(M,N).to('cuda:0')
        Dc=torch.ones(N,device='cuda:0')
        Wfull=decode_U85(Vt,su.to('cuda:0'),sv.to('cuda:0'),Dc,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_ref=(Wfull@x.to('cuda:0')).float().cpu()
        su_t=su.to('cuda:0'); xg=x.to('cuda:0')
        xrot=torch.empty(N,device='cuda:0'); yrot=torch.empty(M,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
        ext.launch_wht_pre(xg,din_t.to('cuda:0'),sv.to('cuda:0'),xrot); torch.cuda.synchronize()
        xhalf=(xrot*0.5).contiguous()
        packed_orig=pu0.to('cuda:0')
        def gemv_parity(pk,xx,fn,lab):
            yr=torch.zeros(M,device='cuda:0')
            fn(pk,xx,yr); torch.cuda.synchronize()
            ext.launch_wht_post(yr,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
            yk=yout.cpu()
            cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
            log(lf,dict(kind='parity',shape=sname,label=lab,cos=cos,rel_L2=rel,maxdiff=mx))
            return cos,rel,mx
        # v2 C1 parity (original packed, path1 needs re-encoded? C1 abs on original leader ranks is WRONG; use Dk9 main without sparse? skip: C1 parity already exp98. Here parity: tree3+D)
        LE9=len(lut_entries)
        OFF={7:int(lut_off[8]),8:int(lut_off[9]),9:int(lut_off[10])}
        for cut in (9,8,7):
            st=streams[f'{sname}_k{cut}']
            pk=torch.from_numpy(np.ascontiguousarray(st['packed'])).to('cuda:0')
            sp_t=torch.from_numpy(np.ascontiguousarray(st['sparse'].numpy())).to('cuda:0') if isinstance(st['sparse'],torch.Tensor) else torch.from_numpy(st['sparse']).to('cuda:0')
            for lds in (0,1):
                if cut==9 and lds==1 and sname!='down': continue
                def fn(pk_,xx,yr,pk=pk,sp_t=sp_t,lds=lds,cut=cut):
                    ext.launch_gemv3(pk_,su_t,xx,yr,2,32,lds,0,OFF[cut],tabs)
                    if sp_t.numel()>0: ext.launch_sparse(sp_t,su_t,xx,yr)
                gemv_parity(pk,xhalf,fn,f'Dk{cut}_lds{lds}' if lds else f'Dk{cut}')
            del pk,sp_t,st
        gc.collect(); torch.cuda.empty_cache()
        # ---- benches ----
        pbytes=int(pu0.numel()*8)
        ncopy=max(2,int(90e6//max(pbytes,1))+1)
        copies=[packed_orig.clone() for _ in range(ncopy)]
        def T32(pk,xx,yr): pass
        bench_cfgs=[]
        # v2 rows: (label, fn_template)
        def mk_v2(mode,path):
            return lambda pk,yr: ext.launch_v2(pk,su_t,xrot,yr,mode,path,tabs)
        rows2=[('load-v2',mk_v2(0,0)),('tree-v2',mk_v2(1,0)),('C1-v2abs',mk_v2(2,1)),('C1_no_tail',mk_v2(2,4))]
        for lab,fn in rows2:
            # C1-v2abs on original packed is numerically wrong-path but timing-valid (same code shape); use Dk9 main for correctness? timing identical structure; note in readme
            med=bench_rot(lambda pk,fn=fn: fn(pk,yrot),copies)
            log(lf,dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
        med=bench_rot(lambda pk: ext.launch_lutonly(pk,su_t,xrot,yrot,tabs),copies)
        log(lf,dict(kind='bench',shape=sname,label='C1_lut_only',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
        # tree3 sweep (mode0/1) + mode2 rows on original packed copies (mode2 timing explores abs path; k>9 fallthrough abs_fetch3 wrong-but-timing? abs_fetch3 for k>9 reads off[k] OOB!! Use Dk9 main copies for mode2 rows)
        d9=streams[f'{sname}_k9']
        pk9=torch.from_numpy(np.ascontiguousarray(d9['packed'])).to('cuda:0')
        copies9=[pk9.clone() for _ in range(ncopy)]
        for lab,mode,tpr,layout in [('tree3_load',0,32,0),('tree3_T1',1,1,0),('tree3_T2',1,2,0),('tree3_T4',1,4,0),
                                     ('tree3_T8',1,8,0),('tree3_T16',1,16,0),('tree3_T32',1,32,0),('tree3_T32L1',1,32,1)]:
            med=bench_rot(lambda pk,mode=mode,tpr=tpr,layout=layout: ext.launch_gemv3(pk,su_t,xrot,yrot,mode,tpr,0,layout,0,tabs),copies)
            log(lf,dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            if sname=='down' and lab.startswith('tree3_T') and 'L1' not in lab:
                tprv=int(lab.replace('tree3_T',''))
                cur=best_tpr.get('med',1e18)
                if med<cur: best_tpr=dict(med=med,tpr=tprv)
        BT=best_tpr.get('tpr',32) if sname=='down' else 32
        log(lf,dict(kind='best_tpr',shape=sname,tpr=BT,med=best_tpr.get('med')))
        tl9=int(d9['nsparse'])
        for lab,mode,tpr,lds,cut in [('T3_mode2g',2,32,0,9),('T3_mode2L',2,32,1,9)]:
            med=bench_rot(lambda pk,mode=mode,tpr=tpr,lds=lds: ext.launch_gemv3(pk,su_t,xhalf,yrot,mode,tpr,lds,0,OFF[cut],tabs),copies9)
            log(lf,dict(kind='bench',shape=sname,label=lab,median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
        # D rows: main+sparse combined, main only, sparse only (rotating sparse copies)
        for cut in (9,8,7):
            st=streams[f'{sname}_k{cut}']
            pk=torch.from_numpy(np.ascontiguousarray(st['packed'])).to('cuda:0')
            spb=st['sparse'].numpy() if isinstance(st['sparse'],torch.Tensor) else np.asarray(st['sparse'])
            sp_t=torch.from_numpy(np.ascontiguousarray(spb)).to('cuda:0')
            ncopyc=max(2,int(90e6//max(pbytes,1))+1)
            cps=[pk.clone() for _ in range(ncopyc)]
            sbytes=max(int(spb.size),12)
            scopy=max(2,int(80e6//sbytes)+1)
            scps=[sp_t.clone() for _ in range(min(scopy,8))]
            for lds in (0,1):
                if cut==9 and lds==1 and sname!='down': continue
                med=bench_rot(lambda pk_,lds=lds,cut=cut: (ext.launch_gemv3(pk_,su_t,xhalf,yrot,2,BT,lds,0,OFF[cut],tabs), ext.launch_sparse(sp_t,su_t,xhalf,yrot)),cps)
                log(lf,dict(kind='bench',shape=sname,label=f'Dk{cut}_lds{lds}_tot' if lds else f'Dk{cut}_tot',median_us=round(med,1),
                            eff_GBs=round(pbytes/(med*1e-6)/1e9,1),nsparse=int(st['nsparse']),sparse_bytes=int(st['nsparse'])*12))
                medm=bench_rot(lambda pk_,lds=lds,cut=cut: ext.launch_gemv3(pk_,su_t,xhalf,yrot,2,BT,lds,0,OFF[cut],tabs),cps)
                log(lf,dict(kind='bench',shape=sname,label=f'Dk{cut}_lds{lds}_main' if lds else f'Dk{cut}_main',median_us=round(medm,1),eff_GBs=round(pbytes/(medm*1e-6)/1e9,1)))
            if sp_t.numel()>0:
                meds=bench_rot(lambda sp_: ext.launch_sparse(sp_,su_t,xhalf,yrot),scps)
                log(lf,dict(kind='bench',shape=sname,label=f'Dk{cut}_sparseonly',median_us=round(meds,1),eff_GBs=round(sbytes/(meds*1e-6)/1e9,2),nsparse=int(st['nsparse'])))
            del pk,sp_t,cps,scps,st; gc.collect(); torch.cuda.empty_cache()
        # BF16 reference: plain matvec on dequant weights bf16
        Wbf=Wfull.to(torch.bfloat16)
        xb=x.to('cuda:0',dtype=torch.bfloat16)
        medbf=bench_rot(lambda w: (w@xb),[Wbf])
        log(lf,dict(kind='bench',shape=sname,label='BF16matvec',median_us=round(medbf,1)))
        del Wbf,xb,Wfull,Vt,copies,copies9,pk9,yrot,yout,xrot,xhalf,packed_orig
        gc.collect(); torch.cuda.empty_cache()
    # ---- Sphere4 ref bench (down payload size) ----
    s4=torch.load(str(WORK/'s4pack99.pt'),weights_only=False,map_location='cpu')
    ranks4=s4['ranks']
    x4=torch.randn(ranks4.numel()*4,device='cuda:0')
    out4=torch.empty(ranks4.numel(),device='cuda:0')
    pk4=ranks4.to('cuda:0')
    # unpack parity vs python mirror
    cum4p_t=t99['cum4p']
    def mirror4(rankw):
        # replicate kernel: bs over cum4p(32), Q24p rows, PB5p
        import bisect
        c4p=[int(v) for v in cum4p_t]
        K4=bisect.bisect_right(c4p,int(rankw))-1
        rem=int(rankw)-c4p[K4]
        q24=[int(v) for v in t99['Q24p'].reshape(21,128)[K4]]
        KL=bisect.bisect_right(q24,rem)-1
        KR=K4-KL
        rem2=rem-q24[KL]
        C2t=[int(v) for v in t99['C2t']]; C1t=[int(v) for v in t99['C1t']]
        qL=rem2//C2t[KR]; rR=rem2%C2t[KR]
        def pair(s,idx):
            pb=[int(v) for v in t99['PB5p'].reshape(11,64)[s]]
            k0=bisect.bisect_right(pb,idx)-1
            k1=s-k0
            rem_=idx-pb[k0]
            return k0,rem_//C1t[k1],k1,rem_%C1t[k1]
        k0,r0,k1,r1=pair(KL,qL); k2,r2,k3,r3=pair(KR,rR)
        return [k0,k1,k2,k3],[r0,r1,r2,r3]
    test_idx=rng.choice(len(ranks4.numpy()),size=2000,replace=False)
    oks=torch.zeros(len(ranks4),dtype=torch.int32,device='cuda:0'); orr=torch.zeros(len(ranks4),dtype=torch.uint64,device='cuda:0')
    # unpack kernel stores per-group 4: use separate small tensors sized n*4
    oks=torch.zeros(len(ranks4)*4,dtype=torch.int32,device='cuda:0'); orr=torch.zeros(len(ranks4)*4,dtype=torch.uint64,device='cuda:0')
    ext.launch_s4_unpack(pk4,oks,orr,tabs); torch.cuda.synchronize()
    gk4=oks.cpu().numpy().reshape(-1,4); gr4=orr.cpu().numpy().reshape(-1,4)
    bad4=0
    for ii in test_idx:
        mk,mr=mirror4(int(ranks4.numpy()[ii]))
        if list(gk4[ii])!=mk or list(gr4[ii])!=mr: bad4+=1
    log(lf,dict(kind='s4_parity',checked=int(len(test_idx)),bad=bad4))
    pbytes4=int(ranks4.numel()*8)
    ncopy4=max(2,int(90e6//pbytes4)+1)
    copies4=[pk4.clone() for _ in range(ncopy4)]
    med=bench_rot(lambda pk: ext.launch_s4(pk,x4,out4,tabs),copies4)
    # note ranks4 may be int64-viewed uint64 in .pt? ensure uint64 cuda tensor
    log(lf,dict(kind='bench',shape='s4ref',label='Sphere4_tree_ref',median_us=round(med,1),eff_GBs=round(pbytes4/(med*1e-6)/1e9,1),ngroups=int(ranks4.numel())))
    lf.close(); print('DRIVER99 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
