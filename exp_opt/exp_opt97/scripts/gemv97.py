"""exp97 Step1+2 driver: build HIP extension, WHT bench/parity, GEMV A/B parity + cold-cache bench vs BF16."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder, dp_tables79, sigma3
from fastcore.pack import unpack8_fast, CodecGPU
from pathlib import Path
WORK=Path('../exp_opt97/work'); RES=Path('../exp_opt97/results')
def median(v):
    v=sorted(v); return v[len(v)//2]
def build_tables(coder):
    counts=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
    tab=dp_tables79(counts)
    C1=[int(x) for x in tab['C1']]; C2=[int(x) for x in tab['C2']]; C4=[int(x) for x in tab['C4']]; cum8=[int(x) for x in tab['cum8']]
    def hi_lo(a):
        a=[min(int(x),(1<<128)-1) for x in a]
        hi=np.array([x>>64 for x in a],dtype=np.uint64); lo=np.array([x&((1<<64)-1) for x in a],dtype=np.uint64)
        return torch.tensor(hi,device='cuda'),torch.tensor(lo,device='cuda')
    C2hi,C2lo=hi_lo(C2); C4hi,C4lo=hi_lo(C4); cum8hi,cum8lo=hi_lo(cum8)
    # PB pair bounds [34][65] u64; Q bounds [66][129] u128
    PB=[[0]*65 for _ in range(34)]
    for s in range(65):
        acc=0
        for kk in range(33):
            PB[kk][s]=acc
            k1=s-kk
            if 0<=k1<len(C1): acc+=C1[kk]*C1[k1]
        PB[33][s]=acc
    def qtab(C):
        Q=[[0]*129 for _ in range(66)]
        for K in range(129):
            acc=0
            for s in range(65):
                Q[s][K]=acc
                s2=K-s
                if s<len(C) and 0<=s2<len(C): acc+=C[s]*C[s2]
            Q[65][K]=acc
        return Q
    Q2=qtab(C2); Q4=qtab(C4)
    def q_hi_lo(Q):
        flat=[Q[s][K] for s in range(66) for K in range(129)]
        return hi_lo(flat)
    Q2hi,Q2lo=q_hi_lo(Q2); Q4hi,Q4lo=q_hi_lo(Q4)
    # transpose Q to [K][s] layout: value at (s,K) -> index K*66+s
    def transpose66(Q):
        flat=[Q[s][K] for K in range(129) for s in range(66)]
        return flat
    Q2hi,Q2lo=hi_lo(transpose66(Q2)); Q4hi,Q4lo=hi_lo(transpose66(Q4))
    # magic numbers for 128/64 division: for divisor d in (0,2^64): find shift,M with q=(rem*M)>>(64+shift) exact for all rem<2^128? use std: choose shift = max(0, 64+127-bitlen(d))... computed per divisor with verification on randoms
    import random as _rnd
    def magic_for(d):
        # inv = ceil(2^128/d) as (hi,lo); d==1 -> (2^64-1, 2^64-1) handled by shortcut in kernel
        if d<=1: return ((1<<64)-1,(1<<64)-1,0)
        M=-(-(1<<128)//d)
        return (M>>64, M&((1<<64)-1), 0)
    def magic_tab(vals):
        Mhs=[]; Mls=[]; Ss=[]
        for d in vals:
            if d >= (1<<64):
                Mhs.append(0); Mls.append(0); Ss.append(255)
            else:
                mh,ml,sh=magic_for(int(d)); Mhs.append(mh); Mls.append(ml); Ss.append(sh)
        return Mhs,Mls,Ss
    C1mh,C1ml,C1s=magic_tab(C1); C2mh,C2ml,C2s=magic_tab(C2); C4mh,C4ml,C4s=magic_tab(C4)
    C4use=[1 if int(x)>=(1<<64) else 0 for x in C4]
    # cum_all + starts + leaders_flat + leader_start + odd tables
    cum_all=[]; cum_start=[0]; leader_start=[0]; leaders_flat=[]; odd_idx=[]; odd_valid=[]
    for k in range(33):
        cum_all.extend([int(x) for x in coder.orbit_cum[k]])
        cum_start.append(cum_start[-1]+len(coder.orbit_cum[k]))
        rows=coder.leaders[k]
        leader_start.append(leader_start[-1]+len(rows))
        for row in rows:
            leaders_flat.extend([int(x) for x in row])
            if (row%2==0).all(): odd_idx.append(-1)
            else:
                odd_idx.append(len(odd_valid)//128)
                valid=coder._half_valid(row)
                assert len(valid)==128
                odd_valid.extend([int(x) for x in valid])
    # LUT for k<=9: decode each code via coder.decode batched per shell
    lut_off=[0]; lut_vals=[]
    for k in range(10):
        n=int(coder.orbit[k].sum())
        ks=np.full(n,k,dtype=np.int64); ranks=np.arange(n,dtype=np.int64)
        V=coder.decode(ks,ranks)
        coords=np.round(V*2).astype(np.int64)
        assert np.abs(coords).max()<128
        packed=coords.astype(np.int8).view(np.uint8).copy()
        u64=packed.view(np.uint64).reshape(n)
        lut_vals.append(u64); lut_off.append(lut_off[-1]+n)
    lut=np.concatenate(lut_vals) if lut_vals else np.zeros(0,dtype=np.uint64)
    tabs=[torch.tensor(C1,dtype=torch.int64,device='cuda'),
          C2hi,C2lo,C4hi,C4lo,cum8hi,cum8lo,
          torch.tensor(np.array(PB,dtype=np.int64).reshape(-1),device='cuda'),
          Q2hi,Q2lo,Q4hi,Q4lo,
          torch.tensor(np.array(cum_all,dtype=np.int64),device='cuda'),
          torch.tensor(np.array(cum_start[:-1],dtype=np.int64),device='cuda'),
          torch.tensor(np.array(leader_start[:-1],dtype=np.int64),device='cuda'),
          torch.tensor(np.array(leaders_flat,dtype=np.int8),device='cuda'),
          torch.tensor(np.array(odd_idx,dtype=np.int64),device='cuda'),
          torch.tensor(np.array(odd_valid,dtype=np.uint8),device='cuda'),
          torch.tensor(lut,device='cuda'),
          torch.tensor(np.array(lut_off,dtype=np.int64),device='cuda')]
    # cum_start in kernel expects shell_off[k+1]-shell_off[k] = orbit entries count (orbit+1): our cum_start diff = len(orbit_cum[k]) = orbit_k+1 ✓ appended 33rd sentinel not needed since kernel uses cum_start[k+1] for k=32 -> need sentinel: append total
    # u64/u32 magic for pair division (rem < 2^43, d = C1[k] < 2^22): q = (rem*M)>>(64+shift), verified
    def magicu64(d):
        if d<=1: return (0,0)
        for t in range(0,64):
            M=-(-(1<<(64+t))//d)
            if M>=(1<<64): continue
            ok=True
            for v in [0,1,d-1,d,d+1,(1<<43)-1,(1<<42),1234567890123]:
                if ((v*M)>>(64+t)) != v//d: ok=False; break
            if ok: return (M,t)
        return (0,255)
    C1dM=[]; C1dS=[]
    for d in C1:
        m,sh=magic_u64(int(d)) if False else magicu64(int(d)); C1dM.append(m); C1dS.append(sh)
    tabs[13]=torch.tensor(np.array(cum_start,dtype=np.int64),device='cuda')
    tabs[14]=torch.tensor(np.array(leader_start,dtype=np.int64),device='cuda')
    tabs += [torch.tensor(np.array(C1mh,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C1ml,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C1s,dtype=np.uint8),device='cuda'),
             torch.tensor(np.array(C2mh,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C2ml,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C2s,dtype=np.uint8),device='cuda'),
             torch.tensor(np.array(C4mh,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C4ml,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C4s,dtype=np.uint8),device='cuda'),
             torch.tensor(np.array(C4use,dtype=np.uint8),device='cuda'),
             torch.tensor(np.array(C1dM,dtype=np.uint64),device='cuda'),torch.tensor(np.array(C1dS,dtype=np.uint8),device='cuda')]
    for _i in (0,1,2,3,4,5,6,7,8,9,10,11,18,20,21,23,24,26,27):
        tabs[_i]=tabs[_i].to(torch.uint64)
    for _i in (12,):
        tabs[_i]=tabs[_i].to(torch.uint32)
    for _i in (13,14,16,19):
        tabs[_i]=tabs[_i].to(torch.int32)
    return tabs
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    src=open('../exp_opt97/scripts/gemv97.cu').read()
    ext=load(name='gemv97ext',sources=['gemv97.cu'],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild'),verbose=False) if False else None
    # load_inline with cuda source = whole file minus pybind (load_inline adds bindings); simpler: write temp build via load() on the .cu path
    ext=load(name='gemv97ext',sources=[str(Path('../exp_opt97/scripts/gemv97.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild'),verbose=False)
    print('extension loaded %.0fs'%(time.time()-t00),flush=True)
    coder=LeaderCoder(32)
    tabs=build_tables(coder)
    print('tables built %.0fs lut entries %d'%(time.time()-t00,int(tabs[19][-1]) if len(tabs)>19 else -1),flush=True)
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    codec=CodecGPU(coder)
    # ---- WHT parity + bench ----
    torch.manual_seed(0)
    lf=open(RES/'wht97.jsonl','a')
    for N in (4096,12288):
        x=torch.randn(N,device='cuda:0')
        din=torch.sign(torch.randn(N,device='cuda:0')); din=torch.where(din>=0,torch.tensor(1.0,device='cuda:0'),torch.tensor(-1.0,device='cuda:0'))
        sv=torch.rand(N,device='cuda:0')*0.5+0.75
        out=torch.empty(N,device='cuda:0')
        ext.launch_wht_pre(x,din,sv,out); torch.cuda.synchronize()
        # torch reference: Had4096 blocks: reshape [blocks,64,64] apply H64 both sides? preapply_had dim1 blk4096 = kron H64xH64 via two-sided: use packed85 had_in_apply
        from packed85 import had_in_apply
        ref=had_in_apply((x*din).reshape(1,-1),1,4096).reshape(-1)*sv
        md=float((out-ref).abs().max())
        # bench
        for _ in range(10): ext.launch_wht_pre(x,din,sv,out)
        torch.cuda.synchronize(); ts=[]
        for _ in range(50):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); ext.launch_wht_pre(x,din,sv,out); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
        rec=dict(kind='wht_pre',N=N,maxdiff=md,median_us=round(median(ts),2))
        lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
    for M in (1024,4096,12288):
        y=torch.randn(M,device='cuda:0'); dout=torch.sign(torch.randn(M,device='cuda:0')); dout=torch.where(dout>=0,torch.tensor(1.0,device='cuda:0'),torch.tensor(-1.0,device='cuda:0'))
        out=torch.empty(M,device='cuda:0')
        ext.launch_wht_post(y,dout,out); torch.cuda.synchronize()
        from packed85 import decode_U85
        from cslq import quantize as CQ
        ref=CQ.preapply_had(y.reshape(-1,1),0,128).reshape(-1)*dout
        md=float((out-ref).abs().max())
        for _ in range(10): ext.launch_wht_post(y,dout,out)
        torch.cuda.synchronize(); ts=[]
        for _ in range(50):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); ext.launch_wht_post(y,dout,out); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
        rec=dict(kind='wht_post',M=M,maxdiff=md,median_us=round(median(ts),2))
        lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
    lf.close()
    print('WHT DONE %.0fs'%(time.time()-t00),flush=True)
    # ---- GEMV parity + bench ----
    from fastcore.pack import unpack8_fast
    lf=open(RES/'gemv97.jsonl','a')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    torch.manual_seed(1)
    for sname,key in shapes:
        e=ckpt['matrices'][key] if 'ckpt' in dir() else None
    # ckpt from earlier scope not retained; reload
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    for sname,key in shapes:
        e=ckpt['matrices'][key]; pu=e['packed_u64']
        M=int(e['su'].numel()); N=int(e['sv'].numel())
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw,k=unpack8_fast(hi,lo)
        V=coder.decode(k.reshape(-1),rw.reshape(-1)).astype(np.float32)
        su=e['su'].float(); sv=e['sv'].float()
        din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
        x=torch.randn(N)
        # torch reference full linear
        Vt=torch.from_numpy(V).reshape(M,N).to('cuda:0')
        Wfull=decode_U85(Vt,su.to('cuda:0'),sv.to('cuda:0'),torch.ones(N,device='cuda:0'),din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
        y_ref=(Wfull@x.to('cuda:0')).float().cpu()
        packed_t=(pu.view(torch.uint64) if pu.dtype==torch.int64 else pu).to('cuda:0')
        # kernel path: wht_pre -> gemv -> wht_post
        xg=x.to('cuda:0'); xrot=torch.empty(N,device='cuda:0'); yrot=torch.empty(M,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
        su_t=su.to('cuda:0'); sv_t=sv.to('cuda:0')
        ext.launch_wht_pre(xg,din_t.to('cuda:0'),sv_t,xrot)
        for mode,lut in [(2,0),(2,1)]:
            ext.launch_gemv(packed_t,su_t,xrot,yrot,mode,lut,tabs)
            torch.cuda.synchronize()
            ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
            yk=yout.cpu()
            cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
            rec=dict(kind='parity',shape=sname,key=key,mode=mode,lut=lut,cos=cos,rel_L2=rel,maxdiff=mx)
            lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
        # bench cold rotating copies
        pbytes=int(pu.numel()*8)
        ncopy=max(2,int(90e6//max(pbytes,1))+1)
        copies=[packed_t.clone() for _ in range(ncopy)]
        for mode,lut,lab in [(0,0,'loadonly'),(1,0,'treeonly'),(2,0,'A'),(2,1,'B')]:
            for _ in range(5): ext.launch_gemv(copies[0],su_t,xrot,yrot,mode,lut,tabs)
            torch.cuda.synchronize()
            ts=[]
            for it in range(50):
                s=torch.cuda.Event(enable_timing=True); ee=torch.cuda.Event(enable_timing=True)
                s.record(); ext.launch_gemv(copies[it%ncopy],su_t,xrot,yrot,mode,lut,tabs); ee.record(); ee.synchronize()
                ts.append(s.elapsed_time(ee)*1000)
            med=median(ts)
            rec=dict(kind='bench',shape=sname,key=key,mode=mode,lut=lut,label=lab,median_us=round(med,1),
                     eff_GBs=round(pbytes/(med*1e-6)/1e9,1),pct_peak=round(pbytes/(med*1e-6)/640e9*100,1),ncopy=ncopy)
            lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
        del copies,V,Vt,Wfull,packed_t; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    print('GEMV97 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
