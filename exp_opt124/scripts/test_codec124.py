import sys,math,time
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path.insert(0,str(ROOT))
import numpy as np, torch
from welq.codebooks.col256 import *
from welq.codebooks.col256 import decode_torch_frac, words_to_packed_frac, packed_to_words_frac
from welq.quant.codec import Col256Codec
BD='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
DEV='cuda:0'
cfgs=[(1.5,11,0,1),(2.0,10,0,1),(2.0,11,2,8),(2.0,12,2,32),(2.25,10,0,1),(2.25,10,2,8),(2.5,9,0,1),(2.5,10,2,8),(2.75,10,0,1),(3.0,8,0,1),(3.0,9,2,8),(3.5,8,1,1),(4.0,8,0,1),(4.0,9,2,8)]
for bpw,L,tb,Kc in cfgs:
    c=Col256Codec(bpw,L,n_lut=1024,device=DEV,build_dir=BD,tb_mode=tb,Kc=Kc)
    B=64
    X=torch.randn((B,256),device=DEV)
    P,w,st=c.encode_points_ext(X)
    if tb==1:
        P2=c.decode_words(w,start_states=st,tb_mode=1)
    else:
        P2=c.decode_words(w)
    md=float((P-P2).abs().max()); assert md==0.0,(bpw,L,tb,md)
    # decode reference
    if c.fractional:
        Pref=decode_torch_frac(w,c.emit_torch if hasattr(c,'emit_torch') else torch.from_numpy(c.emit).to(DEV),c.k0,c.k1,c.L,start_states=st if tb==1 else None,tb_mode=tb)
    else:
        # torch decode via nibble bits
        em=torch.from_numpy(c.emit).to(DEV); ww=w.to(torch.int64); nt=B; dev=DEV
        T=128; K=c.k; NW=2*K; mask=(1<<L)-1
        def ext(pos,width):
            wi=pos>>6; off=pos&63
            v=torch.bitwise_right_shift(ww[:,wi],off) if off else ww[:,wi]
            if off==0: v=ww[:,wi]
            else: v=torch.bitwise_and(v,(1<<(64-off))-1)
            if off and off+width>64 and wi+1<NW: v=torch.bitwise_or(v,torch.bitwise_left_shift(ww[:,wi+1],64-off))
            return torch.bitwise_and(v,(1<<width)-1)
        if tb==2: state=ext(128*K-L,L)
        elif tb==1: state=st.to(torch.int64)
        else: state=torch.zeros(nt,dtype=torch.int64,device=dev)
        out=torch.empty((nt,256),device=dev)
        for t in range(128):
            nb=ext(t*K,K); W=torch.bitwise_or(state,torch.bitwise_left_shift(nb,L))
            out[:,2*t]=em[W,0]; out[:,2*t+1]=em[W,1]
            state=torch.bitwise_and(torch.bitwise_right_shift(W,K),mask)
        Pref=out
    md2=float((P2-Pref).abs().max()); assert md2==0.0,(bpw,L,tb,md2)
    # pack/unpack roundtrip small matrix
    ntr=1; N=64
    wnp=w[:ntr*N].reshape(ntr,N,c.NW).cpu().numpy().astype(np.uint64)
    if c.fractional:
        pk=words_to_packed_frac(wnp,ntr,N,c.k0,c.k1); back=packed_to_words_frac(pk,ntr,N,c.k0,c.k1)
        assert np.array_equal(back,wnp),(bpw,L)
    else:
        pk=words_to_packed(wnp,ntr,N,c.k); back=packed_to_words(pk,ntr,N,c.k)
        assert np.array_equal(back,wnp),(bpw,L)
    print('OK',bpw,L,'tb',tb,'NW',c.NW,'k',c.k,c.k1,flush=True)
# quantize_welq_batch smoke fractional + integer TB
from welq.quant.moe_quant import quantize_welq_batch
M,N=256,512
W=torch.randn((1,M,N),device=DEV)*0.02
H=torch.eye(N,device=DEV)[None].repeat(1,1,1)
for bpw,L,tb in [(1.5,11,0),(2.0,11,2),(2.25,10,2),(2.75,10,2)]:
    codec=Col256Codec(bpw,L,n_lut=1024,device=DEV,build_dir=BD,tb_mode=tb,Kc=8)
    r=quantize_welq_batch(W.clone(),H.clone(),bpw=bpw,n_lut=1024,codec=codec,su_mode='blend05',mult=1.04,gammas=GAM_R0 if False else (0.45,0.2,0.08,0.03),bpar=16,blk=512,blk_out=128)
    st=r['stats']; print('QUANT',bpw,L,tb,st['bit_error_max'],st['stored_bytes'],st['rms'],r['packed'].shape,r['packed'].dtype,flush=True)
print('CODEC124 ALL PASS')
