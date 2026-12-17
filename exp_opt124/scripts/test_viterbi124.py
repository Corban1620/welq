import sys, os, time, math
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path.insert(0,str(ROOT))
import numpy as np, torch
from torch.utils.cpp_extension import load
from welq.codebooks.col256 import make_emit, emit_to_half2_u32, emit_half2_to_torch
DEV='cuda:0'
bd=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'); bd.mkdir(parents=True,exist_ok=True)
ext=load(name='viterbi_col256',sources=[str(ROOT/'welq/kernels/viterbi_col256.hip')],
         extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(bd),verbose=False)
print('compiled', flush=True)
def run_cfg(L,K0,K1=0,T=128,tb=0,Kc=1,n=16):
    kmax=K1 if K1>0 else K0
    emit,lut=make_emit(kmax,L,1024); em_t=emit_half2_to_torch(emit_to_half2_u32(emit),DEV)
    if K1==0: NW=2*K0 if T==128 else (T*K0+63)//64
    else: NW=((T//2)*(K0+K1)+63)//64
    X=torch.randn((n,2*T),device=DEV)
    words=torch.empty((n,NW),dtype=torch.int64,device=DEV)
    st=torch.zeros((n,),dtype=torch.int32,device=DEV)
    Wt=torch.empty(0,dtype=torch.float32,device=DEV)
    t1=time.time()
    ext.launch_viterbi_mode(X,em_t,Wt,words,st,K0,K1,L,T,tb,Kc)
    torch.cuda.synchronize(); tm=(time.time()-t1)*1000
    P=torch.empty((n,2*T),dtype=torch.float32,device=DEV)
    ext.launch_decode_multi2(words,em_t,P,st,K0,K1,L,T,tb)
    torch.cuda.synchronize()
    # python decode reference from words
    w=words.cpu().numpy().astype(np.uint64)
    def bits_get(row,pos,width):
        wi=pos>>6; off=pos&63; val=int(row[wi])>>off
        if off and wi+1<len(row): val |= int(row[wi+1])<<(64-off)
        return val & ((1<<width)-1)
    TB=(T//2)*(K0+K1) if K1>0 else T*K0
    mask=(1<<L)-1
    s0=[]
    for i in range(n):
        row=w[i]
        if tb==2: state=bits_get(row,TB-L,L)
        elif tb==1: state=int(st[i].item())
        else: state=0
        s0.append(state)
        for t in range(T):
            kt=K1 if (K1>0 and (t&1)) else K0
            bp=(t>>1)*(K0+K1)+(K0 if (t&1) else 0) if K1>0 else t*K0
            nb=bits_get(row,bp,kt)
            W=state|(nb<<L)
            e0=float(emit[W,0]); e1=float(emit[W,1])
            assert abs(e0-float(P[i,2*t].item()))<1e-6 and abs(e1-float(P[i,2*t+1].item()))<1e-6, (L,K0,K1,t,state,nb,W,e0,float(P[i,2*t]),e1,float(P[i,2*t+1]))
            state=(W>>kt)&mask
        if tb==2:
            assert state==s0[i], ('TB not closed',L,K0,K1,s0[i],state)
    print('OK',L,K0,K1,T,'tb',tb,'Kc',Kc,'NW',NW,'ms',round(tm,2),'start0',s0[:3], flush=True)
run_cfg(10,4,0,128,0)
run_cfg(11,4,0,128,0)
run_cfg(12,4,0,128,0)
run_cfg(10,4,0,128,1)
run_cfg(10,4,0,128,2,1)
run_cfg(10,4,0,128,2,8)
run_cfg(10,4,0,128,2,32)
run_cfg(11,3,0,128,2,8)
run_cfg(10,4,5,128,0)
run_cfg(10,5,6,128,0)
run_cfg(10,4,5,128,2,8)
run_cfg(4,8,0,64,0)
run_cfg(6,8,0,64,2,8)
print('ALL KERNEL TESTS PASS')
