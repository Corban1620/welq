"""exp109 Step1: optimal 16KB LUT codebooks (V4-L15-KMeans4D, V2-L14-2DLUTH-Strat, ICDF control) + emit/transposed builders.
Scalar 2-bit payload per weight (0.25 B); LUTs: 16.0 KB fp16 shared for V4/V2-2D, 0.5 KB for ICDF (<=16KB budget)."""
import sys,os,json,statistics,time
sys.path[:0]=['../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
import torch
from pathlib import Path
WORK=Path('../exp_opt109/work')
_LUTS=None
def hash_w(W):
    h=(W.astype(np.uint64)*np.uint64(0x2C1B3C6D))&np.uint64(0xFFFFFFFF)
    return h^(h>>np.uint64(16))
def build_luts(force=False):
    global _LUTS
    p=WORK/'luts110.pt'
    if p.exists() and not force:
        d=torch.load(str(p),weights_only=False,map_location='cpu'); _LUTS=d; return d
    from trellis103 import train_kmeans_nd
    # 2D LUT: 4096 Lloyd KMeans++ centroids on 2M |N(0,I2)|, seed 42, shuffled seed 42
    torch.manual_seed(42)
    G2=torch.randn(2_000_000,2,device='cuda:0').abs()
    lut2d=torch.from_numpy(train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy())
    del G2; torch.cuda.empty_cache()
    lut2d=lut2d.numpy()
    perm=np.random.default_rng(42).permutation(4096)
    lut2d_km=np.ascontiguousarray(lut2d[perm].astype(np.float16))
    # 4D: reuse exp109 km (same training seed42) if available
    p109=Path('../exp_opt109/work/luts109.pt')
    if p109.exists():
        lut4d_km=torch.load(str(p109),weights_only=False,map_location='cpu')['lut4d_km'].astype(np.float16)
    else:
        torch.manual_seed(42); G4=torch.randn(2_000_000,4,device='cuda:0').abs()
        lut4d_km=train_kmeans_nd(G4,2048,seed=42,iters=40).half().cpu().numpy().astype(np.float16); del G4
    nd=statistics.NormalDist()
    icdf_mag=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16)
    d=dict(lut2d_km=lut2d_km,lut4d_km=lut4d_km,icdf_mag=icdf_mag)
    torch.save(d,str(p)); _LUTS=d; return d
def hash_w(W):
    h=(W.astype(np.uint64)*np.uint64(0x2C1B3C6D))&np.uint64(0xFFFFFFFF)
    return h^(h>>np.uint64(16))
def make_emit(variant):
    """Returns (emit_np float32 [2^(L+k),V] fp16-exact, meta dict, lut fp16 np)."""
    luts=build_luts()
    if variant=='V2-L14-ICDF':
        mag=luts['icdf_mag'].astype(np.float16).astype(np.float32)
        L,k,V,Wbits=10,4,2,14
        W=np.arange(1<<Wbits,dtype=np.int64); h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
        b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
        w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
        w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
        emit=np.stack([w0,w1],axis=1).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=0.25),luts['icdf_mag']
    if variant in ('V2-L14-2DLUT-KM','V2-L15-2DLUT-KM','V2-L16-2DLUT-KM'):
        lut=luts['lut2d_km'].astype(np.float16)
        L=10 if variant.startswith('V2-L14') else (11 if variant.startswith('V2-L15') else 12)
        k,V=4,2; Wbits=L+k
        W=np.arange(1<<Wbits,dtype=np.uint64); h=hash_w(W)
        idx=((h>>20)&0xFFF).astype(np.int64); s2=((h>>18)&3).astype(np.int64)
        lut32=lut.astype(np.float32)
        s0=np.where((s2&1),-1.0,1.0).astype(np.float32); s1=np.where((s2>>1)&1,-1.0,1.0).astype(np.float32)
        emit=np.stack([s0*lut32[idx,0],s1*lut32[idx,1]],axis=1).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=16.0),lut
    if variant=='V4-L16-KMeans4D':
        lut=luts['lut4d_km'].astype(np.float16)
        L,k,V,Wbits=8,8,4,16
        W=np.arange(1<<Wbits,dtype=np.uint64); h=hash_w(W)
        idx=((h>>21)&0x7FF).astype(np.int64); sg=((h>>17)&15).astype(np.int64)
        lut32=lut.astype(np.float32)
        sgn=np.where(((sg[:,None]>>np.arange(4)[None,:])&1)==1,-1.0,1.0).astype(np.float32)
        emit=(sgn*lut32[idx]).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=16.0),lut
    if variant=='V4-L16-ICDF4':
        mag=luts['icdf_mag'].astype(np.float16).astype(np.float32)
        L,k,V,Wbits=8,8,4,16
        W=np.arange(1<<Wbits,dtype=np.uint64)
        hA=hash_w(W); hB=hash_w(W ^ np.uint64(0x9E3779B9))
        cols=[]
        for hh,sh in [(hA,24),(hA,16),(hB,24),(hB,16)]:
            b=((hh>>np.uint64(sh))&np.uint64(255)).astype(np.int64)
            cols.append(np.where((b>>7)&1,-1.0,1.0).astype(np.float32)*mag[b&127])
        emit=np.stack(cols,axis=1).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=0.25),luts['icdf_mag']
    raise ValueError(variant)
def emit_transposed_v2(emit,L):
    """T2[b*S + s] uint32 half2 transposed fp16 emit for V2 multi-state fwd kernel;
    W(s,b) = (((s<<4)&mask)|b) | ((s>>(L-4))<<L)."""
    S=1<<L; mask=S-1
    b=np.arange(16,dtype=np.int64).reshape(16,1); s=np.arange(S,dtype=np.int64).reshape(1,S)
    pred=((s<<4)&mask)|b
    nb=s>>(L-4)
    W=(pred|(nb<<L)).astype(np.int64)
    eh=emit.astype(np.float16); assert np.array_equal(eh.astype(np.float32),emit),'emit not fp16-exact'
    uh=eh.view(np.uint16)
    u32=(uh[W][...,0].astype(np.uint32)|(uh[W][...,1].astype(np.uint32)<<np.uint32(16)))
    return np.ascontiguousarray(u32.reshape(16,S))
def emit_transposed_v4_L16(emit):
    """T4[sp*256 + s] uint64 (4xfp16) transposed emit for V4 L=8 k=8: W = sp | (s<<8)."""
    sp=np.arange(256,dtype=np.int64).reshape(256,1); s=np.arange(256,dtype=np.int64).reshape(1,256)
    W=(sp|(s<<8)).astype(np.int64)
    eh=emit.astype(np.float16); assert np.array_equal(eh.astype(np.float32),emit),'emit not fp16-exact'
    T=np.ascontiguousarray(eh[W]).reshape(256,256,4)
    return T
