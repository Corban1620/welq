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
def build_luts(force=False,colab=False):
    global _LUTS
    p=WORK/'luts109.pt'
    if p.exists() and not force:
        d=torch.load(str(p),weights_only=False,map_location='cpu')
        _LUTS=d; return d
    # KMeans4D: 2048 positive 4D centroids on 2,000,000 |N(0,I4)|, seed 42
    from trellis103 import train_kmeans_nd
    torch.manual_seed(42)
    G4=torch.randn(2_000_000,4,device='cuda:0').abs()
    lut4d_km=train_kmeans_nd(G4,2048,seed=42,iters=40).half().cpu().numpy()
    del G4; torch.cuda.empty_cache()
    # Stratified 64x64 positive |N(0,1)| ICDF grid (half-normal quantiles), shuffled seed 42
    nd=statistics.NormalDist()
    q=np.array([nd.inv_cdf(0.5+0.5*(j+0.5)/64.0) for j in range(64)],dtype=np.float32)  # half-normal quantiles (0..63)
    grid=np.stack([np.repeat(q,64),np.tile(q,64)],axis=1).astype(np.float16)  # (i,j)
    perm=np.random.default_rng(42).permutation(4096)
    lut2d_strat=grid[perm].copy()
    # ICDF 128-magnitude control
    icdf_mag=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16)
    d=dict(lut4d_km=lut4d_km,lut2d_strat=lut2d_strat,icdf_mag=icdf_mag)
    torch.save(d,str(p)); _LUTS=d; return d
def make_emit(variant):
    """Returns (emit_np float32 [2^(L+k),V] with fp16-exact values, meta dict, lut_fp16_np)."""
    if variant=='V4-L15-KMeans4D':
        lut=build_luts()['lut4d_km'].astype(np.float16)
        L,k,V,Wbits=7,8,4,15
        W=np.arange(1<<Wbits,dtype=np.uint64); h=hash_w(W)
        idx=((h>>21)&0x7FF).astype(np.int64); sg=((h>>17)&15).astype(np.int64)
        lut32=lut.astype(np.float32)
        sgn=np.where(((sg[:,None]>>np.arange(4)[None,:])&1)==1,-1.0,1.0).astype(np.float32)
        emit=(sgn*lut32[idx]).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=16.0),lut
    if variant=='V2-L14-2DLUTH-Strat':
        lut=build_luts()['lut2d_strat'].astype(np.float16)
        L,k,V,Wbits=10,4,2,14
        W=np.arange(1<<Wbits,dtype=np.uint64); h=hash_w(W)
        idx=((h>>20)&0xFFF).astype(np.int64); s2=((h>>18)&3).astype(np.int64)
        lut32=lut.astype(np.float32)
        s0=np.where((s2&1),-1.0,1.0).astype(np.float32); s1=np.where((s2>>1)&1,-1.0,1.0).astype(np.float32)
        emit=np.stack([s0*lut32[idx,0],s1*lut32[idx,1]],axis=1).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=16.0),lut
    if variant=='V2-L14-ICDF':
        mag=build_luts()['icdf_mag'].astype(np.float16).astype(np.float32)
        L,k,V,Wbits=10,4,2,14
        W=np.arange(1<<Wbits,dtype=np.int64); h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
        b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
        w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
        w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
        emit=np.stack([w0,w1],axis=1).astype(np.float32)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits,lut_kb=0.5),mag
    raise ValueError(variant)
def emit_transposed_v4(emit):
    """Build transposed uint2 fp16 emit table T[e, s] for V4-L15 fast kernel.
    e = (sp<<1)|low (0..255), s = next state 0..127, W = sp | ((((s<<1)|low))<<7). T shape [256,128,4] float16."""
    E,S,L,k=256,128,7,8
    e=np.arange(E,dtype=np.int64); s=np.arange(S,dtype=np.int64)
    sp=(e>>1).reshape(E,1); low=(e&1).reshape(E,1)
    nbv=((s.reshape(1,S)<<1)|low)
    W=(sp | (nbv<<L)).astype(np.int64)
    emit_h=emit.astype(np.float16)  # values are fp16-exact
    assert np.array_equal(emit_h.astype(np.float32),emit), 'emit not fp16-exact'
    T=emit_h[W]  # [E,S,4]
    return np.ascontiguousarray(T), W
