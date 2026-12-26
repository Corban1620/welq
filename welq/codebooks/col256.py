"""WELQ V2-Col256 multi-BPW codebook, packing and deterministic decode helpers.

Format (zero cross-tile state):
  * One Col256 tile = 256 consecutive weights of one matrix column.
  * V = 2 coordinates per trellis step, T = 128 steps.
  * K = 2*b bits per step, b in {2.0,2.5,3.0,3.5,4.0} -> K in {4,5,6,7,8}.
  * State width L (default: 10,9,8,8,8); total index bits Wbits = L+K.
  * Edge index W = state | (symbol << L); state_next = (W >> K) & ((1<<L)-1).
  * Each tile starts at state 0 (zero cross-tile state) and packs T*K bits.
  * Deterministic scalar symmetric Gaussian ICDF codebook: for each edge W,
    thash(W) supplies two codewords (one per coordinate), each a sign + magnitude
    index into an N-entry fp16 Gaussian ICDF magnitude LUT. The 128-entry formula
    is bit-identical to exp110's V2-L14-ICDF codebook.
  * Lane packing: each tile has 32 lane streams of BP=4*K bits (16/20/24/28/32).
    For each row-block (M/256), grouped 8 columns at a time, each lane stores its
    8 lane-segments bit-packed into K uint32 words: shape [ntr, N/8, 32, K].
"""
from __future__ import annotations
import math, struct
from statistics import NormalDist
from functools import lru_cache
import numpy as np

BPWS=(1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5,4.0)
# Default L per rate and optional alternative-L candidates tested in exp124 Step1.
CFGS={
    1.5: dict(b=1.5,k=3,L=11,L_options=(11,)),
    1.75: dict(b=1.75,k=3,k_alt=4,L=11,L_options=(11,)),
    2.0: dict(b=2.0,k=4,L=10,L_options=(10,11,12)),
    2.25: dict(b=2.25,k=4,k_alt=5,L=10,L_options=(10,11)),
    2.5: dict(b=2.5,k=5,L=9, L_options=(9,10)),
    2.75: dict(b=2.75,k=5,k_alt=6,L=10,L_options=(10,11)),
    3.0: dict(b=3.0,k=6,L=8, L_options=(8,9,10)),
    3.5: dict(b=3.5,k=7,L=8, L_options=(8,)),
    4.0: dict(b=4.0,k=8,L=8, L_options=(8,9)),
}
LUT_CHOICES=(128,512,1024)
T=128
V=2
PACK_MASK32=0xFFFFFFFF

def rate_n_lut(bpw: float) -> int:
    """Default LUT: 128-entry (256 B) fast path for 2.0 bpw, 1024-entry (2 KB) otherwise."""
    return 128 if abs(float(bpw)-2.0)<1e-9 else 1024

def cfg(bpw: float, L: int | None = None) -> dict:
    key=round(float(bpw),2)
    c=dict(CFGS[key])
    c.setdefault('k_alt',0)
    if L is not None:
        assert L in c['L_options'], (bpw,L,c['L_options'])
        c['L']=L
    k=c['k']; k2=c['k_alt']; l=c['L']
    tile_bits=(T*k) if k2==0 else ((T//2)*(k+k2))
    words_per_tile=(tile_bits+63)//64
    lane_bits=(4*k) if k2==0 else (2*(k+k2))
    lane_words=(lane_bits*8+31)//32 if k2==0 else (lane_bits*8)//16
    c.update(T=T,V=V,bpw=c['b'],bits_per_step=k if k2==0 else (k+k2)/2.0,
             states=1<<l,edges=1<<max(k,k2),ladder_bits=l+max(k,k2),
             tile_bits=tile_bits,lane_bits=lane_bits,words_per_tile=words_per_tile,
             lut_entries_default=128,lane_words=lane_words,col256=(256%256==0))
    return c

@lru_cache(maxsize=None)
def build_lut(n_lut: int = 128) -> np.ndarray:
    """Symmetric scalar Gaussian ICDF magnitude LUT (fp16 exact), N entries."""
    assert n_lut in LUT_CHOICES, n_lut
    nd=NormalDist()
    return np.array([nd.inv_cdf(0.5+(j+0.5)/(2.0*float(n_lut))) for j in range(n_lut)],dtype=np.float32).astype(np.float16)

def thash_np(w: np.ndarray) -> np.ndarray:
    W=np.asarray(w,dtype=np.uint64)
    h=(W*np.uint64(0x2C1B3C6D))&np.uint64(PACK_MASK32)
    return h ^ (h>>np.uint64(16))

def make_emit(k: int, L: int, n_lut: int = 128):
    """Return (emit float32 [2^(L+k),2] fp16-exact, lut float16 [n_lut]).

    LUT sizes are strictly nested: the 128-entry formula reproduces exp110's
    V2-L14-ICDF codebook exactly (h>>24, (h>>16)&255), and 512/1024-entry
    codewords refine the same magnitude index by appending 2/3 low magnitude
    bits taken from the remaining low 16 bits of thash(W)."""
    logn=int(round(math.log2(n_lut))); assert (1<<logn)==n_lut and logn in (7,9,10)
    mag=build_lut(n_lut).astype(np.float16).astype(np.float32)
    Wbits=L+k
    W=np.arange(1<<Wbits,dtype=np.uint64)
    h=thash_np(W)
    base0=((h>>np.uint64(24))&np.uint64(0xFF))
    base1=((h>>np.uint64(16))&np.uint64(0xFF))
    if logn==7:
        m0=(base0&np.uint64(127)).astype(np.int64); m1=(base1&np.uint64(127)).astype(np.int64)
        s0=np.where(((base0>>np.uint64(7))&np.uint64(1))!=0,-1.0,1.0).astype(np.float32)
        s1=np.where(((base1>>np.uint64(7))&np.uint64(1))!=0,-1.0,1.0).astype(np.float32)
    else:
        extra=logn-7
        exmask=np.uint64((1<<extra)-1)
        ex0=(h>>np.uint64(16-extra))&exmask
        ex1=(h>>np.uint64(16-2*extra))&exmask
        m0=((((base0&np.uint64(127))<<np.uint64(extra))|ex0)).astype(np.int64)
        m1=((((base1&np.uint64(127))<<np.uint64(extra))|ex1)).astype(np.int64)
        s0=np.where(((base0>>np.uint64(7))&np.uint64(1))!=0,-1.0,1.0).astype(np.float32)
        s1=np.where(((base1>>np.uint64(7))&np.uint64(1))!=0,-1.0,1.0).astype(np.float32)
    emit=np.stack([s0*mag[m0],s1*mag[m1]],axis=1).astype(np.float32)
    return emit, build_lut(n_lut)

def emit_to_half2_u32(emit: np.ndarray) -> np.ndarray:
    """Pack [W,2] fp16-exact emit into uint32 half2 array (lo=coord0, hi=coord1)."""
    eh=np.asarray(emit,dtype=np.float16)
    assert np.array_equal(eh.astype(np.float32),emit), 'emit not fp16-exact'
    u=eh.view(np.uint16)
    return (u[:,0].astype(np.uint32)|(u[:,1].astype(np.uint32)<<np.uint32(16))).astype(np.uint32)

def emit_to_torch(emit: np.ndarray, device='cuda:0'):
    import torch
    return torch.from_numpy(np.ascontiguousarray(emit)).to(device)

def emit_half2_to_torch(emit_u32: np.ndarray, device='cuda:0'):
    import torch
    return torch.from_numpy(np.ascontiguousarray(emit_u32)).to(device)

def decode_np(words: np.ndarray, emit: np.ndarray, k: int, L: int, n_lut: int = 128) -> np.ndarray:
    """Reference nested-loop decoder for small parity checks: words [ntiles,2K] -> [ntiles,256]."""
    words=np.asarray(words,dtype=np.uint64)
    nt=words.shape[0]; NW=2*k
    out=np.empty((nt,256),dtype=np.float32)
    mask=(1<<L)-1
    for tile in range(nt):
        state=0; w=words[tile]
        for t in range(128):
            bit=t*k; wi=bit>>6; off=bit&63
            lo=w[wi]; hi=w[wi+1] if wi+1<NW else np.uint64(0)
            nb=int((((lo>>np.uint64(off))|((hi<<np.uint64(64-off)) if off else np.uint64(0))) & np.uint64((1<<k)-1)))
            W=int(state|(nb<<L))
            out[tile,2*t]=emit[W,0]; out[tile,2*t+1]=emit[W,1]
            state=int((W>>k)&mask)
    return out

def decode_torch(words, emit, k: int, L: int):
    """Vectorized torch decoder (works on CPU/CUDA) bit-exact to decode_np (fp16->fp32 emit)."""
    import torch
    if not isinstance(emit,torch.Tensor): emit=torch.as_tensor(emit)
    if emit.dtype!=torch.float32: emit=emit.float()
    if not isinstance(words,torch.Tensor): words=torch.as_tensor(words)
    words=words.to(torch.int64)
    nt=words.shape[0]; NW=2*k; T=128
    dev=words.device
    emit=emit.to(dev)
    out=torch.empty((nt,256),dtype=torch.float32,device=dev)
    state=torch.zeros(nt,dtype=torch.int64,device=dev)
    mask=(1<<L)-1; kmask=(1<<k)-1
    for t in range(T):
        bit=t*k; wi=bit>>6; off=bit&63
        if off:
            # logical (unsigned) right shift of the 64-bit word: mask off sign extension
            lo=torch.bitwise_and(torch.bitwise_right_shift(words[:,wi],off),(1<<(64-off))-1)
            hi=(torch.bitwise_left_shift(words[:,wi+1],64-off)) if wi+1<NW else torch.zeros_like(lo)
            comb=torch.bitwise_or(lo,hi)
        else:
            comb=words[:,wi]
        nb=torch.bitwise_and(comb,kmask)
        W=torch.bitwise_or(state,torch.bitwise_left_shift(nb,L))
        out[:,2*t]=emit[W,0]; out[:,2*t+1]=emit[W,1]
        state=torch.bitwise_and(torch.bitwise_right_shift(W,k),mask)
    return out

# ---------------- lane packing [ntr, N/8, 32 lanes, K uint32] ----------------
def words_to_lane_segments(words: np.ndarray, k: int) -> np.ndarray:
    """words uint64 [ntr,N,2K] -> lane segments uint32 [ntr,N,32] of BP=4K bits each."""
    w=np.asarray(words,dtype=np.uint64)
    assert w.ndim==3 and w.shape[2]==2*k and w.shape[1]%8==0
    ntr,N,NW=w.shape; BP=4*k; maskBP=(1<<BP)-1
    segs=np.empty((ntr,N,32),dtype=np.uint32)
    for l in range(32):
        bit=l*BP; wi=bit//64; off=bit%64
        lo=w[:,:,wi] >> np.uint64(off)
        if off:
            hi=(w[:,:,wi+1]<<np.uint64(64-off)) if wi+1<NW else np.zeros_like(lo)
            val=lo|hi
        else:
            val=lo
        segs[:,:,l]=(val & np.uint64(maskBP)).astype(np.uint32)
    return segs

def words_to_packed(words: np.ndarray, ntr: int, N: int, k: int) -> np.ndarray:
    """Pack tile words [ntr,N,2K] into lane layout [ntr,N/8,32,K] uint32."""
    w=np.asarray(words,dtype=np.uint64).reshape(ntr,N,2*k)
    segs=words_to_lane_segments(w,k)  # [ntr,N,32]
    BP=4*k; ncg=N//8
    sg=segs.reshape(ntr,ncg,8,32).transpose(0,1,3,2)  # [ntr,ncg,32,8] segs for 8 cols
    out_wc=np.zeros((ntr,ncg,32,k),dtype=np.uint32)
    # concatenate 8 segments of BP bits into K uint32 words, vectorized over (ntr,ncg,32)
    for c in range(8):
        seg=sg[...,c].astype(np.uint64)
        bit=c*BP; wi=bit>>5; off=bit&31
        low=((seg<<np.uint64(off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        out_wc[:,:,:,wi] |= low
        if off+BP>32:
            sh=32-off
            spill=(seg>>np.uint64(sh)).astype(np.uint32)
            out_wc[:,:,:,wi+1] |= spill
    return np.ascontiguousarray(out_wc)

def packed_to_words(packed: np.ndarray, ntr: int, N: int, k: int) -> np.ndarray:
    """Inverse unpack of lane layout [ntr,N/8,32,K] -> [ntr,N,2K] uint64 (small-check reference)."""
    P=np.asarray(packed,dtype=np.uint32).reshape(ntr,N//8,32,k)
    BP=4*k; maskBP=(1<<BP)-1; NW=2*k
    out=np.zeros((ntr,N,NW),dtype=np.uint64)
    for tr in range(ntr):
        for cg in range(N//8):
            for l in range(32):
                ws=P[tr,cg,l]
                # extract 8 column segments from this lane's K words
                segs=[]
                for c in range(8):
                    bit=c*BP; wi=bit>>5; off=bit&31
                    val=int(ws[wi])>>off
                    if off>0 and wi+1<k:
                        val |= int(ws[wi+1])<<(32-off)
                    segs.append(val & maskBP)
                # deposit each column's lane segment into its tile bitstream
                for c in range(8):
                    col=cg*8+c; seg=int(segs[c]); bit=l*BP
                    wi=bit>>6; off=bit&63
                    out[tr,col,wi] |= np.uint64((seg<<off) & 0xFFFFFFFFFFFFFFFF)
                    if off+BP>64:
                        out[tr,col,wi+1] |= np.uint64(seg>>(64-off))
    return out

def quant_scale_for_bpw(bpw: float) -> float:
    return float(bpw)

def effective_bits_per_weight() -> float:
    return 2.0  # payload bits per weight per unit of bpw index (b)

__all__=['BPWS','CFGS','LUT_CHOICES','rate_n_lut','cfg','build_lut','thash_np','make_emit','emit_to_half2_u32',
         'emit_to_torch','emit_half2_to_torch','decode_np','decode_torch','words_to_lane_segments',
         'words_to_packed','packed_to_words']

# ---------------- exp124 fractional alternating-k packing (uint16 lane layout) ----------------
def _extract_u64_words(words, bitpos, width):
    """Extract scalar-width bits at scalar bitpos from words[..., NW] uint64 -> uint64."""
    wi=bitpos>>6; off=bitpos&63
    v=words[...,wi] >> np.uint64(off)
    if off and off+width>64:
        v=v | (words[...,wi+1] << np.uint64(64-off))
    return v & np.uint64((1<<width)-1)

def _pack_uint63(acc3):
    return acc3

def words_to_packed_frac(words, ntr, N, k0, k1):
    w=np.asarray(words,dtype=np.uint64).reshape(ntr,N,-1)
    NW=w.shape[-1]; BP=2*(k0+k1); assert BP in (18,22)
    assert NW*64==32*BP  # 576/704 bits per tile
    assert N%8==0; ncg=N//8
    NW16=(8*BP)//16
    out=np.zeros((ntr,ncg,32,NW16),dtype=np.uint16)
    for l in range(32):
        segs=np.empty((ntr,N),dtype=np.uint64)
        for cidx in range(N):
            pass
        # vectorized over all columns/tiles
        pos=l*BP; wi=pos>>6; off=pos&63
        if off==0:
            segs=w[:,:,wi] & np.uint64((1<<BP)-1)
        else:
            segs=w[:,:,wi] >> np.uint64(off)
            if off+BP>64:
                segs=segs | (w[:,:,wi+1] << np.uint64(64-off)) if wi+1<NW else segs
            segs=segs & np.uint64((1<<BP)-1)
        sg=segs.reshape(ntr,ncg,8)
        acc=[np.zeros((ntr,ncg),dtype=np.uint64) for _ in range(3)]
        for c in range(8):
            posc=c*BP; wic=posc>>6; offc=posc&63
            seg=sg[:,:,c]
            acc[wic] = acc[wic] | ((seg << np.uint64(offc)) & np.uint64(0xFFFFFFFFFFFFFFFF))
            if offc+BP>64:
                acc[wic+1] = acc[wic+1] | (seg >> np.uint64(64-offc))
        for j in range(NW16):
            bit=16*j; wj=bit>>6; oj=bit&63
            v=acc[wj] >> np.uint64(oj)
            if oj+16>64:
                v = v | (acc[wj+1] << np.uint64(64-oj))
            out[:,:,l,j]=(v & np.uint64(0xFFFF)).astype(np.uint16)
    return np.ascontiguousarray(out)

def packed_to_words_frac(packed, ntr, N, k0, k1):
    P=np.asarray(packed,dtype=np.uint16).reshape(ntr,N//8,32,-1)
    BP=2*(k0+k1); NW16=(8*BP)//16; ncg=N//8
    NW=9 if BP==18 else 11
    outv=np.zeros((ntr,ncg,8,NW),dtype=np.uint64)
    for l in range(32):
        acc=[np.zeros((ntr,ncg),dtype=np.uint64) for _ in range(3)]
        for j in range(NW16):
            bit=16*j; wj=bit>>6; oj=bit&63
            v=P[:,:,l,j].astype(np.uint64)
            acc[wj] = acc[wj] | ((v << np.uint64(oj)) & np.uint64(0xFFFFFFFFFFFFFFFF))
            if oj+16>64:
                acc[wj+1] = acc[wj+1] | (v >> np.uint64(64-oj))
        for c in range(8):
            posc=c*BP; wic=posc>>6; offc=posc&63
            seg=acc[wic] >> np.uint64(offc)
            if offc+BP>64:
                seg = seg | (acc[wic+1] << np.uint64(64-offc))
            seg = seg & np.uint64((1<<BP)-1)
            pos=l*BP; wi=pos>>6; off=pos&63
            outv[:,:,c,wi] = outv[:,:,c,wi] | ((seg << np.uint64(off)) & np.uint64(0xFFFFFFFFFFFFFFFF))
            if off+BP>64:
                outv[:,:,c,wi+1] = outv[:,:,c,wi+1] | (seg >> np.uint64(64-off))
    return np.ascontiguousarray(outv.reshape(ntr,N,NW))

def decode_torch_frac(words, emit, k0, k1, L, T=128, start_states=None, tb_mode=0):
    import torch
    if not torch.is_tensor(emit): emit=torch.as_tensor(emit)
    emit=emit.float(); words=words.to(torch.int64)
    nt=words.shape[0]; dev=words.device
    NW=words.shape[1]; TB=(T//2)*(k0+k1)
    mask=(1<<L)-1
    def extract(pos,width):
        wi=pos>>6; off=pos&63
        if off==0:
            v=words[:,wi]
        else:
            v=torch.bitwise_right_shift(words[:,wi],off) & ((1<<(64-off))-1)
            if off+width>64 and wi+1<NW:
                v=torch.bitwise_or(v,torch.bitwise_left_shift(words[:,wi+1],64-off))
        return v & ((1<<width)-1)
    if tb_mode==2:
        state=extract(TB-L,L)
    elif tb_mode==1 and start_states is not None:
        state=start_states.to(torch.int64)
    else:
        state=torch.zeros(nt,dtype=torch.int64,device=dev)
    out=torch.empty((nt,2*T),dtype=torch.float32,device=dev)
    for t in range(T):
        kt=k1 if (t&1) else k0
        bp=(t>>1)*(k0+k1)+(k0 if (t&1) else 0)
        nb=extract(bp,kt)
        W=torch.bitwise_or(state,torch.bitwise_left_shift(nb,L))
        out[:,2*t]=emit[W,0]; out[:,2*t+1]=emit[W,1]
        state=torch.bitwise_and(torch.bitwise_right_shift(W,kt),mask)
    return out

def decode_torch_general(words, emit, k0, k1, L, T=128, start_states=None, tb_mode=0):
    import torch
    if not torch.is_tensor(emit): emit=torch.as_tensor(emit)
    emit=emit.float(); words=words.to(torch.int64)
    nt=words.shape[0]; dev=words.device; NW=words.shape[1]
    TB=(T*k0) if k1==0 else ((T//2)*(k0+k1))
    mask=(1<<L)-1
    def extract(pos,width):
        wi=pos>>6; off=pos&63
        if off==0:
            v=words[:,wi]
        else:
            v=torch.bitwise_right_shift(words[:,wi],off) & ((1<<(64-off))-1)
            if off+width>64 and wi+1<NW:
                v=torch.bitwise_or(v,torch.bitwise_left_shift(words[:,wi+1],64-off))
        return v & ((1<<width)-1)
    if tb_mode==2:
        state=extract(TB-L,L)
    elif tb_mode==1 and start_states is not None:
        state=start_states.to(torch.int64)
    else:
        state=torch.zeros(nt,dtype=torch.int64,device=dev)
    out=torch.empty((nt,2*T),dtype=torch.float32,device=dev)
    for t in range(T):
        kt=(k1 if (t&1) else k0) if k1>0 else k0
        if k1>0: bp=(t>>1)*(k0+k1)+(k0 if (t&1) else 0)
        else: bp=t*k0
        nb=extract(bp,kt)
        W=torch.bitwise_or(state,torch.bitwise_left_shift(nb,L))
        out[:,2*t]=emit[W,0]; out[:,2*t+1]=emit[W,1]
        state=torch.bitwise_and(torch.bitwise_right_shift(W,kt),mask)
    return out
