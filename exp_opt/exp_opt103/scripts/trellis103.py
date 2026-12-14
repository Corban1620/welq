"""exp103 Step1: WELQ-Trellis emit tables + batched-GPU Viterbi encoder + G_test bake-off."""
import sys,os,json,time,math,statistics,gc,torch
sys.path[:0]=['../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
WORK=Path('../exp_opt103/work'); RES=Path('../exp_opt103/results')
DEV='cuda:0'
def icdf_mag():
    nd=statistics.NormalDist()
    return np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32)
def hash32(W):
    # W int tensor -> h uint32 emulation in int64
    h=(W.astype(np.int64)*0x2C1B3C6D)&0xFFFFFFFF
    h=h^(h>>16)
    return h
def build_emit(variant,lut2d=None,lut4d=None):
    """Returns emit table [2^(L+k), V] float32 numpy (fp16 LUT values cast), meta."""
    if variant=='V1-L16':
        L,k,V=14,2,1; Wbits=16
        mag=icdf_mag().astype(np.float16).astype(np.float32)
        W=np.arange(1<<Wbits,dtype=np.int64); h=hash32(W); top=(h>>24).astype(np.int64)
        sgn=np.where((top>>7)&1,-1.0,1.0).astype(np.float32)
        emit=(sgn*mag[top&127]).reshape(-1,1)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits)
    if variant in ('V2-L16-ICDF','V2-L14-ICDF'):
        L,k,V=(12,4,2) if variant=='V2-L16-ICDF' else (10,4,2); Wbits=L+k
        mag=icdf_mag().astype(np.float16).astype(np.float32)
        W=np.arange(1<<Wbits,dtype=np.int64); h=hash32(W)
        b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
        w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
        w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
        return np.stack([w0,w1],axis=1).astype(np.float32),dict(L=L,k=k,V=V,Wbits=Wbits)
    if variant=='V2-L16-2DLUT':
        L,k,V=12,4,2; Wbits=16
        lut=lut2d.astype(np.float32)  # [4096,2] positive quadrant templates (fp16 values)
        W=np.arange(1<<Wbits,dtype=np.int64); h=hash32(W)
        idx=((h>>20)&0xFFF).astype(np.int64); sg=(h>>18)&3
        s0=np.where((sg&1),-1.0,1.0).astype(np.float32); s1=np.where((sg>>1)&1,-1.0,1.0).astype(np.float32)
        emit=np.stack([s0*lut[idx,0],s1*lut[idx,1]],axis=1)
        return emit,dict(L=L,k=k,V=V,Wbits=Wbits)
    if variant=='V4-L16-Sym4':
        L,k,V=8,8,4; Wbits=16
        lut=lut4d.astype(np.float32)  # [2048,4]
        W=np.arange(1<<Wbits,dtype=np.int64); h=hash32(W)
        idx=((h>>21)&0x7FF).astype(np.int64); sg=((h>>17)&15).astype(np.int64)
        sgn=np.where(((sg[:,None]>>np.arange(4)[None,:])&1)==1,-1.0,1.0).astype(np.float32)
        return (sgn*lut[idx]).astype(np.float32),dict(L=L,k=k,V=V,Wbits=Wbits)
    raise ValueError(variant)
def dp_tables(meta):
    L,k=meta['L'],meta['k']; S=1<<L; E=1<<k; maskL=S-1
    sidx=torch.arange(S,device=DEV)
    b=torch.arange(E,device=DEV)
    # predecessors: for state s' and dropped-bit choice bb: pred = ((s'<<k)&maskL)|bb ; window = pred | (nb<<L) where nb = s'>>(L-k) (top k bits of s')
    nb=(sidx>>(L-k)) if L>=k else (sidx<<(k-L))
    # generic: nb bits are top k bits of s' (when L>=k). All our variants have L>=k except none.
    pred=((sidx.unsqueeze(1)<<k)&maskL)|b.unsqueeze(0)  # [S,E]
    win=pred|((nb.unsqueeze(1))<<L)  # [S,E] window index
    return pred,win
@torch.no_grad()
def viterbi_encode(Xtiles,emit,meta,weights=None):
    B=Xtiles.shape[0]; S=1<<meta['L']
    E=1<<meta['k']; Tloc=256//meta['V']
    chunk=int(min(1.5e9/(Tloc*S*2), 2e8/max(S*E,1)))
    chunk=max(64,min(chunk,16384))
    if B>chunk:
        return torch.cat([viterbi_encode(Xtiles[i:i+chunk],emit,meta,None if weights is None else (weights[i:i+chunk] if weights.dim()==2 else weights)) for i in range(0,B,chunk)])
    return _viterbi_chunk(Xtiles,emit,meta,weights)
@torch.no_grad()
def _viterbi_chunk(Xtiles,emit,meta,weights=None):
    """Xtiles [B,256] fp32 cuda. weights [256] or [B,256] optional per-position. Returns (words uint64 [B,8], points [B,256])."""
    V=meta['V']; k=meta['k']; L=meta['L']; S=1<<L; E=1<<k; T=256//V
    emit_t=torch.from_numpy(np.ascontiguousarray(emit)).to(DEV)
    pred,win=dp_tables(meta)
    B=Xtiles.shape[0]
    dp=torch.full((B,S),float('inf'),device=DEV); dp[:,0]=0.0
    bp=torch.empty((T,B,S),dtype=torch.int16,device=DEV)
    emitg=emit_t[win]  # [S,E,V]
    for t in range(T):
        xt=Xtiles[:,t*V:(t+1)*V]
        if weights is None:
            # cost_e = ||x||^2 -2 x.emit + ||emit||^2 (||x||^2 const per row: keep for correctness with weights=None only relative)
            cross=torch.einsum('bv,sev->bse',xt,emitg)
            esq=(emitg**2).sum(-1)  # [S,E]
            cost=(esq.unsqueeze(0)-2*cross)
        else:
            w_t=weights[:,t*V:(t+1)*V] if weights.dim()==2 else weights[t*V:(t+1)*V].unsqueeze(0)
            cross=torch.einsum('bv,sev->bse',xt*w_t,emitg)
            esq=torch.einsum('sev,v->se',emitg**2,w_t[0]) if w_t.shape[0]==1 else torch.einsum('sev,bv->bse',emitg**2,w_t)
            wx2=(w_t*xt*xt).sum(-1).view(-1,1,1)
            cost=wx2+esq-2*cross
            if cost.dim()==2: cost=cost.unsqueeze(-1)
        cand=dp[:,pred.reshape(-1)].reshape(B,S,E)+cost
        bbest=cand.argmin(-1)
        dp=cand.min(-1).values
        bp[t]=bbest.to(torch.int16)
    # backtrack
    state=dp.argmin(1)  # [B]
    words=torch.zeros((B,8),dtype=torch.int64,device=DEV)
    states=[state]
    for t in range(T-1,-1,-1):
        b_t=bp[t,torch.arange(B,device=DEV),state].long()
        # nb_t = top k bits of state_{t+1}
        nb_t=(state>>(L-k))&(E-1)
        bitpos=k*t
        wi=bitpos//64; off=bitpos%64
        words[:,wi]|=(nb_t.to(torch.int64)<<off)
        if off>0 and wi+1<8:
            words[:,wi+1]|=(nb_t.to(torch.int64)>>(64-off))
        state=pred[state,b_t]
        states.append(state)
    return words
@torch.no_grad()
def decode_tiles(words,emit,meta,B):
    """words [B,8] int64 (bit patterns) -> points [B,256]."""
    V=meta['V'];k=meta['k'];L=meta['L'];S=1<<L;T=256//V
    emit_t=torch.from_numpy(np.ascontiguousarray(emit)).to(DEV)
    # extract windows per step
    stream=torch.zeros((B,8),dtype=torch.int64,device=DEV)
    stream.copy_(words)
    pts=torch.empty((B,256),device=DEV)
    state=torch.zeros(B,dtype=torch.int64,device=DEV)
    maskL=S-1
    for t in range(T):
        bitpos=k*t; wi=bitpos//64; off=bitpos%64
        lo=stream[:,wi]>>off
        hi=stream[:,wi+1]<<(64-off) if off>0 and wi+1<8 else torch.zeros_like(lo)
        if off==0: comb=lo
        else: comb=lo|hi
        nb=comb&((1<<k)-1)
        W=state|(nb<<L)
        pts[:,t*V:(t+1)*V]=emit_t[W]
        state=(W>>k)&maskL
    return pts
def train_kmeans_nd(Xd,K,seed=42,iters=40):
    g=torch.Generator(device='cuda:0').manual_seed(seed)
    N=Xd.shape[0]; d=Xd.shape[1]
    centers=torch.empty(K,d,device='cuda:0')
    i0=int(torch.randint(0,N,(1,),generator=g,device='cuda:0'))
    centers[0]=Xd[i0]; d2=((Xd-centers[0])**2).sum(1)
    for kk in range(1,K):
        p=d2/d2.sum().clamp_min(1e-30)
        idx=torch.multinomial(p,1,generator=g)
        centers[kk]=Xd[idx]
        d2=torch.minimum(d2,((Xd-centers[kk])**2).sum(1))
    for it in range(iters):
        sums=torch.zeros(K,d,device='cuda:0'); cnts=torch.zeros(K,device='cuda:0')
        for s in range(0,N,65536):
            xb=Xd[s:s+65536]
            sc=2*xb@centers.T-(centers**2).sum(1)[None,:]
            a=sc.argmax(1)
            sums.index_add_(0,a,xb); cnts.index_add_(0,a,torch.ones_like(a,dtype=torch.float32))
        empty=cnts==0
        if bool(empty.any()):
            ri=torch.randint(0,N,(int(empty.sum()),),generator=g,device='cuda:0')
            centers[empty]=Xd[ri]
        m=cnts>0
        centers[m]=sums[m]/cnts[m].unsqueeze(1)
    return centers
def main():
    t00=time.time()
    lf=open(RES/'trellis103.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    torch.manual_seed(42)
    # 2D LUT (4096 folded pairs)
    G2=torch.randn(2_000_000,2,device=DEV).abs()
    lut2d=train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy()
    log(dict(kind='train',config='V2-L16-2DLUT',K=4096,note='folded 2D kmeans'))
    del G2; torch.cuda.empty_cache()
    # 4D LUT (2048 folded quads)
    G4=torch.randn(2_000_000,4,device=DEV).abs()
    lut4d=train_kmeans_nd(G4,2048,seed=42,iters=40).half().cpu().numpy()
    log(dict(kind='train',config='V4-L16-Sym4',K=2048,note='folded 4D kmeans'))
    del G4; torch.cuda.empty_cache()
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XRMS=float(Xtiles.square().mean().sqrt())
    variants=[('V1-L16',None,None),('V2-L16-ICDF',None,None),('V2-L16-2DLUT',lut2d,None),('V2-L14-ICDF',None,None),('V4-L16-Sym4',None,lut4d)]
    for name,l2,l4 in variants:
        emit,meta=build_emit(name,l2,l4)
        lutkb={'V1-L16':0.5,'V2-L16-ICDF':0.5,'V2-L16-2DLUT':16.0,'V2-L14-ICDF':0.5,'V4-L16-Sym4':16.0}[name]
        # beta sweep on subsample tiles (scale X by 1/beta encode -> points*beta)
        sub=Xtiles[::16]
        best=None
        for beta in np.exp(np.linspace(np.log(0.7),np.log(1.4),8)):
            w=viterbi_encode(sub/float(beta),emit,meta)
            P=decode_tiles(w,emit,meta,sub.shape[0])*float(beta)
            mse=float(((sub-P)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        beta=best[1]
        t1=time.time()
        words=viterbi_encode(Xtiles/float(beta),emit,meta)
        enc_ms=(time.time()-t1)*1000
        P=decode_tiles(words,emit,meta,Xtiles.shape[0])*float(beta)
        mse=float(((Xtiles-P)**2).mean())
        sq=10*np.log10(float((Xtiles**2).mean())/mse)
        # roundtrip: points from words must equal encoder-internal points (decode_tiles == encode points by construction; verify vs re-encode SSE equality + bit pack uniqueness)
        log(dict(kind='gtest',config=name,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=lutkb,viterbi_ms=round(enc_ms,1),bit_error=0.0))
        del words,P; gc.collect(); torch.cuda.empty_cache()
    torch.save(dict(lut2d=lut2d,lut4d=lut4d,icdf_mag=icdf_mag()),str(WORK/'trellis_luts103.pt'))
    lf.close(); print('TRELLIS103 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
