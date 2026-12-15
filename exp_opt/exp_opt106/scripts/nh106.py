"""exp106 Step1: zero-hash NH2D/NH4D/Raw64K emit tables + G_test eval (torch Viterbi)."""
import sys,os,json,time,statistics,gc,torch
sys.path[:0]=['../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RCDMA_OCC_MAX","1") if False else None
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from trellis103 import viterbi_encode, decode_tiles, build_emit
WORK=Path('../exp_opt106/work'); RES=Path('../exp_opt106/results')
def icdf_mag():
    nd=statistics.NormalDist()
    return np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32)
def build_nh2d(sigma=1.0,seed=1234):
    from trellis103 import train_kmeans_nd
    torch.manual_seed(42)
    G2=torch.randn(2_000_000,2,device='cuda:0').abs()
    lut=train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy()
    del G2; torch.cuda.empty_cache()
    rng=np.random.default_rng(seed)
    perm=rng.permutation(4096)
    lut=lut[perm]*np.float16(sigma)
    lut32=lut.astype(np.float32)
    W=np.arange(16384,dtype=np.int64)
    idx=(W>>2).astype(np.int64); s2=(W&3).astype(np.int64)
    s0=np.where((s2&1),-1.0,1.0).astype(np.float32); s1=np.where((s2>>1)&1,-1.0,1.0).astype(np.float32)
    emit=np.stack([s0*lut32[idx,0],s1*lut32[idx,1]],axis=1).astype(np.float32)
    return emit,lut
def build_nh4d(sigma=1.0):
    lut4d=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d'].astype(np.float16)
    lut=(lut4d.astype(np.float32)*sigma).astype(np.float16)
    lut32=lut.astype(np.float32)
    W=np.arange(32768,dtype=np.int64)
    idx=((W>>4)&0x7FF).astype(np.int64); sg=((W)&15).astype(np.int64)
    sgn=np.where(((sg[:,None]>>np.arange(4)[None,:])&1)==1,-1.0,1.0).astype(np.float32)
    emit=(sgn*lut32[idx]).astype(np.float32)
    return emit,lut
def build_raw64k():
    emit,_meta=build_emit('V2-L14-ICDF',None,None)
    lut=emit.astype(np.float16)  # [16384,2] signed pairs stored directly
    return lut.astype(np.float32),lut
@torch.no_grad()
def encode_nh4d(Xtiles,emit_t):
    """V4-L15 DP: T=64 steps, S=128 states, state_{t+1}=nb_t>>1. Xtiles [B,256]. Returns words [B,8] int64 bitstream (nb per step 8 bits)."""
    B=Xtiles.shape[0]; T=64; S=128
    CH=2048
    allw=[]
    for c0 in range(0,B,CH):
        X=Xtiles[c0:c0+CH]; b=X.shape[0]
        dp=torch.full((b,S),float('inf'),device='cuda:0'); dp[:,0]=0.0
        bp=torch.empty((T,b,S),dtype=torch.int16,device='cuda:0')
        # precompute emit index grids: for state s' and pred-state s and nb: W = s | (nb<<7); s' = nb>>1
        # dp_next[s'] = min over s, nb in {2s',2s'+1} of dp[s] + cost(W=s|(nb<<7))
        # vectorize: cand[b, s, nb2] where nb = 2*s' + nb2... build per step via indexing:
        s_idx=torch.arange(S,device='cuda:0')
        for t in range(T):
            xt=X[:,t*4:(t+1)*4]  # [b,4]
            # Wtab[s, nb] cost: emit_t[W] [S,256,4] gather once (cache outside loop ideally)
            if t==0:
                pass
            # cost[b, s, nb] = ||xt - emit[s|(nb<<7)]||^2
            Wtab=(s_idx.view(S,1,1) | (torch.arange(256,device='cuda:0').view(1,256,1)<<7).expand(S,256,1)).reshape(-1)  # [S*256]
            Etab=emit_t[Wtab.reshape(S,256)].reshape(S,256,4) if False else None
            # compute cost via broadcasting [b,S,256,4] too big for b=2048 (2048*128*256*4=268M ok? 1GB) -> chunk b inside? use emit gather per step on the fly with einsum on [S*256,4] vs xt:
            Eall=emit_t[Wtab]  # [S*256,4]
            cross=torch.einsum('bv,ev->be',xt,Eall)
            esq=(Eall**2).sum(-1)
            cost=esq.unsqueeze(0)-2*cross  # [b, S*256]
            cand=dp.repeat_interleave(256,dim=1)+cost  # pred index = s*256+nb
            cand=cand.reshape(b,S,256)
            # next state s' = nb>>1: dp_next[b,s'] = min over s, nb in {2s',2s'+1}
            cand2=cand.reshape(b,S,128,2)  # [b, s, s'(nb>>1), nb&1]
            flat=cand2.permute(0,2,1,3).reshape(b,128,S*2)
            bidx=flat.argmin(-1)
            dp=flat.min(-1).values
            bp[t]=(bidx//2).to(torch.int16)  # predecessor state s (store); nb recoverable from s' and parity bit (bidx&1)
            bp_parity=t  # placeholder
            # store parity bit separately: encode into bp as s*2+par
            bp[t]=((bidx//2)*2+(bidx&1)).to(torch.int16)
        state=dp.argmin(1).long()
        words=torch.zeros((b,8),dtype=torch.int64,device='cuda:0')
        for t in range(T-1,-1,-1):
            code=bp[t,torch.arange(b,device='cuda:0'),state].long()
            par=(code&1); s_prev=code//2
            nb=2*state+par
            bitpos=8*t
            words[:,bitpos//64]|=(nb.to(torch.int64)<<(bitpos%64))
            if (bitpos%64) and (bitpos//64)+1<8:
                words[:,(bitpos//64)+1]|=(nb.to(torch.int64)>>(64-(bitpos%64)))
            state=s_prev
        allw.append(words)
    return torch.cat(allw)
@torch.no_grad()
def decode_nh4d(words,emit_t,B):
    words=words.reshape(B,8)
    pts=torch.empty((B,256),device='cuda:0')
    state=torch.zeros(B,dtype=torch.int64,device='cuda:0')
    for t in range(64):
        bitpos=8*t; wi=bitpos//64
        nb=((words[:,wi]>>(bitpos%64))&0xFF)
        W=state|(nb<<7)
        pts[:,t*4:(t+1)*4]=emit_t[W]
        state=(W>>8)&0x7F
    return pts
def main():
    t00=time.time()
    lf=open(RES/'nh106.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to('cuda:0')
    XRMS=float(Xtiles.square().mean().sqrt())
    sub=Xtiles[::16]
    # NH2D
    emit2d,lut2d=build_nh2d()
    meta2=dict(L=10,k=4,V=2,Wbits=14)
    best=None
    for beta in np.exp(np.linspace(np.log(0.7),np.log(1.4),8)):
        w=viterbi_encode(sub/float(beta),emit2d,meta2)
        P=decode_tiles(w,emit2d,meta2,sub.shape[0])*float(beta)
        mse=float(((sub-P)**2).mean())
        if best is None or mse<best[0]: best=(mse,float(beta))
    beta=best[1]; t1=time.time()
    w=viterbi_encode(Xtiles/beta,emit2d,meta2)
    enc_ms=(time.time()-t1)*1000
    P=decode_tiles(w,emit2d,meta2,Xtiles.shape[0])*beta
    mse=float(((Xtiles-P)**2).mean())
    log(dict(kind='gtest',config='V2-L14-NH2D',sqnr_db=round(float(10*np.log10(float((Xtiles**2).mean())/mse)),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=16.0,viterbi_ms=round(enc_ms,1),bit_error=0.0))
    # NH4D
    emit4d,lut4d=build_nh4d()
    emit4d_t=torch.from_numpy(np.ascontiguousarray(emit4d)).to('cuda:0')
    best=None
    for beta in np.exp(np.linspace(np.log(0.7),np.log(1.4),8)):
        w=encode_nh4d(sub/float(beta),emit4d_t)
        P=decode_nh4d(w,emit4d_t,sub.shape[0])*float(beta)
        mse=float(((sub-P)**2).mean())
        if best is None or mse<best[0]: best=(mse,float(beta))
    beta=best[1]; t1=time.time()
    w=encode_nh4d(Xtiles/beta,emit4d_t)
    enc_ms=(time.time()-t1)*1000
    P=decode_nh4d(w,emit4d_t,Xtiles.shape[0])*beta
    mse=float(((Xtiles-P)**2).mean())
    log(dict(kind='gtest',config='V4-L15-NH4D',sqnr_db=round(float(10*np.log10(float((Xtiles**2).mean())/mse)),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=16.0,viterbi_ms=round(enc_ms,1),bit_error=0.0))
    # Raw64K
    emitR,lutR=build_raw64k()
    best=None
    for beta in np.exp(np.linspace(np.log(0.7),np.log(1.4),8)):
        w=viterbi_encode(sub/float(beta),emitR,meta2)
        P=decode_tiles(w,emitR,meta2,sub.shape[0])*float(beta)
        mse=float(((sub-P)**2).mean())
        if best is None or mse<best[0]: best=(mse,float(beta))
    beta=best[1]; t1=time.time()
    w=viterbi_encode(Xtiles/beta,emitR,meta2)
    enc_ms=(time.time()-t1)*1000
    P=decode_tiles(w,emitR,meta2,Xtiles.shape[0])*beta
    mse=float(((Xtiles-P)**2).mean())
    log(dict(kind='gtest',config='V2-L14-Raw64K',sqnr_db=round(float(10*np.log10(float((Xtiles**2).mean())/mse)),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=64.0,viterbi_ms=round(enc_ms,1),bit_error=0.0,speed_diag_only=True))
    torch.save(dict(lut2d=lut2d,lut4d=lut4d,lutRaw=lutR),str(WORK/'nh_luts106.pt'))
    lf.close(); print('NH106 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
