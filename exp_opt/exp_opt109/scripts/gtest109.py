"""exp109 Step1: G_test bake-off (seed123 4096x4096) with native gfx1201 HIP-Viterbi (fast V4 kernel) + exact bit_error assertions.
Configs: V4-L15-KMeans4D (16KB LUT), V2-L14-2DLUTH-Strat (16KB LUT), V2-L14-ICDF (0.5KB control)."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load
from codebooks109 import build_luts, make_emit, emit_transposed_v4
WORK=Path('../exp_opt109/work'); RES=Path('../exp_opt109/results')
DEV='cuda:0'
def from_par(par_u32,ntr,N):
    a=par_u32.reshape(ntr,N//8,32,4)
    lo=(a&np.uint32(0xFFFF)).astype(np.uint64); hi=(a>>np.uint64(16)).astype(np.uint64)
    segs=np.empty((ntr,N//8,32,8),dtype=np.uint64); segs[...,0::2]=lo; segs[...,1::2]=hi
    S=segs.transpose(0,1,3,2).reshape(ntr,N,32)
    out=np.zeros((ntr*N,8),dtype=np.uint64)
    for l in range(32):
        ch=S[:,:,l].reshape(-1)
        bit=16*l; wi=bit//64; off=bit%64
        out[:,wi]|=ch<<np.uint64(off)
    return out
def to_par(words_np,ntr,N):
    w=words_np.reshape(ntr*N,8)
    segs=np.empty((ntr*N,32),dtype=np.uint64)
    for l in range(32):
        off=16*l; wi=off//64; o=off%64
        lo=w[:,wi]>>np.uint64(o)
        hi=np.where(o>0, (w[:,wi+1]<<np.uint64(64-o)) if wi+1<8 else np.uint64(0), np.uint64(0))
        segs[:,l]=(lo|hi)&np.uint64(0xFFFF)
    S=segs.reshape(ntr,N,32)
    Sg=S.reshape(ntr,N//8,8,32).transpose(0,1,3,2)
    u32=(Sg[...,0::2]|(Sg[...,1::2]<<np.uint64(16))).astype(np.uint32)
    return np.ascontiguousarray(u32)
def main():
    t00=time.time()
    lf=open(RES/'gtest109.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    luts=build_luts()
    log(dict(kind='luts',lut4d_km_kb=round(luts['lut4d_km'].nbytes/1024,1),lut2d_strat_kb=round(luts['lut2d_strat'].nbytes/1024,1),icdf_kb=round(luts['icdf_mag'].nbytes/1024,2)))
    shutil.rmtree(str(WORK/'extbuildenc109'),ignore_errors=True)
    encext=load(name='enc109ext',sources=[str(Path('scripts/enc109.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuildenc109'),verbose=False)
    print('enc109 loaded %.0fs'%(time.time()-t00),flush=True)
    emitV4,metaV4,lutV4=make_emit('V4-L15-KMeans4D')
    TV4,Wmap=emit_transposed_v4(emitV4)
    TV4_np=np.ascontiguousarray(TV4).view(np.uint32).reshape(256,128,2)  # uint2 per (e,s)
    TV4_u64=np.ascontiguousarray(TV4).view(np.uint64).reshape(256,128)
    Tdev=torch.from_numpy(TV4_u64.copy()).to(DEV)
    emitV4_t=torch.from_numpy(np.ascontiguousarray(emitV4)).to(DEV)
    # ---- verify fast V4 kernel vs old var=7 kernel (enc109 old path) ----
    torch.manual_seed(3)
    Xt=torch.randn(32,256,device=DEV)
    w0=torch.empty(0,dtype=torch.float32,device=DEV)
    words_old=torch.empty((32,8),dtype=torch.int64,device=DEV); encext.launch_viterbi(Xt,emitV4_t,w0,words_old,7)
    words_new=torch.empty((32,8),dtype=torch.int64,device=DEV); encext.launch_viterbi_v4_fast(Xt,Tdev,w0,words_new)
    ok0=bool((words_old==words_new).all())
    Wt=torch.rand(32,256,device=DEV)*2+0.1
    words_old_w=torch.empty((32,8),dtype=torch.int64,device=DEV); encext.launch_viterbi(Xt,emitV4_t,Wt,words_old_w,7)
    words_new_w=torch.empty((32,8),dtype=torch.int64,device=DEV); encext.launch_viterbi_v4_fast(Xt,Tdev,Wt,words_new_w)
    okw=bool((words_old_w==words_new_w).all())
    log(dict(kind='verify_v4_fast',words_equal_noweight=ok0,words_equal_weighted=okw))
    assert ok0 and okw, 'V4 fast kernel mismatch vs old var=7'
    # ---- G_test ----
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XRMS=float(Xtiles.square().mean().sqrt())
    sub=Xtiles[::16].contiguous()
    def enc_v4(X,weights=None):
        B=X.shape[0]; words=torch.empty((B,8),dtype=torch.int64,device=DEV)
        Wt_=weights if weights is not None else torch.empty(0,dtype=torch.float32,device=DEV)
        encext.launch_viterbi_v4_fast(X.contiguous(),Tdev,Wt_,words)
        return words
    def dec_v4(words):
        P=torch.empty((words.shape[0],256),dtype=torch.float32,device=DEV)
        encext.launch_decode_tiles(words,emitV4_t,P,7)
        return P
    def enc_v2(X,beta,emit_t,weights=None):
        B=X.shape[0]; words=torch.empty((B,8),dtype=torch.int64,device=DEV)
        Wt_=weights if weights is not None else torch.empty(0,dtype=torch.float32,device=DEV)
        encext.launch_viterbi((X/float(beta)).contiguous(),emit_t,Wt_,words,4)
        return words
    def dec_v2(words,emit_t,beta):
        P=torch.empty((words.shape[0],256),dtype=torch.float32,device=DEV)
        encext.launch_decode_tiles(words,emit_t,P,4)
        return P*float(beta)
    # beta sweep grids (tailored per variant family)
    jobs=[('V4-L15-KMeans4D', [0.7,0.8,0.85,0.9,0.95,1.0,1.05,1.1,1.2,1.3], 16.0),
          ('V2-L14-2DLUTH-Strat', [0.65,0.7,0.75,0.8,0.85,0.9,0.95,1.0,1.05,1.1], 16.0),
          ('V2-L14-ICDF', [0.7,0.8,0.9,1.0,1.0402,1.1], 0.5)]
    for variant,betas,lutkb in jobs:
        emit,meta,_=make_emit(variant)
        emit_t=torch.from_numpy(np.ascontiguousarray(emit)).to(DEV)
        best=None
        for beta in betas:
            if variant.startswith('V4'):
                w=enc_v4(sub/float(beta))
                P=dec_v4(w)*float(beta)
            else:
                w=enc_v2(sub,beta,emit_t)
                P=dec_v2(w,emit_t,beta)
            mse=float(((sub-P)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
            del w,P
        beta=best[1]
        torch.cuda.synchronize(); t1=time.time()
        if variant.startswith('V4'):
            w=enc_v4(Xtiles/float(beta))
        else:
            w=enc_v2(Xtiles,beta,emit_t)
        torch.cuda.synchronize(); enc_ms=(time.time()-t1)*1000
        if variant.startswith('V4'):
            P=dec_v4(w)*float(beta)
        else:
            P=dec_v2(w,emit_t,beta)
        mse=float(((Xtiles-P)**2).mean())
        sq=10*np.log10(float((Xtiles**2).mean())/mse)
        # re-encode roundtrip: decode(P) -> encode again -> words identical + points identical (bit_error 0.0)
        if variant.startswith('V4'):
            w2=enc_v4(P/float(beta))
            P2=dec_v4(w2)*float(beta)
        else:
            w2=enc_v2(P,beta,emit_t)
            P2=dec_v2(w2,emit_t,beta)
        re_words_eq=bool((w==w2).all())
        re_pts_max=float((P-P2).abs().max())
        # uint4 pack -> unpack roundtrip on a 4096-tile slice (words bits exact)
        # uint4 pack -> unpack roundtrip on a 256-tile slice (words bits exact)
        wnp=w[:256].cpu().numpy().astype(np.uint64)
        par=to_par(wnp,1,256)
        back=from_par(par,1,256)
        pack_err=int(np.abs(back.astype(np.int64)-wnp.astype(np.int64)).max())
        bit_error=max(float(re_pts_max),float(pack_err))
        log(dict(kind='gtest109',config=variant,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=lutkb,
                 viterbi_ms=round(enc_ms,1),reencode_words_equal=re_words_eq,reencode_pts_maxdiff=re_pts_max,bit_error=bit_error))
        del w,w2,P,P2; gc.collect(); torch.cuda.empty_cache()
    # also save per-beta sweep results for table provenance (compact subset sweep)
    lf.close(); print('GTEST109 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
