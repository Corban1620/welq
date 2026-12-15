"""exp110 Step1: G_test bake-off (4096x4096 seed123) with native gfx1201 HIP-Viterbi (beta sweep 0.65..1.15 step 0.05)."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load
from trellis103 import decode_tiles as torch_decode_tiles
from codebooks110 import build_luts, make_emit, emit_transposed_v2, emit_transposed_v4_L16
from gtest109 import to_par, from_par
WORK=Path('../exp_opt110/work'); RES=Path('../exp_opt110/results'); DEV='cuda:0'
VARIANTS=[('V2-L14-ICDF',0,(0.65,1.15)),('V2-L14-2DLUT-KM',0,(0.65,1.15)),('V2-L15-2DLUT-KM',1,(0.65,1.15)),('V2-L16-2DLUT-KM',1,(0.65,1.15)),('V4-L16-KMeans4D',2,(0.65,1.15)),('V4-L16-ICDF4',2,(0.65,1.15))]
def main():
    t00=time.time()
    lf=open(RES/'gtest110.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    luts=build_luts()
    log(dict(kind='luts',lut2d_km_kb=round(luts['lut2d_km'].nbytes/1024,1),lut4d_km_kb=round(luts['lut4d_km'].nbytes/1024,1),icdf_kb=round(luts['icdf_mag'].nbytes/1024,2)))
    shutil.rmtree(str(WORK/'extbuildenc110'),ignore_errors=True)
    ext=load(name='enc110ext',sources=[str(Path('scripts/enc110.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuildenc110'),verbose=False)
    print('enc110 loaded %.0fs'%(time.time()-t00),flush=True)
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XRMS=float(Xtiles.square().mean().sqrt())
    sub=Xtiles[::16].contiguous()
    betas=np.round(np.arange(0.65,1.1501,0.05),2)
    for variant,kind,br in VARIANTS:
        emit_np,meta,lut=make_emit(variant)
        emit_t=torch.from_numpy(np.ascontiguousarray(emit_np)).to(DEV)
        varmap={'V2-L14-ICDF':4,'V2-L14-2DLUT-KM':4,'V2-L15-2DLUT-KM':11,'V2-L16-2DLUT-KM':8,'V4-L16-KMeans4D':21,'V4-L16-ICDF4':21}
        var=varmap[variant]
        T2=None; T4=None
        if kind==0:
            T2=None  # use legacy var4 kernel
        elif kind==1:
            T2np=emit_transposed_v2(emit_np,meta['L'])
            T2=torch.from_numpy(T2np.copy()).to(DEV)
        else:
            T4np=emit_transposed_v4_L16(emit_np)
            T4u64=np.ascontiguousarray(T4np).view(np.uint64).reshape(256,256)
            T4=torch.from_numpy(T4u64.copy()).to(DEV)
        def enc(X,weights=None):
            B=X.shape[0]; words=torch.empty((B,8),dtype=torch.int64,device=DEV)
            Wt_=weights if weights is not None else torch.empty(0,dtype=torch.float32,device=DEV)
            if variant=='V2-L14-ICDF' or variant=='V2-L14-2DLUT-KM':
                ext.launch_viterbi(X.contiguous(),emit_t,Wt_,words,4)
            elif variant=='V2-L15-2DLUT-KM':
                ext.launch_viterbi_v2_hi(X.contiguous(),T2,Wt_,words,11)
            elif variant=='V2-L16-2DLUT-KM':
                ext.launch_viterbi_v2_hi(X.contiguous(),T2,Wt_,words,12)
            else:
                ext.launch_viterbi_v4_L16(X.contiguous(),T4,Wt_,words)
            return words
        def dec(words):
            P=torch.empty((words.shape[0],256),dtype=torch.float32,device=DEV)
            if variant=='V2-L14-ICDF' or variant=='V2-L14-2DLUT-KM': ext.launch_decode_tiles(words,emit_t,P,4)
            elif variant=='V2-L15-2DLUT-KM': ext.launch_decode_tiles(words,emit_t,P,11)
            elif variant=='V2-L16-2DLUT-KM': ext.launch_decode_tiles(words,emit_t,P,8)
            else: ext.launch_decode_tiles(words,emit_t,P,21)
            return P
        # encoder vs decode_tiles torch consistency on 64 tiles
        wchk=enc(sub[:64]/1.0)
        Pk=dec(wchk)
        Pt=torch_decode_tiles(wchk,emit_np,meta,64).to(DEV)
        conv=float((Pk-Pt).abs().max())
        # beta sweep on subset
        best=None; sweep={}
        for beta in betas:
            w=enc(sub/float(beta))
            P=dec(w)
            mse=float(((sub-P*float(beta))**2).mean())
            sweep[float(beta)]=round(float(10*np.log10(float((sub**2).mean()/max(mse,1e-30)))),3)
            if best is None or mse<best[0]: best=(mse,float(beta))
            del w,P
        beta=best[1]
        torch.cuda.synchronize(); t1=time.time()
        w=enc(Xtiles/float(beta))
        torch.cuda.synchronize(); enc_ms=(time.time()-t1)*1000
        P=dec(w)*float(beta)
        mse=float(((Xtiles-P)**2).mean())
        sq=10*np.log10(float((Xtiles**2).mean())/mse)
        w2=enc(P/float(beta))
        P2=dec(w2)*float(beta)
        re_words_eq=bool((w==w2).all()); re_pts_max=float((P-P2).abs().max())
        wnp=w[:256].cpu().numpy().astype(np.uint64)
        par=to_par(wnp,1,256); back=from_par(par,1,256)
        pack_err=int(np.abs(back.astype(np.int64)-wnp.astype(np.int64)).max())
        bit_error=max(float(re_pts_max),float(pack_err))
        log(dict(kind='gtest110',config=variant,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=meta['lut_kb'],
                 viterbi_ms=round(enc_ms,1),reencode_words_equal=re_words_eq,reencode_pts_maxdiff=re_pts_max,bit_error=bit_error,
                 decode_conv_maxdiff=conv,subset_sweep=sweep))
        del w,w2,P,P2; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('GTEST110 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
