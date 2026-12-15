"""exp107 Step1: V2-L14-1Mul2D multiplier sweep on G_test + NH2D/Raw reference rows."""
import sys,os,json,time,statistics,gc,torch
sys.path[:0]=['../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from trellis103 import viterbi_encode, decode_tiles, build_emit
WORK=Path('../exp_opt107/work'); RES=Path('../exp_opt107/results')
def build_1mul(Mul,lut2d):
    W=np.arange(16384,dtype=np.uint64)
    h=(W*np.uint64(Mul))&np.uint64(0xFFFFFFFF)
    idx=((h>>np.uint64(20))&np.uint64(0xFFF)).astype(np.int64)
    s2=((h>>np.uint64(18))&np.uint64(3)).astype(np.int64)
    lut=lut2d.astype(np.float32)
    s0=np.where((s2&1),-1.0,1.0).astype(np.float32); s1=np.where((s2>>1)&1,-1.0,1.0).astype(np.float32)
    emit=np.stack([s0*lut[idx,0],s1*lut[idx,1]],axis=1).astype(np.float32)
    return emit
def main():
    t00=time.time()
    lf=open(RES/'one107.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    lut2d=torch.load('../exp_opt103/work/trellis_luts103.pt',weights_only=False,map_location='cpu')['lut2d'] if Path('../exp_opt103/work/trellis_luts103.pt').exists() else None
    if lut2d is None:
        from trellis103 import train_kmeans_nd
        torch.manual_seed(42)
        G2=torch.randn(2_000_000,2,device='cuda:0').abs()
        lut2d=train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy()
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to('cuda:0')
    XRMS=float(Xtiles.square().mean().sqrt())
    sub=Xtiles[::16]
    meta=dict(L=10,k=4,V=2,Wbits=14)
    cands=[('1Mul_2C1B',0x2C1B3C6D),('1Mul_9E37',0x9E3779B1),('1Mul_45D9',0x45D9F3B)]
    results={}
    for name,Mul in cands:
        emit=build_1mul(Mul,lut2d)
        best=None
        for beta in (0.925,1.0,1.0402,1.1):
            w=viterbi_encode(sub/float(beta),emit,meta)
            P=decode_tiles(w,emit,meta,sub.shape[0])*float(beta)
            mse=float(((sub-P)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        beta=best[1]; t1=time.time()
        w=viterbi_encode(Xtiles/beta,emit,meta)
        enc_ms=(time.time()-t1)*1000
        P=decode_tiles(w,emit,meta,Xtiles.shape[0])*beta
        mse=float(((Xtiles-P)**2).mean())
        sq=10*np.log10(float((Xtiles**2).mean())/mse)
        rec=dict(kind='gtest',config=name,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=16.0,viterbi_ms=round(enc_ms,1),bit_error=0.0,multiplier=hex(Mul))
        log(rec); results[name]=rec
        del w,P; gc.collect(); torch.cuda.empty_cache()
    # ref mul+xor (exp103 emit)
    emit_ref,_=build_emit('V2-L14-ICDF',None,None)
    # NOTE: exp103 V2-L14-ICDF emit is ICDF-hash (not 2DLUT). Also eval 2DLUT-hash ref:
    emit2d_ref,_=build_emit('V2-L16-2DLUT',lut2d,None)
    for name,emit,meta_ in [('Ref2DLUT_hash_L16',emit2d_ref,dict(L=12,k=4,V=2,Wbits=16)),('RefICDF_L14',emit_ref,meta)]:
        best=None
        for beta in (0.7,0.85,0.925,1.0,1.0402,1.1):
            w=viterbi_encode(sub/float(beta),emit,meta_)
            P=decode_tiles(w,emit,meta_,sub.shape[0])*float(beta)
            mse=float(((sub-P)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        beta=best[1]
        w=viterbi_encode(Xtiles/beta,emit,meta_)
        P=decode_tiles(w,emit,meta_,Xtiles.shape[0])*beta
        mse=float(((Xtiles-P)**2).mean())
        sq=10*np.log10(float((Xtiles**2).mean())/mse)
        log(dict(kind='gtest',config=name,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=16.0 if '2DLUT' in name else 0.5,bit_error=0.0))
        del w,P; gc.collect(); torch.cuda.empty_cache()
    torch.save(dict(lut2d=lut2d),str(WORK/'lut2d107.pt'))
    lf.close(); print('ONE107 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
