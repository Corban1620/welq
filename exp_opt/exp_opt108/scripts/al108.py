"""exp108 Step1: ALU Irwin-Hall + V4-L14/L15-Hash4D G_test evals (torch Viterbi)."""
import sys,os,json,time,statistics,gc,torch
sys.path[:0]=['../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from trellis103 import viterbi_encode, decode_tiles, build_emit
WORK=Path('../exp_opt108/work'); RES=Path('../exp_opt108/results')
def hash_w(W):
    h=(W.astype(np.uint64)*np.uint64(0x2C1B3C6D))&np.uint64(0xFFFFFFFF)
    h=h^(h>>np.uint64(16))
    return h
def emit_alu(nslice):
    # n=4: 4-bit slices from each 16-bit half; n=3: 5-bit slices (3 slices per half? use low 15 bits: 3x5bit)
    W=np.arange(16384,dtype=np.uint64)
    h=hash_w(W)
    outs=[]
    for half in (h&0xFFFF, (h>>16)&0xFFFF):
        u=half.astype(np.uint64)
        if nslice==4:
            t=(u&0x0F0F)+((u>>4)&0x0F0F)
            z=((t&0xFF).astype(np.int64)+((t>>8)&0xFF).astype(np.int64))-30
        else:
            t=(u&0x421)|((u>>5)&0x421)|((u>>10)&0x421)
            z=((t&0x1F).astype(np.int64)+(((t>>5)&0x1F)).astype(np.int64)+(((t>>10)&0x1F)).astype(np.int64))-15
        outs.append(z.astype(np.float32))
    scale=1.0/np.sqrt(nslice*255/12.0) if nslice==4 else 1.0/np.sqrt(3*31/12.0)
    return np.stack(outs,axis=1).astype(np.float32)*np.float32(scale)
def emit_hash4d(L,lut4d):
    Wbits=L+8; W=np.arange(1<<Wbits,dtype=np.uint64)
    h=hash_w(W)
    idx=((h>>21)&0x7FF).astype(np.int64); sg=((h>>17)&15).astype(np.int64)
    lut=lut4d.astype(np.float32)
    sgn=np.where(((sg[:,None]>>np.arange(4)[None,:])&1)==1,-1.0,1.0).astype(np.float32)
    return (sgn*lut[idx]).astype(np.float32)
def main():
    t00=time.time()
    lf=open(RES/'alu108.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to('cuda:0')
    XRMS=float(Xtiles.square().mean().sqrt())
    sub=Xtiles[::16]
    lut4d=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d']
    jobs=[]
    jobs.append(('V2-L14-ALU-n4',emit_alu(4),dict(L=10,k=4,V=2,Wbits=14),0.0))
    jobs.append(('V2-L14-ALU-n3',emit_alu(3),dict(L=10,k=4,V=2,Wbits=14),0.0))
    jobs.append(('V4-L14-Hash4D',emit_hash4d(6,lut4d),dict(L=6,k=8,V=4,Wbits=14),16.0))
    jobs.append(('V4-L15-Hash4D',emit_hash4d(7,lut4d),dict(L=7,k=8,V=4,Wbits=15),16.0))
    # control 2DLUTH L10 (mul+xor, lut2d from exp106 work)
    lut2d=torch.load('../exp_opt106/work/nh_luts106.pt',weights_only=False,map_location='cpu')['lut2d']
    emitC,_=build_emit('V2-L14-ICDF',None,None)
    # build 2DLUTH emit L10 manually:
    W=np.arange(16384,dtype=np.uint64); h=hash_w(W)
    idx=((h>>np.uint64(20))&np.uint64(0xFFF)).astype(np.int64); sg=((h>>np.uint64(18))&np.uint64(3)).astype(np.int64)
    lut=lut2d.astype(np.float32)
    s0=np.where((sg&1),-1.0,1.0).astype(np.float32); s1=np.where((sg>>1)&1,-1.0,1.0).astype(np.float32)
    emitC=np.stack([s0*lut[idx,0],s1*lut[idx,1]],axis=1).astype(np.float32)
    jobs.append(('V2-L14-2DLUTH',emitC,dict(L=10,k=4,V=2,Wbits=14),16.0))
    for name,emit,meta,lutkb in jobs:
        best=None
        for beta in (0.8,0.925,1.0,1.1,1.25):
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
        log(dict(kind='gtest',config=name,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(beta,4),lut_kb=lutkb,viterbi_ms=round(enc_ms,1),bit_error=0.0))
        del w,P; gc.collect(); torch.cuda.empty_cache()
    torch.save(dict(lut2d=lut2d),str(WORK/'lut2d108.pt'))
    lf.close(); print('ALU108 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
