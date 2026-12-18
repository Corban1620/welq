"""exp124 Step1: G_test 4096^2 seed123 codec upgrade bake-off (Z0 vs TB_circ/WAVA_free,
L=10/11/12 multi-state-per-thread, fractional 1.5/2.25/2.75 bpw, LUT128/1024)."""
import sys, os, json, time, math, gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0,str(ROOT))
import numpy as np, torch
from welq.codebooks.col256 import (cfg, make_emit, emit_to_half2_u32, emit_half2_to_torch,
    words_to_packed, packed_to_words, words_to_packed_frac, packed_to_words_frac,
    decode_torch_general)
from welq.quant.codec import Col256Codec
EXP=ROOT/'exp_opt/exp_opt124'; RES=EXP/'results'; DEV='cuda:0'
BD='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
def log(rec):
    with open(RES/'step1_gtest124.jsonl','a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,sort_keys=True),flush=True)
def main():
    t00=time.time()
    lp=RES/'step1_gtest124.jsonl'
    if lp.exists(): lp.unlink()
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XRMS=float(Xtiles.square().mean().sqrt()); XMS=XRMS*XRMS
    n_tiles=Xtiles.shape[0]
    sub_idx=torch.arange(0,n_tiles,16,device=DEV); sub=Xtiles[sub_idx].contiguous(); sub_ms=float(sub.square().mean())
    betas=[float(round(x,2)) for x in np.arange(0.85,1.5501,0.05)]
    log(dict(kind='meta',n_weights=4096*4096,n_tiles=n_tiles,seed=123,xrms=XRMS,betas=betas,
             kernel='welq/kernels/viterbi_col256.hip',gpu=torch.cuda.get_device_name(0)))
    cfgset={}
    def add(bpw,L,tb,Kc,n_lut): cfgset[(round(bpw,2),L,tb,Kc,n_lut)]=True
    for bpw in (2.0,2.5,3.0,3.5,4.0):
        L=cfg(bpw)['L']
        add(bpw,L,0,1,1024); add(bpw,L,1,1,1024)
        for kc in (1,8,32): add(bpw,L,2,kc,1024)
    for L in (10,11,12):
        for nl in (128,1024):
            for tb in (0,1,2): add(2.0,L,tb,8 if tb==2 else 1,nl)
    for bpw,L in [(1.5,11),(2.25,10),(2.5,10),(2.75,10),(3.0,9),(3.0,10),(4.0,9)]:
        for tb in (0,1,2): add(bpw,L,tb,8 if tb==2 else 1,1024)
    for L in (11,12):
        for kc in (1,8,32): add(2.0,L,2,kc,1024)
    keys=sorted(cfgset, key=lambda x:(x[0],x[1],x[2],x[3],x[4]))
    print('configs',len(keys),flush=True)
    for ci,(bpw,L,tb,Kc,nl) in enumerate(keys):
        t1=time.time()
        codec=Col256Codec(bpw,L,n_lut=nl,device=DEV,build_dir=BD,tb_mode=tb,Kc=Kc)
        c=codec.c; k0=codec.k0; k1=codec.k1; NW=codec.NW
        sweep={}; best=None
        for beta in betas:
            P,w,st=codec.encode_points_ext(sub/float(beta),tb_mode=tb,Kc=Kc)
            mse=float(((sub-P*float(beta)).square()).mean())
            sq=10*math.log10(sub_ms/max(mse,1e-30)); sweep[str(beta)]=round(sq,4)
            if best is None or mse<best[0]: best=(mse,float(beta))
            del P,w,st
        beta=best[1]
        torch.cuda.synchronize(); te=time.time()
        P,w,st=codec.encode_points_ext(Xtiles/float(beta),tb_mode=tb,Kc=Kc)
        torch.cuda.synchronize(); vit_ms=(time.time()-te)*1000.0
        Pn_all=P.clone()
        P=P*float(beta)
        mse=float(((Xtiles-P).square()).mean())
        sq=10*math.log10(XMS/max(mse,1e-30))
        rms_pct=100*math.sqrt(mse)/XRMS
        mse16=float(((Xtiles[:,:16]-P[:,:16]).square()).mean())
        nchk=min(4096,n_tiles)
        Phip=codec.decode_words(w[:nchk],start_states=st[:nchk] if tb==1 else None,tb_mode=tb)
        Pref=decode_torch_general(w[:nchk],torch.from_numpy(codec.emit).to(DEV),k0,k1,L,128,st[:nchk] if tb==1 else None,tb)
        dec_maxdiff=float((Phip-Pref).abs().max())
        wnp=w[:256].cpu().numpy().astype(np.uint64).reshape(1,256,NW)
        if codec.fractional:
            pk=words_to_packed_frac(wnp,1,256,k0,k1); back=packed_to_words_frac(pk,1,256,k0,k1)
        else:
            pk=words_to_packed(wnp,1,256,codec.k); back=packed_to_words(pk,1,256,codec.k)
        repack_eq=bool(np.array_equal(back,wnp))
        repack_maxdiff=float(np.abs(back.astype(np.int64)-wnp.astype(np.int64)).max())
        Pn=Pn_all[:4096]
        P2,w2,st2=codec.encode_points_ext(Pn,tb_mode=tb,Kc=Kc)
        P2=P2[:4096]; w2=w2[:4096]
        re_words_eq=bool(torch.equal(w[:4096],w2))
        re_pts_max=float((Pn-P2).abs().max())
        bit_error=max(repack_maxdiff,re_pts_max,dec_maxdiff)
        eff_bpw=bpw + (L/256.0 if tb==1 else 0.0)
        rec=dict(kind='gtest124',index=ci,bpw=bpw,L=L,tb_mode=tb,tb_name={0:'Z0',1:'WAVA_free',2:'TB_circ'}[tb],
                 Kc=Kc,n_lut=nl,lut_kb=nl*2/1024.0,k0=k0,k1=k1,NW=NW,tile_bits=int(c['tile_bits']),
                 effective_bpw=round(eff_bpw,6),extra_bits_per_tile=(L if tb==1 else 0),
                 beta_star=beta,sqnr_db=round(sq,4),gap_db=round(6.0206*bpw-sq,4),
                 raw_rms_pct=round(rms_pct,4),first16_mse=round(mse16,6),
                 full_mse=float(mse),viterbi_ms=round(vit_ms,3),
                 bit_error=float(bit_error),repack_words_equal=repack_eq,repack_maxdiff=repack_maxdiff,
                 decode_maxdiff=dec_maxdiff,reencode_words_equal=re_words_eq,reencode_pts_maxdiff=re_pts_max,
                 subset_sweep=sweep,wall_s=round(time.time()-t1,2))
        log(rec)
        assert repack_eq and repack_maxdiff==0.0 and dec_maxdiff==0.0, (bpw,L,tb,Kc,nl,repack_eq,repack_maxdiff,dec_maxdiff)
        assert bit_error==0.0, (bpw,L,tb,Kc,nl,bit_error,re_words_eq,re_pts_max)
        del P,Pn_all,w,st,Phip,Pref,pk,back,P2,w2,st2; gc.collect(); torch.cuda.empty_cache()
    log(dict(kind='done',n_configs=len(keys),wall_s=round(time.time()-t00,1)))
if __name__=='__main__': main()
