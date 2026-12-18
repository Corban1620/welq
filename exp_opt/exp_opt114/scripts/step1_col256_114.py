"""exp114 Step1: V2-Col256 multi-BPW standard-ICDF codebook/LUT bake-off on G_test 4096^2 seed123.

Runs native templated HIP Viterbi for all 5 bitrates (k=4..8), tests alternative L
for 2.5/3.0 bpw, compares scalar ICDF LUT sizes 128/512/1024 entries and locks the
smallest LUT within <=0.01 dB of the 1024-entry LUT across all bitrates.
"""
import sys,os,json,time,gc,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:512')
import numpy as np, torch
from torch.utils.cpp_extension import load
from welq.codebooks.col256 import (BPWS,CFGS,LUT_CHOICES,cfg,make_emit,emit_to_half2_u32,
    emit_half2_to_torch,decode_torch,decode_np,words_to_packed,packed_to_words)
EXP=ROOT/'exp_opt/exp_opt114'; WORK=EXP/'work'; RES=EXP/'results'; DEV='cuda:0'
TARGETS={2.0:11.46,2.5:14.30,3.0:17.20,3.5:20.10,4.0:23.00}

def get_ext():
    bd=WORK/'extbuild_viterbi'; bd.mkdir(parents=True,exist_ok=True)
    return load(name='viterbi_col256',sources=[str(ROOT/'welq/kernels/viterbi_col256.hip')],
        extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(bd),verbose=False)

def main():
    t00=time.time(); lf=open(RES/'step1_114.jsonl','w')
    def log(rec):
        lf.write(json.dumps(rec,sort_keys=True)+'\n'); lf.flush(); print(rec,flush=True)
    ext=get_ext(); print('ext loaded %.1fs'%(time.time()-t00),flush=True)
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XRMS=float(Xtiles.square().mean().sqrt()); XMS=XRMS*XRMS
    n_tiles=Xtiles.shape[0]
    sub_idx=torch.arange(0,n_tiles,16,device=DEV)
    sub=Xtiles[sub_idx].contiguous(); sub_ms=float(sub.square().mean())
    betas=[float(round(x,2)) for x in np.arange(0.85,1.5501,0.05)]
    log(dict(kind='meta',n_weights=4096*4096,n_tiles=n_tiles,seed=123,gaussian_std=float(XRMS),
             sub_tiles=int(sub.shape[0]),betas=betas,targets=TARGETS,
             kernel='welq/kernels/viterbi_col256.hip',gpu=torch.cuda.get_device_name(0)))
    results=[]
    def run_config(bpw,L,n_lut,is_alt=False):
        c=cfg(bpw,L); k=c['k']
        emit,lut=make_emit(k,L,n_lut); emit_u32=emit_to_half2_u32(emit); em_t=emit_half2_to_torch(emit_u32,DEV)
        empty=torch.empty(0,dtype=torch.float32,device=DEV)
        def enc(X):
            B=X.shape[0]; words=torch.empty((B,2*k),dtype=torch.int64,device=DEV)
            ext.launch_viterbi_multi(X.contiguous(),em_t,empty,words,k,L,1)
            return words
        def dec(words):
            B=words.shape[0]; P=torch.empty((B,256),dtype=torch.float32,device=DEV)
            ext.launch_decode_multi(words,em_t,P,k,L); return P
        # beta sweep on 1/16 uniform tile subset
        sweep={}; best=None
        for beta in betas:
            w=enc(sub/float(beta)); P=dec(w)
            mse=float(((sub-P*float(beta))**2).mean())
            sq=10*math.log10(sub_ms/max(mse,1e-30)); sweep[str(beta)]=round(sq,4)
            if best is None or mse<best[0]: best=(mse,float(beta))
            del w,P
        beta=best[1]
        # full G_test encode timing (single timed launch after warm sync) + quality
        torch.cuda.synchronize(); t1=time.time()
        w=enc(Xtiles/float(beta)); torch.cuda.synchronize(); viterbi_ms=(time.time()-t1)*1000.0
        Pn=dec(w)
        P=Pn*float(beta)
        mse=float(((Xtiles-P)**2).mean()); sq=10*math.log10(XMS/max(mse,1e-30))
        raw_rms_pct=100*math.sqrt(mse)/XRMS
        # decode parity vs torch decoder
        nchk=min(4096,n_tiles)
        Phip=dec(w[:nchk]); Ptor=decode_torch(w[:nchk],emit,k,L)
        dec_maxdiff=float((Phip-Ptor).abs().max())
        # re-encode decoded normalized codepoints -> words/points must be identical
        w2=enc(Pn); Pn2=dec(w2); P2=Pn2*float(beta)
        re_words_eq=bool(torch.equal(w,w2)); re_pts_max=max(float((Pn-Pn2).abs().max()),float((P-P2).abs().max()))
        # lane pack/unpack repack test on 256 tiles (1 row block x 256 cols)
        wnp=w[:256].cpu().numpy().astype(np.uint64).reshape(1,256,2*k)
        par=words_to_packed(wnp,1,256,k); back=packed_to_words(par,1,256,k)
        repack_eq=bool((back==wnp).all())
        # bit error aggregate
        bit_error=max(re_pts_max,float(np.abs(back.astype(np.int64)-wnp.astype(np.int64)).max()))
        rec=dict(kind='config',bpw=bpw,k=k,L=L,n_lut=n_lut,lut_kb=n_lut*2/1024.0,is_alt_L=bool(is_alt),
            beta_star=beta,sqnr_db=round(sq,4),gap_db=round(6.0206*bpw-sq,4),target_db=TARGETS[bpw],
            target_pass=bool(sq>=TARGETS[bpw]),raw_rms_pct=round(raw_rms_pct,4),
            viterbi_ms=round(viterbi_ms,2),bit_error=bit_error,reencode_words_equal=re_words_eq,
            reencode_pts_max=re_pts_max,repack_words_equal=repack_eq,decode_maxdiff=dec_maxdiff,
            n_decode_check=nchk,words_per_tile=2*k,tile_bits=128*k,subset_sweep=sweep)
        assert bit_error==0.0 and re_words_eq and repack_eq and dec_maxdiff==0.0, rec
        results.append(rec); log(rec)
        del w,P,w2,P2,em_t; gc.collect(); torch.cuda.empty_cache()
        return rec
    # Phase A: default L, all LUT sizes, all 5 bitrates (full G_test each)
    for bpw in BPWS:
        L=cfg(bpw)['L']
        for n_lut in LUT_CHOICES:
            run_config(bpw,L,n_lut,False)
    # Phase B: alternative L candidates at 1024-entry LUT (same locked comparison protocol)
    for bpw in (2.5,3.0):
        c=cfg(bpw)
        for L in c['L_options']:
            if L==c['L']: continue
            for n_lut in (1024,):
                run_config(bpw,L,n_lut,True)
    # Lock smallest LUT within <=0.01 dB of 1024-entry across ALL 5 bitrates.
    def get_sq(bpw,L,n_lut):
        hits=[r for r in results if r['kind']=='config' and r['bpw']==bpw and r['L']==L and r['n_lut']==n_lut and not r['is_alt_L']]
        assert len(hits)==1,(bpw,L,n_lut,len(hits)); return hits[0]['sqnr_db']
    deltas={}
    for n_lut in LUT_CHOICES:
        ds={str(bpw): round(get_sq(bpw,cfg(bpw)['L'],1024)-get_sq(bpw,cfg(bpw)['L'],n_lut),4) for bpw in BPWS}
        deltas[str(n_lut)]=dict(per_bpw=ds,max_loss_db=max(ds.values()),
                                 within_0p01_db_all_bpw=bool(max(ds.values())<=0.01+1e-12))
    lock=None
    for n_lut in sorted(LUT_CHOICES):
        if deltas[str(n_lut)]['within_0p01_db_all_bpw']:
            lock=n_lut; break
    if lock is None: lock=1024
    log(dict(kind='lut_lock',locked_entries=lock,locked_lut_kb=lock*2/1024.0,deltas=deltas,
             criterion='smallest LUT whose SQNR is within <=0.01 dB of 1024-entry LUT at ALL 5 bitrates'))
    # Final per-bitrate summary using locked LUT, default L (alt-L info recorded separately)
    for bpw in BPWS:
        c=cfg(bpw); L=c['L']
        hits=[r for r in results if r['kind']=='config' and r['bpw']==bpw and r['L']==L and r['n_lut']==lock and not r['is_alt_L']]
        assert len(hits)==1; r=hits[0]; assert r['bit_error']==0.0 and r['decode_maxdiff']==0.0
        log(dict(**r,kind='locked_bitrate'))
    log(dict(kind='done',wall_s=round(time.time()-t00,1),n_configs=len([r for r in results if r['kind']=='config'])))
    lf.close(); print('STEP1 DONE %.0fs lock=%s'%(time.time()-t00,lock),flush=True)
if __name__=='__main__': main()
