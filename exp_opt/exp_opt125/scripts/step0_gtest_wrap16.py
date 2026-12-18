"""exp125 Step0.2 auxiliary: honest K_WRAP=16 G_test verification vs exp124 wrap128
reference (records tolerance/closure/timing without asserting pass; used to document
why the locked kernel uses K_WRAP=32)."""
import sys, os, json, time, math, gc, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps']:
    if str(p) not in sys.path: sys.path.insert(0,str(p))
import numpy as np, torch
from welq.codebooks.col256 import (cfg, words_to_packed, packed_to_words,
    words_to_packed_frac, packed_to_words_frac, decode_torch_general)
from welq.quant.codec import Col256Codec
EXP=ROOT/'exp_opt/exp_opt125'; RES=EXP/'results'; WORK=EXP/'work'
BD='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/extbuild_viterbi125'
DEV='cuda:0'
CFGS125=[(2.0,10,128),(2.5,9,1024),(3.0,8,1024),(4.0,8,1024)]

def extract_tail(words_np, k, L, T=128):
    # words_np [B, NW] uint64 -> tail state int [B]
    total=T*k; bitpos=total-L; wi=bitpos//64; off=bitpos%64
    w=words_np[:,wi].astype(np.uint64)
    if off:
        v=w >> np.uint64(off)
        if off+L>64:
            v = v | (words_np[:,wi+1] << np.uint64(64-off))
    else:
        v=w
    return (v & np.uint64((1<<L)-1)).astype(np.int32)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(RES/'step0_gtest_wrap16.jsonl'))
    ap.add_argument('--build-dir',default='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/extbuild_viterbi125_w16')
    ap.add_argument('--kernel-source',default=str(WORK/'viterbi_col256_w16.hip'))
    ap.add_argument('--tag',default='tb_wrap16'); ap.add_argument('--allow-fail',action='store_true')
    args=ap.parse_args(); bd=args.build_dir
    if Path(args.out).exists(): Path(args.out).unlink()
    gf=open(args.out,'a')
    def log(rec):
        gf.write(json.dumps(rec,sort_keys=True)+'\n'); gf.flush()
        print(json.dumps(rec,sort_keys=True),flush=True)
    t00=time.time()
    # wrap step count parsed from kernel source for provenance
    ksrc=Path(args.kernel_source).read_text()
    import re
    m=re.search(r'constexpr int K_WRAP=\(T==128\)\?(\d+):T',ksrc)
    wrap_steps=int(m.group(1)) if m else -1
    # build/load the temporary W16 extension and inject it into codec._EXT before Col256Codec
    from torch.utils.cpp_extension import load as _cpp_load
    import welq.quant.codec as _Ccodec
    _bd=Path(bd); _bd.mkdir(parents=True,exist_ok=True)
    _ext=_cpp_load(name=f'viterbi_col256_w{wrap_steps}',sources=[str(args.kernel_source)],
                   extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(_bd),verbose=False)
    _orig_get=_Ccodec.get_viterbi_ext
    _Ccodec.get_viterbi_ext=lambda build_dir=None: _ext
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XMS=float(Xtiles.square().mean())
    sub_idx=torch.arange(0,65536,16,device=DEV); sub=Xtiles[sub_idx].contiguous(); sub_ms=float(sub.square().mean())
    betas=[round(float(x),2) for x in np.arange(0.85,1.5501,0.05)]
    ref={}
    for l in open(ROOT/'exp_opt/exp_opt124/results/step1_gtest124.jsonl'):
        if not l.strip(): continue
        r=json.loads(l)
        if r.get('kind')=='gtest124' and r['tb_mode']==2 and r['Kc']==8:
            ref[(round(r['bpw'],2),r['L'],r['n_lut'])]=r
    for bpw,L,nl in CFGS125:
        r0=ref[(bpw,L,nl)]
        codec=Col256Codec(bpw,L,n_lut=nl,device=DEV,build_dir=bd,tb_mode=2)
        z0=Col256Codec(bpw,L,n_lut=nl,device=DEV,build_dir=bd,tb_mode=0)
        # beta search on subset (same grid as exp124)
        sweep={}; best=None
        for beta in betas:
            P,w,st=codec.encode_points_ext(sub/beta,tb_mode=2,Kc=8)
            mse=float(((sub-P*beta).square()).mean())
            sq=10*math.log10(sub_ms/max(mse,1e-30)); sweep[str(beta)]=round(sq,4)
            if best is None or mse<best[0]: best=(mse,beta)
            del P,w,st
        beta=best[1]
        # warmup both
        codec.encode_points_ext(Xtiles[:64]/beta,tb_mode=2,Kc=8)
        z0.encode_points_ext(Xtiles[:64]/beta,tb_mode=0,Kc=1)
        torch.cuda.synchronize()
        # timing median 3
        tms=[]
        for _ in range(3):
            torch.cuda.synchronize(); t=time.time()
            P,w,st=codec.encode_points_ext(Xtiles/beta,tb_mode=2,Kc=8)
            torch.cuda.synchronize(); tms.append((time.time()-t)*1000)
            del P,w,st
        vit_ms=float(sorted(tms)[1])
        zms=[]
        for _ in range(3):
            torch.cuda.synchronize(); t=time.time()
            Pz,wz,stz=z0.encode_points_ext(Xtiles/beta,tb_mode=0,Kc=1)
            torch.cuda.synchronize(); zms.append((time.time()-t)*1000)
            del Pz,wz,stz
        z0_ms=float(sorted(zms)[1])
        # final run for metrics
        P,w,st=codec.encode_points_ext(Xtiles/beta,tb_mode=2,Kc=8)
        mse=float(((Xtiles-P*beta).square()).mean())
        sq=10*math.log10(XMS/max(mse,1e-30)); rms_pct=100*math.sqrt(mse)/math.sqrt(XMS)
        mse16=float(((Xtiles[:,:16]-P[:,:16]).square()).mean())
        nchk=min(4096,int(w.shape[0]))
        Phip=codec.decode_words(w[:nchk],tb_mode=2)
        Pref=decode_torch_general(w[:nchk],torch.from_numpy(codec.emit).to(DEV),codec.k0,codec.k1,L,128,None,2)
        dec_maxdiff=float((Phip-Pref).abs().max())
        wnp=w[:256].cpu().numpy().astype(np.uint64).reshape(1,256,codec.NW)
        if codec.fractional:
            pk=words_to_packed_frac(wnp,1,256,codec.k0,codec.k1); back=packed_to_words_frac(pk,1,256,codec.k0,codec.k1)
        else:
            pk=words_to_packed(wnp,1,256,codec.k); back=packed_to_words(pk,1,256,codec.k)
        repack_eq=bool(np.array_equal(back,wnp))
        repack_maxdiff=float(np.abs(back.astype(np.int64)-wnp.astype(np.int64)).max())
        Pn=P.clone()[:4096]
        P2,w2,st2=codec.encode_points_ext(Pn,tb_mode=2,Kc=8)
        P2=P2[:4096]; w2=w2[:4096]
        re_words_eq=bool(torch.equal(w[:4096],w2))
        re_pts_max=float((Pn-P2).abs().max())
        bit_error=max(repack_maxdiff,re_pts_max,dec_maxdiff)
        # circular closure check on 4096 tiles: path start state == tail state of words
        B=4096; starts=torch.zeros((B,),dtype=torch.int32,device=DEV)
        wcl=torch.empty((B,codec.NW),dtype=torch.int64,device=DEV)
        codec.ext.launch_viterbi_mode((Xtiles[:B]/beta).contiguous(),codec.emit_t,codec.empty_w,wcl,
                                      starts,codec.k0,codec.k1,codec.L,128,2,8)
        tail=extract_tail(wcl.cpu().numpy().astype(np.uint64),codec.k0,codec.L,128)
        start_np=starts.cpu().numpy()
        closure_bad=int((tail!=start_np).sum())
        closure_ok=bool(closure_bad==0)
        rec=dict(kind='gtest_wrap125',tag=args.tag,tb_mode=2,Kc=8,bpw=float(bpw),L=int(L),n_lut=int(nl),
                 k0=int(codec.k0),k1=int(codec.k1),NW=int(codec.NW),beta_star=float(beta),
                 wrap_steps=int(wrap_steps),sqnr_db=round(sq,4),wrap128_sqnr_db=float(r0['sqnr_db']),
                 delta_vs_wrap128=round(sq-float(r0['sqnr_db']),4),gap_db=round(6.0206*bpw-sq,4),
                 raw_rms_pct=round(rms_pct,4),first16_mse=round(mse16,6),full_mse=float(mse),
                 viterbi_ms=round(vit_ms,2),z0_ms=round(z0_ms,2),wall_ratio_vs_z0=round(vit_ms/z0_ms,4),
                 bit_error=float(bit_error),repack_words_equal=repack_eq,repack_maxdiff=repack_maxdiff,
                 decode_maxdiff=dec_maxdiff,reencode_words_equal=re_words_eq,reencode_pts_maxdiff=re_pts_max,
                 closure_ok=closure_ok,closure_bad=int(closure_bad),subset_sweep=sweep)
        if args.allow_fail:
            rec['within_tol_0015']=bool(abs(rec['delta_vs_wrap128'])<=0.015)
            rec['wall_ok_125']=bool(vit_ms/z0_ms<=1.25)
        log(rec)
        assert repack_eq and repack_maxdiff==0.0 and dec_maxdiff==0.0,(bpw,L,nl,repack_eq,repack_maxdiff,dec_maxdiff)
        assert bit_error==0.0,(bpw,L,nl,bit_error,re_words_eq,re_pts_max)
        if not args.allow_fail:
            assert abs(rec['delta_vs_wrap128'])<=0.015,(bpw,L,nl,rec['delta_vs_wrap128'])
            assert vit_ms/z0_ms<=1.25,(bpw,L,nl,vit_ms,z0_ms)
            assert closure_ok,(bpw,L,nl,closure_bad)
        del P,w,st,Phip,Pref,P2,w2,st2,wcl,starts; gc.collect(); torch.cuda.empty_cache()
    log(dict(kind='done_gtest_wrap16',n_configs=len(CFGS125),wall_s=round(time.time()-t00,1)))
    gf.close()
if __name__=='__main__': main()
