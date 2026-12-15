"""exp109 Step 0: forensic root-cause fix of exp108 ds_bpermute / 2DLUTH drop / Hash4D biterr / graph baseline."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load
WORK=Path('../exp_opt109/work'); RES=Path('../exp_opt109/results')
DEV='cuda:0'
def hash_w(W):
    h=(W.astype(np.uint64)*np.uint64(0x2C1B3C6D))&np.uint64(0xFFFFFFFF)
    return h^(h>>np.uint64(16))
def main():
    t00=time.time()
    os.makedirs(str(WORK),exist_ok=True)
    lf=open(RES/'step0_109.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # ---- 0.1 ds_bpermute lane dump ----
    extb=load(name='bperm109b',sources=[str(Path('scripts/bperm109.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(Path('work/ext_bperm109b')),verbose=False)
    inp=torch.arange(1,33,dtype=torch.int32,device=DEV)
    exp=torch.cat([torch.zeros(1,dtype=torch.int32,device=DEV),inp[:-1]]).cpu()
    for m,name in [(0,'ternary_builtin_lane'),(1,'ternary_builtin_mul4'),(2,'inline_asm_ternary'),(3,'unconditional_then_select'),(5,'ternary_srcplus1'),(6,'unconditional_threadidx')]:
        out=extb.run(inp,m).cpu()
        bad=[int(i) for i in range(32) if int(out[i])!=int(exp[i])]
        log(dict(kind='bperm_lane',mode=m,name=name,match=bool((out==exp).all()),bad_lanes=bad,out_head=[int(x) for x in out[:5].tolist()]))
    # ---- 0.2 exp108 2DLUTH drop: L=10 2DLUT variants with HIP var=4 (L10,k4,V2) + beta grid incl 0.70 ----
    from torch.utils.cpp_extension import load as _tl
    shutil.rmtree(str(WORK/'extbuildenc108'),ignore_errors=True)
    encext=_tl(name='enc108ext',sources=[str(Path('../exp_opt108/scripts/enc108.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuildenc108'),verbose=False)
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xtiles=torch.from_numpy(Xg.reshape(-1,256).copy()).to(DEV)
    XRMS=float(Xtiles.square().mean().sqrt())
    sub_t=Xtiles[:1024]
    def hip_enc(Xt,emit_np,beta,var=4,weights=None):
        B=Xt.shape[0]
        emit_t=torch.from_numpy(np.ascontiguousarray(emit_np.astype(np.float32))).to(DEV)
        words=torch.empty((B,8),dtype=torch.int64,device=DEV)
        Wt=weights if weights is not None else torch.empty(0,dtype=torch.float32,device=DEV)
        encext.launch_viterbi((Xt/beta).contiguous(),emit_t,Wt,words,var)
        P=torch.empty((B,256),dtype=torch.float32,device=DEV)
        encext.launch_decode_tiles(words,emit_t,P,var)
        return P*float(beta),words,emit_t
    # emit builders
    def emit2d(lut,idx_bits=12,beta_hash=True):
        W=np.arange(16384,dtype=np.int64)
        h=hash_w(W)
        idx=((h>>np.uint64(20))&np.uint64((1<<idx_bits)-1)).astype(np.int64) if idx_bits==12 else ((h>>np.uint64(20))&np.uint64(0xFFF)).astype(np.int64)
        s2=((h>>np.uint64(18))&np.uint64(3)).astype(np.int64)
        lut32=lut.astype(np.float32)
        s0=np.where((s2&1),-1.0,1.0).astype(np.float32); s1=np.where((s2>>1)&1,-1.0,1.0).astype(np.float32)
        idx=np.minimum(idx,lut32.shape[0]-1)
        return np.stack([s0*lut32[idx,0],s1*lut32[idx,1]],axis=1).astype(np.float32)
    lut_nh=torch.load('../exp_opt106/work/nh_luts106.pt',weights_only=False,map_location='cpu')['lut2d']
    # ICDF control emit (V2-L14-ICDF 128-level fp16 magnitude)
    nd=statistics.NormalDist()
    mag=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16).astype(np.float32)
    W=np.arange(16384,dtype=np.int64); h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
    b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
    w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
    w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
    emit_icdf=np.stack([w0,w1],axis=1).astype(np.float32)
    # quick 2DLUTH diagnostics: exp108 lut2d (nh106) vs exp103 lut2d, beta grid 0.70..1.15
    for lab,lut,nbits in [('nh106_lut2d_L10',lut_nh,12)]:
        emit=emit2d(lut,idx_bits=nbits)
        for beta in (0.65,0.70,0.80,0.85,1.0,1.15):
            P,_w,_=hip_enc(sub_t,emit,beta,var=4)
            mse=float(((sub_t-P)**2).mean())
            sq=10*np.log10(float((sub_t**2).mean()/mse))
            log(dict(kind='diag_2dlut',label=lab,beta=beta,sqnr_db=round(float(sq),3),subset='1024tiles'))
    # ICDF control at beta 1.0402 and 1.0
    for beta in (0.70,0.85,1.0,1.0402):
        P,_w,_=hip_enc(sub_t,emit_icdf,beta,var=4)
        mse=float(((sub_t-P)**2).mean())
        sq=10*np.log10(float((sub_t**2).mean()/mse))
        log(dict(kind='diag_icdf',label='ICDF128_L10',beta=beta,sqnr_db=round(float(sq),3),subset='1024tiles'))
    # ---- 0.3 Hash4D biterr forensic: HIP var=7 determinism + cost vs torch reference ----
    from al108 import emit_hash4d
    import sys as _s2
    sys.path.insert(0,'/tmp/opencode')
    lut4d_f=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d'].astype(np.float32)
    emitH=emit_hash4d(7,lut4d_f)
    torch.manual_seed(11)
    Xsmall=torch.randn(64,256,device=DEV)
    P1,w1,emitH_t=hip_enc(Xsmall,emitH,1.0,var=7)
    P2,w2,_=hip_enc(P1,emitH,1.0,var=7)
    re_identical=bool((w1==w2).all())
    re_diff_rows=int((w1!=w2).any(dim=1).sum())
    # compare against torch custom V4 encoder from /tmp/opencode/v4eval.py logic (re-implement minimal here)
    sub=Xsmall[:8]
    # cost of a point set under emit: ||x-P||^2
    c1=float(((Xsmall-P1)**2).sum())
    # torch DP over the 8 tiles
    def torch_encode_v4(Xt,emit_np,L=7,k=8):
        emit_t=torch.from_numpy(np.ascontiguousarray(emit_np)).to(DEV)
        S=1<<L; T=64; sh=k-L; B=Xt.shape[0]
        s_idx=torch.arange(S,device=DEV)
        dp=torch.full((B,S),float('inf'),device=DEV); dp[:,0]=0.0
        bp=torch.empty((T,B,S),dtype=torch.int16,device=DEV)
        Wtab=(s_idx.view(S,1) | (torch.arange(256,device=DEV).view(1,256)<<L)).reshape(-1)
        Eall_tab=emit_t[Wtab]
        esq_tab=(Eall_tab**2).sum(-1)
        for t in range(T):
            xt=Xt[:,t*4:(t+1)*4]
            cross=torch.einsum('bv,ev->be',xt,Eall_tab)
            cost=(esq_tab.unsqueeze(0)-2*cross).reshape(B,S,256)
            cand=dp.unsqueeze(2)+cost
            cand2=cand.reshape(B,S,S,1<<sh)
            flat=cand2.permute(0,2,1,3).reshape(B,S,-1)
            bidx=flat.argmin(-1)
            dp=flat.min(-1).values
            bp[t]=bidx.to(torch.int16)
        state=dp.argmin(1)
        words=torch.zeros((B,8),dtype=torch.int64,device=DEV)
        for t in range(T-1,-1,-1):
            code=bp[t,torch.arange(B,device=DEV),state].long()
            spred=code//(1<<sh); sub=code%(1<<sh)
            nb=(state<<sh)+sub
            bitpos=8*t
            words[:,bitpos//64]|=(nb.to(torch.int64)<<(bitpos%64))
            if (bitpos%64) and (bitpos//64)+1<8: words[:,(bitpos//64)+1]|=(nb.to(torch.int64)>>(64-(bitpos%64)))
            state=spred
        P=torch.empty((B,256),device=DEV); state_t=torch.zeros(B,dtype=torch.int64,device=DEV)
        for t in range(T):
            wi=t*8//64; nb=((words[:,wi]>>((t*8)%64))&0xFF)
            Wt=state_t|(nb<<L); P[:,t*4:(t+1)*4]=emit_t[Wt]; state_t=(Wt>>k)&(S-1)
        return words,P
    w_torch,P_torch=torch_encode_v4(sub,emitH,L=7,k=8)
    P1s=P1[:8]; w1s=w1[:8]
    c_hip=float(((sub-P1s)**2).sum()); c_tor=float(((sub-P_torch)**2).sum())
    log(dict(kind='diag_hash4d',reencode_identical=re_identical,reencode_diff_rows_of_64=re_diff_rows,
             max_abs_reencode_diff=float((P1-P2).abs().max()),
             hip_cost=round(c_hip,4),torch_cost=round(c_tor,4),
             words_equal=bool((w1s==w_torch).all()),words_equal_tiles=int((w1s==w_torch).all(dim=1).sum()),
             hip_points_equal=bool(torch.allclose(P1s,P_torch,atol=1e-4)),
             max_pt_diff=float((P1s-P_torch).abs().max()),
             emit_sqnr_db=round(float(10*np.log10(float((sub**2).mean()/((sub-P1s)**2).mean()))),3),
             emit_sqnr_db_torch=round(float(10*np.log10(float((sub**2).mean()/((sub-P_torch)**2).mean()))),3)))
    # re-encode a decoded point from torch encoder through HIP to test determinism vs tie
    P2h,_,_=hip_enc(P_torch,emitH,1.0,var=7)
    log(dict(kind='diag_hash4d_reenc',torch_then_hip_maxdiff=float((P2h-P_torch).abs().max()),
             torch_then_hip_diff_tiles=int((((P2h-P_torch).abs().max(dim=1).values>1e-4).sum()))))
    # mixed-row hypothesis: mix rows from two decoded 256-vectors, re-encode, measure max diff
    torch.manual_seed(5)
    Xm=torch.randn(4,256,device=DEV)
    Pm,_,_=hip_enc(Xm,emitH,1.0,var=7)
    mix=Pm[0].clone(); mask=torch.rand(256,device=DEV)<0.5; mix[mask]=Pm[1][mask]
    mix492=Pm[0].clone(); mix492[:16]=Pm[1][:16]
    Pmix,_,_=hip_enc(mix.unsqueeze(0),emitH,1.0,var=7)
    Pmix16,_,_=hip_enc(mix492.unsqueeze(0),emitH,1.0,var=7)
    # V2 L10 2DLUT mixed-row test
    emitV2=emit2d(lut_nh,idx_bits=12)
    Xv2=torch.randn(4,256,device=DEV)
    Pv,_,_=hip_enc(Xv2,emitV2,1.0,var=4)
    mixv=Pv[0].clone(); mixv[:16]=Pv[1][:16]
    Pmixv,_,_=hip_enc(mixv.unsqueeze(0),emitV2,1.0,var=4)
    log(dict(kind='diag_mixed_rows',v4_hash_pct50_maxdiff=float((Pmix[0]-mix).abs().max()),
             v4_hash_16rows_maxdiff=float((Pmix16[0]-mix492).abs().max()),
             v2_2dlut_16rows_maxdiff=float((Pmixv[0]-mixv).abs().max()),
             note='re-encode of row-mixed decoded vector: nonzero diff means BCD per-row acceptance (mix of two 256-row codeword paths) breaks roundtrip; zero means wavelet path-complete'))
    # weighted encode->re-encode determinism (su2-like weights)
    wts=(torch.rand(4,256,device=DEV)*2+0.1).contiguous()
    Pw,ww,_=hip_enc(Xm,emitH,1.0,var=7,weights=wts)
    Pw2,ww2,_=hip_enc(Pw,emitH,1.0,var=7,weights=wts)
    log(dict(kind='diag_weighted',v4_words_equal=bool((ww==ww2).all()),v4_reenc_maxdiff=float((Pw-Pw2).abs().max())))
    # ---- 0.4 exp108 graph baseline rows ----
    if Path('../exp_opt108/results/kernel108.jsonl').exists():
        for l in open('../exp_opt108/results/kernel108.jsonl'):
            r=json.loads(l)
            if r.get('kind') in ('hipgraph','rawstream'):
                log(dict(kind='exp108_baseline',exp108_kind=r['kind'],variant=r.get('variant'),median_us_per_layer=r.get('median_us_per_layer'),ms36=r.get('ms36'),cfgs=r.get('cfgs')))
    log(dict(kind='step0_done',wall_s=round(time.time()-t00,1)))
    lf.close(); print('STEP0_109 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
