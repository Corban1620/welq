"""Modular multi-BPW V2-Col256 BCD-LDLQ solver (exp113 recipe, generalized bitrates).

Reuses the verified exp113 regularisation / block-LDLQ / BCD / ridge-free su_eff
pipeline with the native welq multi-BPW HIP Viterbi codec. Pure quantization
solver; no checkpoint assembly side effects.
"""
from __future__ import annotations
import os,sys,time,math,gc,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
# Old experiment modules live under ROOT/exp_opt and use paths relative to exp_opt/exp_opt2.
_OLDSCRIPTS=['exp_opt113/scripts','exp_opt111/scripts','exp_opt110/scripts','exp_opt109/scripts','exp_opt106/scripts','exp_opt105/scripts','exp_opt104/scripts','exp_opt103/scripts','exp_opt102/scripts','exp_opt101/scripts','exp_opt100/scripts','exp_opt99/scripts','exp_opt98/scripts','exp_opt97/scripts','exp_opt95/scripts','exp_opt94/scripts','exp_opt93/scripts','exp_opt92/scripts','exp_opt91/scripts','exp_opt90/scripts','exp_opt89/scripts','exp_opt88/scripts','exp_opt87/scripts','exp_opt85/scripts','exp_opt84/scripts','exp_opt83/scripts','exp_opt82/scripts','exp_opt81/scripts','exp_opt80/scripts','exp_opt79/scripts','exp_opt78/scripts','exp_opt77/scripts','exp_opt76/scripts','exp_opt75/scripts','exp_opt74/scripts','exp_opt73/scripts','exp_opt66/scripts','exp_opt60/scripts','exp_opt51/scripts','exp_opt41/scripts','exp_opt38/scripts','exp_opt35/scripts','exp_opt2','exp_opt3']
for p in _OLDSCRIPTS:
    ap=str(ROOT/'exp_opt'/p)
    if ap not in sys.path: sys.path.insert(0,ap)
os.environ.setdefault('EXL3_RDNA_OCC_MAX','1')
# Some legacy helper modules resolve ../exp_opt* paths relative to cwd.
_OLD_CWD=ROOT/'exp_opt'/'exp_opt2'
if (ROOT/'exp_opt'/'exp_opt1').exists() and not (Path.cwd()/'../exp_opt1').exists():
    try: os.chdir(_OLD_CWD)
    except Exception: pass
import numpy as np, torch
# Legacy exp modules (sanitize.py) do `from welq import train_subgrids`; our
# top-level welq package shadows the old exp_opt18/exp_opt28 welq.py. Attach the
# legacy helper on our package so old module imports resolve cleanly.
import welq as _welq_pkg
if not hasattr(_welq_pkg,'train_subgrids'):
    import importlib.util as _ilu
    _legacy_path=ROOT/'exp_opt'/'exp_opt18'/'scripts'/'welq.py'
    _spec=_ilu.spec_from_file_location('_legacy_welq18',str(_legacy_path))
    _legacy=_ilu.module_from_spec(_spec); _spec.loader.exec_module(_legacy)
    _welq_pkg.train_subgrids=_legacy.train_subgrids
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, GAM_R0, codebook, sq_full_bulk, top8_of
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import words_to_packed

def resolve_v113_recipe(recipe,L,type_):
    p=recipe.get('p_default',0.65); mult=recipe.get('mult_default',1.08)
    for rule in recipe.get('p_rules',[]):
        if rule['layers'][0]<=L<=rule['layers'][1] and (rule.get('types','all')=='all' or type_ in rule['types']):
            p=float(rule['p'])
    for rule in recipe.get('mult_rules',[]):
        if rule['layers'][0]<=L<=rule['layers'][1] and (rule.get('types','all')=='all' or type_ in rule['types']):
            mult=float(rule['mult'])
    su=recipe.get('su_mode','default')
    if isinstance(su,dict): su=su.get('default','default')
    return p,mult,su

@torch.no_grad()
def iter0_col(codec,U,H_it,Delta,su_row,bsub=64):
    M,N=U.shape
    L=CQ.block_ldl(H_it,bsub)
    su2=su_row.float()**2
    V=torch.zeros_like(U)
    for b1 in range(N,0,-bsub):
        b0=max(0,b1-bsub)
        text=U[:,b0:b1].clone()
        if b1<N: text=text+(U[:,b1:]-V[:,b1:])@L[b1:,b0:b1]
        for i in range(b1-1,b0-1,-1):
            t=text[:,i-b0].clone()
            if i+1<b1:
                e=text[:,i+1-b0:b1-b0]-V[:,i+1:b1]
                t=t+e@L[i+1:b1,i]
            Pv,_w=codec.encode_cols(t,su2,Delta)
            V[:,i]=Pv
    return V

@torch.no_grad()
def bcd_batched(codec,U_star,H_rot,M_rms,h_scale_,V0,su_eff,ctx,W_hf,Delta,gammas,bpar=16,sigma=1.0,rms_limit=0.335):
    t00=time.time(); M,N=U_star.shape; su2=su_eff.float()**2
    Wnorm=float(W_hf.float().square().mean().sqrt()); WhfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],4096,128)
        r=float(((Wh-WhfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    V=V0.clone(); hist=[]; nt=M//256; Bpar=0
    for ps,gamma in enumerate(gammas):
        prev_rms=rms_now(V)
        H_reg=H_rot+gamma*h_scale_*M_rms
        G=(V-U_star)@H_reg
        J0=float(((V-U_star)*G).sum()); Vprev=V.clone()
        for b1 in range(N,0,-64):
            b0=max(0,b1-64)
            for s1 in range(b1,b0,-bpar):
                s0=max(b0,s1-bpar); Bpar=s1-s0
                Ysub=V[:,s0:s1]-G[:,s0:s1]/H_reg.diagonal()[s0:s1].unsqueeze(0).clamp_min(1e-12)
                Xt=(Ysub/Delta).permute(1,0).reshape(-1,256).contiguous()
                Wt=su2.reshape(nt,256).repeat(Bpar,1).contiguous()
                P,_w=codec.encode_points(Xt,Wt)
                Pc=(P*Delta).reshape(Bpar,nt,256).permute(1,2,0).reshape(M,Bpar)
                dQ=Pc-V[:,s0:s1]; Hsub=H_reg[s0:s1,s0:s1]
                dJ=((dQ@Hsub)*dQ).sum(-1)+2*(dQ*G[:,s0:s1]).sum(-1)
                dj_t=dJ.view(nt,256).sum(1); acc_t=(dj_t<0)
                dch=torch.where(acc_t.view(nt,1,1),dQ.view(nt,256,Bpar),torch.zeros((nt,256,Bpar),dtype=dQ.dtype,device=dQ.device)).view(M,Bpar)
                V[:,s0:s1]=V[:,s0:s1]+dch; G-=dch@H_reg[s0:s1,:]
        r_after=rms_now(V); J1=float(((V-U_star)*G).sum())
        hist.append(dict(pass_=ps,gamma=float(gamma),rms_after=round(r_after,4),prev_rms=round(prev_rms,4),J0=J0,J1=J1,mono_ok=bool(J1<=J0*(1+1e-9)+1e-6)))
        if r_after>max(rms_limit,prev_rms) or J1>J0*(1+1e-9)+1e-6:
            V=Vprev; hist[-1]['reverted']=True; break
    return V,hist,round(time.time()-t00,1)

@torch.no_grad()
def quantize_col256_module(key,Hraw,bpw,L=None,n_lut=512,p_bal=0.65,mult=1.08,su_mode='ridge',
                           gammas=(0.45,0.20,0.08,0.03),bpar=16,cap=0.328,rms_limit_floor=0.335,
                           sigma=1.0,codec=None):
    t00=time.time(); codec=codec or Col256Codec(bpw,L,n_lut)
    assert codec.bpw==round(float(bpw),1)
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    t_bal=time.time(); Hc=bal_H(Hraw,p_bal); bal_s=time.time()-t_bal
    t_ctx=time.time(); ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128); ctx_s=time.time()-t_ctx
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    # Delta grid includes the higher-BPW optimal scale region found on G_test.
    cols=torch.arange(0,N,32,device=DEV); sub=U[:,cols].reshape(-1,256)
    bestD=None
    for Dc in (0.55,0.70,0.85,1.0,1.10,1.20,1.30,1.40,1.50):
        P,_w=codec.encode_tiles(sub,Dc)
        mse=float(((sub-P)**2).mean())
        if bestD is None or mse<bestD[0]: bestD=(mse,Dc)
    Delta=bestD[1]
    damp_star=None; chosen=None; iter0_rms=None; t_it=time.time()
    for damp in (0.05,0.10,0.15,0.20,0.28,0.38,0.50):
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V0=iter0_col(codec,U,H_it,Delta,su_eff)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=V0; iter0_rms=r_; break
    if chosen is None:
        damp_star=0.50; H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V0=iter0_col(codec,U,H_it,Delta,su_eff)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=V0
    V0=chosen; iter0_s=round(time.time()-t_it,1)
    rlim=max(rms_limit_floor,min(0.348,iter0_rms+0.005))
    V2,hist,bcd_sec=bcd_batched(codec,U,ctx['H_rot'],ctx['M_rms'],hs,V0,su_eff,ctx,Whf,Delta,gammas=gammas,bpar=bpar,sigma=sigma,rms_limit=rlim)
    su_final=su_eff
    H_reg=ctx['H_rot']+GAM_R0[-1]*hs*ctx['M_rms']
    num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
    su_new=(num/den).half().float()
    W0_2=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
    W1_2=decode_U85(V2,su_new,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
    refit=False
    if sq_metrics(Whf,W1_2,Hraw)['sqnr']>sq_metrics(Whf,W0_2,Hraw)['sqnr'] and rms_rel(W1_2,Whf)<=rlim:
        su_final=su_new; refit=True
    del W0_2,W1_2
    # post-BCD ridge-free su_eff scaling (v113 recipe)
    Hrf=ctx['H_rot']; Q=su_eff[:,None]*V2; WH=ctx['W_rot']@Hrf
    exact_ratio=((WH*Q).sum(-1))/(((Q@Hrf)*Q).sum(-1)+1e-12)
    E_t=((WH)*ctx['W_rot']).sum(-1).clamp_min(0); E_q=((Q@Hrf)*Q).sum(-1).clamp_min(1e-30)
    var_ratio=torch.sqrt(E_t/E_q)
    su_ridge=(su_eff*exact_ratio).half().float(); su_var=(su_eff*var_ratio).half().float()
    su_blend=(su_eff*((1.0-0.5)*exact_ratio+0.5*var_ratio)).half().float()
    su_cand={'default':su_final,'ridge':su_ridge,'blend05':su_blend,'var':su_var}
    if su_mode not in su_cand: raise ValueError(su_mode)
    su_final=su_cand[su_mode]; su_fallback=False
    if su_mode!='default':
        _Wchk=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).float().cpu()
        if rms_rel(_Wchk,Whf)>rlim:
            su_final=su_cand['default']; su_fallback=True
        del _Wchk
    refit=(su_mode!='default' and not su_fallback) or refit
    t_pack=time.time(); su2=su_final.float()**2; nt=M//256
    Vrec=torch.empty_like(V2); words_all=torch.empty((nt,N,2*codec.k),dtype=torch.int64,device=DEV)
    Bcol=max(1,min(64,int(2.5e8//max(nt*256*4,1))))
    for c0 in range(0,N,Bcol):
        c1=min(N,c0+Bcol); bc=c1-c0; Y=V2[:,c0:c1]
        Xt=(Y/Delta).permute(1,0).reshape(-1,256).contiguous()
        Wt=su2.reshape(nt,256).repeat(bc,1).contiguous()
        P,w=codec.encode_points(Xt,Wt)
        Vrec[:,c0:c1]=(P*Delta).reshape(bc,nt,256).permute(1,2,0).reshape(M,bc)
        words_all[:,c0:c1,:]=w.reshape(bc,nt,2*codec.k).permute(1,0,2)
    biterr=float((Vrec.float()-V2.float()).abs().max())
    assert biterr==0.0, f'pack roundtrip bit_error {biterr} != 0.0'
    wn=words_all.cpu().numpy().astype(np.uint64)
    par=torch.from_numpy(words_to_packed(wn,nt,N,codec.k).copy())
    pack_s=round(time.time()-t_pack,1)
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=iter0_s,iter0_rms=round(iter0_rms,4),bcd_sec=bcd_sec,
               bit_error=biterr,refit_accept=bool(refit),rlim_used=rlim,
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4),
               bal_s=round(bal_s,1),ctx_s=round(ctx_s,1),pack_s=pack_s,solve_s=round(time.time()-t00,1),
               rows=M,cols=N,packed_bytes=int(par.numel()*4),su_mode=su_mode,su_fallback=su_fallback,
               su_mode_effective=('default' if su_fallback else su_mode),bpw=codec.bpw,k=codec.k,L=codec.L,n_lut=codec.n_lut)
    out=dict(W=W_unp.cpu(),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),packed_u4=par,
             stats=stats,Whf_cpu=Whf,Delta=Delta)
    del ctx,V0,V2,Vrec,W_unp,words_all; gc.collect(); torch.cuda.empty_cache()
    return out
