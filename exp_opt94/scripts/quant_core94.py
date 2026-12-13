"""exp88 shared Sphere8 quantizer: iter0 damp scan -> GH-BCD -> su refit -> strict pack verify."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt94/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from fastpack90 import encode_fast, pack8_fast, unpack8_fast
from encode_gpu92 import EncoderGPU
_ENC=None
def _encgpu():
    global _ENC
    if _ENC is None: _ENC=EncoderGPU(_coder32)
    return _ENC
PROD8=0.9951*0.9906
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
GAM_R0=(0.45,0.20,0.08,0.03)
_coder32=LeaderCoder(32)
_counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
_tab32=dp_tables79(_counts33)
_codebook=None
def codebook():
    global _codebook
    if _codebook is None: _codebook=S8.prepare_codebook(DEV)
    return _codebook
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bal_H(Hc,p):
    if p>=0.999: return Hc.float().clone()
    Hg=Hc.float().to(DEV)
    vals,vecs=torch.linalg.eigh(Hg); lam=vals.clamp_min(0); lp=lam**p
    scale=float(lam.sum()/lp.sum().clamp_min(1e-30))
    Hb=(vecs*(lp*scale)[None,:])@vecs.T
    return ((Hb+Hb.T)/2).cpu()
def rms_rel(W,Whf): return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def quantize_sphere8(key,Hc,Hcal_raw=None,blk_in=4096,blk_out=128,mult=1.04,cap=0.328,rlim_mode='exp87',gammas=GAM_R0,rlim_fixed=None,W_override=None,skip_bcd=False,bcd_P=4):
    """Returns dict(W bf16 cpu, packed{hi,lo numpy uint64, su fp16 tensor, sv fp16 tensor, Dc None, blk, blk_out}, stats)."""
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=(W_override.float() if W_override is not None else get_w(SRC,key).float()); M,N=Whf.shape
    ctx=build_ctx85(Whf,Hc,Cf,blk=blk_in,sinkhorn=True,dc_mode='off',blk_out=blk_out)
    Dc_use=ctx['Dc']
    hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    damp_star=None; chosen=None; iter0_rms=None
    for damp in DAMPS:
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V,kc,ovf,esec=iter0_initB84(U,H_it,8,32,None)
        Wd=decode_U85(V,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
        r_=rms_rel(Wd,Whf)
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=(V,kc,ovf,esec); iter0_rms=r_; break
    if chosen is None:
        damp_star=DAMPS[-1]
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V,kc,ovf,esec=iter0_initB84(U,H_it,8,32,None); chosen=(V,kc,ovf,esec)
        Wd=decode_U85(V,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
        iter0_rms=rms_rel(Wd,Whf)
        del Wd
    V,kc,ovf,esec=chosen
    if rlim_fixed is not None: rlim=rlim_fixed
    elif rlim_mode=='step2': rlim=min(0.348,max(0.335,iter0_rms+0.005))
    else: rlim=0.335
    t_bcd=time.time()
    if skip_bcd:
        V2,kc2,hist,trig,bsec,prof=V.clone(),kc.clone(),[],{'revert':0,'fallback':0},0.0,{}
    else:
        V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],Whf,blk_in,8,None,Kmax=32,gammas=gammas,P=bcd_P,local_last=True,rms_limit=rlim,proactive=True,blk_out=blk_out)
    su_final=su_eff
    H_reg=ctx['H_rot']+gammas[-1]*hs*ctx['M_rms']
    num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
    su_new=(num/den).half().float()
    Href=Hcal_raw if Hcal_raw is not None else Hc
    W0=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
    W1=decode_U85(V2,su_new,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
    refit=False
    if sq_metrics(Whf,W1,Href)['sqnr']>sq_metrics(Whf,W0,Href)['sqnr'] and rms_rel(W1,Whf)<=rlim:
        su_final=su_new; refit=True
    del W0,W1
    # strict pack -> unpack verify
    _ks_t,_rw_t=_encgpu().encode(V2.reshape(-1,8).contiguous())
    ks_np=_ks_t.cpu().numpy(); rw_np=_rw_t.cpu().numpy()
    ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
    assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
    _tpk=time.time()
    hi,lo=pack8_fast(rw.reshape(-1,8),ks.reshape(-1,8))
    rw2,k2=unpack8_fast(hi,lo)
    assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key} roundtrip mismatch'
    Vrec=torch.from_numpy(_coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
    biterr=float((Vrec.float()-V2.float()).abs().max()); assert biterr==0.0,(key,biterr)
    pack_s=time.time()-_tpk
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],blk_in,blk_out).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],blk_in,blk_out)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(damp_star=damp_star,iter0_s=esec,iter0_rms=round(iter0_rms,4),overflow=round(float(ovf),3),
               bcd_sec=bsec,pack_s=pack_s,bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,
               trig={k:int(v) for k,v in trig.items()},
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4))
    packed=dict(hi=hi,lo=lo,su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),Dc=None,blk=int(blk_in),blk_out=int(blk_out))
    out=dict(W=W_unp.cpu(),packed=packed,stats=stats,Whf_cpu=Whf)
    del ctx,V,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out


def top8_of(H):
    Hg=H.float().to(DEV)
    if Hg.shape[0]>4096:
        X=torch.randn(Hg.shape[0],24,device=DEV)
        lv,vecs=torch.lobpcg(Hg,k=8,X=X,largest=True,niter=100,tol=1e-8)
        o=torch.argsort(lv,descending=True)
        return lv[o].contiguous(),vecs[:,o].contiguous()
    try:
        vals,vecs=torch.linalg.eigh(Hg)
        return vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous()
    except Exception:
        vals,vecs=torch.linalg.eigh(Hg.cpu())
        return vals[-8:].flip(0).to(DEV).contiguous(),vecs[:,-8:].flip(1).to(DEV).contiguous()
def sq_full_bulk(Whf,W,H,top):
    Hg=H.float().to(DEV); Wg=W.float().to(DEV); Wf=Whf.float().to(DEV); E=Wg-Wf
    def J(E_,bulk=False):
        Jf=float(((E_@Hg)*E_).sum())
        if not bulk: return Jf
        proj=E_@top[1][:,:8]; return Jf-float(((proj**2)*top[0][:8][None,:]).sum())
    Jr=J(Wf); Jrb=J(Wf,True)
    sf=-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)); sb=-10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30))
    return sf,sb
