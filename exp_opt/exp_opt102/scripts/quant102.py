"""exp102 generalized Sym8 quantizer: HT/Emp/2048HT/E8Core1024/GScale2006/GScale2069 modules."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, DAMPS, GAM_R0, codebook
import train101 as T101
from train102 import enc2048_top32
WORK=Path('../exp_opt102/work')
_CB=None
def CB102():
    global _CB
    if _CB is None:
        d=torch.load(str(WORK/'sym8_102.pt'),weights_only=False,map_location='cpu')
        _CB={k:v.to(DEV).float() for k,v in d['templates'].items()}
    return _CB
SPLIT4D={'Sym8-1024-HT':'Sym8-1024-HT','Sym8-1024-Emp':'Sym8-1024-Emp','E8-Core1024':'E8-Core1024','GScale2006':'Sym8-512-HT','GScale2069':'Sym8-1024-HT'}
@torch.no_grad()
def encode_unit102(Xb,kind):
    cb=CB102(); shp=Xb.shape; X=Xb.reshape(-1,8)
    if kind=='Sym8-2048-HT':
        c,s=enc2048_top32(X,cb['Sym8-2048-HT'],1.0)
        U=cb['Sym8-2048-HT']
    elif kind in SPLIT4D:
        U=cb[SPLIT4D[kind]]
        c,s=T101.enc1024_top32(X,U,1.0)
    else: raise ValueError(kind)
    sgn=1.0-2.0*((s.unsqueeze(1)>>torch.arange(8,device=DEV))&1).float()
    return (sgn*U[c]).reshape(shp),c.reshape(shp[:-1]),s.reshape(shp[:-1])
@torch.no_grad()
def decode_unit102(c,s8raw,kind):
    cb=CB102()
    U=cb['Sym8-2048-HT'] if kind=='Sym8-2048-HT' else cb[SPLIT4D[kind]]
    sgn=1.0-2.0*((s8raw.unsqueeze(-1)>>torch.arange(8,device=DEV))&1).float()
    return sgn*U[c]
def gs_table(kind):
    if kind=='GScale2006': return 0.2*(25.0**(np.arange(256)/255.0))
    if kind=='GScale2069': return 0.55*((2.0/0.55)**(np.arange(16)/15.0))
    return None
@torch.no_grad()
def screen102(y,kind,K=32):
    """y [M,8] unit targets -> points [M,K,8], c [M,K], s8raw [M,K]."""
    cb=CB102(); M=y.shape[0]
    if kind=='Sym8-2048-HT':
        U=cb['Sym8-2048-HT']; nrm=(U**2).sum(1)
        scr=y.abs()@U.abs().T-0.5*nrm[None,:]
        top=scr.topk(K,dim=1).indices
        Ut=U[top]
        a=y.unsqueeze(1)*Ut; neg=(a<0); aa=a.abs()
        sm=neg.clone()
        rows=torch.arange(M,device=DEV).unsqueeze(1).expand(-1,K); kk=torch.arange(K,device=DEV).unsqueeze(0).expand(M,-1)
        for (a0,a1,a2) in [(0,1,2),(3,4,5)]:
            par=neg[:,:,a0]^neg[:,:,a1]^neg[:,:,a2]
            am=aa[:,:,a0:a2+1].argmin(-1)
            sm[rows[par],kk[par],a0+am[par]]=~sm[rows[par],kk[par],a0+am[par]]
        par67=neg[:,:,6]^neg[:,:,7]
        am=aa[:,:,6:8].argmin(-1)
        sm[rows[par67],kk[par67],6+am[par67]]=~sm[rows[par67],kk[par67],6+am[par67]]
        sgn=1.0-2.0*sm.float()
        s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(-1)
        return sgn*Ut,top,s8
    U=cb[SPLIT4D[kind]]
    scr=y.abs()@U.abs().T-0.5*(U**2).sum(1)[None,:]
    top=scr.topk(K,dim=1).indices
    Ut=U[top]
    a=y.unsqueeze(1)*Ut; neg=(a<0); aa=a.abs()
    a1=aa[:,:,:4];a2=aa[:,:,4:]; n1=neg[:,:,:4];n2=neg[:,:,4:]
    p1=n1.sum(-1)&1; p2=n2.sum(-1)&1
    _,am1=a1.min(-1); _,am2=a2.min(-1)
    sm=neg.clone()
    kk=torch.arange(K,device=DEV).unsqueeze(0).expand(M,-1); rr=torch.arange(M,device=DEV).unsqueeze(1).expand(-1,K)
    o1=p1.bool(); o2=p2.bool()
    sm[rr[o1],kk[o1],am1[o1]]=~sm[rr[o1],kk[o1],am1[o1]]
    sm[rr[o2],kk[o2],4+am2[o2]]=~sm[rr[o2],kk[o2],4+am2[o2]]
    sgn=1.0-2.0*sm.float()
    s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(-1)
    return sgn*Ut,top,s8
@torch.no_grad()
def _encode_group_gs(tg,gstab_t,kind):
    """tg [R,G,8] (one 64-group per row): ONE scale per row-group. Returns P,c,s,gsidx[R],gsval[R]."""
    cb=CB102()
    U=cb[SPLIT4D[kind]]
    urms=float(U.square().mean().sqrt())
    R=tg.shape[0]
    tn=torch.sqrt((tg**2).mean(dim=(1,2)))  # [R]
    logt=torch.log(gstab_t)
    target=torch.log((tn/urms).clamp_min(1e-6))
    idx0=torch.argmin((logt[None,:]-target.unsqueeze(-1)).abs(),dim=-1)
    offs=[-16,-8,-4,0,4,8,16] if len(gstab_t)>16 else [-2,-1,0,1,2]
    best_sse=torch.full((R,),float('inf'),device=DEV)
    bP=bc=bs=bi=bg=None
    for off in offs:
        ci=(idx0+off).clamp(0,len(gstab_t)-1)
        gs=gstab_t[ci]
        P,c,s=encode_unit102((tg/gs.view(-1,1,1)).reshape(-1,8),kind)
        P=(P.reshape(tg.shape)*gs.view(-1,1,1))
        sse=((tg-P)**2).sum(dim=(1,2))
        take=sse<best_sse
        if bP is None:
            bP,bc,bs,bi,bg=P.clone(),c.reshape(R,-1).clone(),s.reshape(R,-1).clone(),ci.clone(),gs.clone()
            best_sse=sse.clone()
        else:
            m=take.view(-1,1,1)
            bP=torch.where(m,P,bP); bc=torch.where(take.view(-1,1),c.reshape(R,-1),bc); bs=torch.where(take.view(-1,1),s.reshape(R,-1),bs)
            bi=torch.where(take,ci,bi); bg=torch.where(take,gs,bg); best_sse=torch.where(take,sse,best_sse)
    return bP,bc,bs,bi,bg
@torch.no_grad()
def iter0_initB_102(U_star,H_it,kind,Delta,G=8):
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    L=CQ.block_ldl(H_it,8)
    V=torch.zeros_like(U_star)
    is_gs=kind in ('GScale2006','GScale2069')
    gstab=None
    if is_gs: gstab=torch.tensor(gs_table(kind),dtype=torch.float32,device=DEV)
    GSidx=torch.zeros(M,ng,dtype=torch.int64,device=DEV)
    GSval=torch.ones(M,ng,device=DEV)
    for g in range(ng-1,-1,-1):
        b0=g*G; b1=(g+1)*G; c0=b0*8; c1=b1*8
        t_ext=torch.zeros(M,G,8,device=DEV)
        for gi in range(G):
            b=b0+gi; sl=slice(b*8,(b+1)*8)
            t=U_star[:,sl].clone()
            if c1<N:
                err=U_star[:,c1:]-V[:,c1:]
                t=t+err@L[c1:,b*8:(b+1)*8]
            t_ext[:,gi,:]=t
        if is_gs:
            # two-round gs optimization on t_ext with sequential intra compensation approximated per round
            gsidx_g=None
            Vg=torch.zeros(M,G,8,device=DEV)
            for rnd in range(2):
                Pn,cg_,sg_,gsi,gsv=_encode_group_gs(t_ext,gstab,kind)
                gsidx_g=gsi
                # intra-group LDLQ compensation: re-encode sequentially at fixed gs per group
                Vg2=torch.zeros(M,G,8,device=DEV)
                for gi in range(G-1,-1,-1):
                    t=t_ext[:,gi,:].clone()
                    if gi+1<G:
                        err=(t_ext[:,gi+1:,:]-Vg2[:,gi+1:,:]).reshape(M,-1)
                        t=t+err@L[(b0+gi+1)*8:c1,(b0+gi)*8:(b0+gi+1)*8]
                    Pp,cc,ss=encode_unit102(t/gsv.unsqueeze(-1), kind)
                    Vg2[:,gi,:]=Pp*gsv.unsqueeze(-1)
                Vg=Vg2
                t_ext=Vg.clone() if rnd==0 else t_ext
            GSidx[:,g]=gsidx_g; GSval[:,g]=gstab[gsidx_g]
        else:
            Vg=torch.zeros(M,G,8,device=DEV)
            for gi in range(G-1,-1,-1):
                b=b0+gi
                t=t_ext[:,gi,:].clone()
                if gi+1<G:
                    err=(t_ext[:,gi+1:,:]-Vg[:,gi+1:,:]).reshape(M,-1)
                    t=t+err@L[(b+1)*8:c1,b*8:(b+1)*8]
                Pp,cc,ss=encode_unit102(t/Delta,kind)
                Vg[:,gi,:]=Pp*Delta
        V[:,c0:c1]=Vg.reshape(M,G*8)
    return V,GSidx,GSval,round(time.time()-t00,2)
@torch.no_grad()
def bcd_102(U_star,H_rot,M_rms,h_scale,V0,su_eff,sv,Dc,din,dout,W_hf,blk,kind,Delta,GSidx=None,gstab=None,
            gammas=GAM_R0,P=4,rms_limit=0.335,proactive=True):
    t00=time.time()
    M,N=U_star.shape; nb=N//8; G=8
    V=V0.clone()
    is_gs=GSidx is not None
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,sv,Dc,din,dout,blk,128)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,V_in):
        H_reg=H_rot+gamma*h_scale*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        Gm=(U_star-V_in)@H_reg
        J0=float(-((V_in-U_star)*Gm).sum())
        Vv=V_in.clone(); acc_tot=torch.zeros((),device=DEV)
        Eb_all=Vv.reshape(M,nb,8); Gb_all0=Gm.reshape(M,nb,8)
        cstar_all=Eb_all+torch.einsum('mbi,bij->mbj',Gb_all0,invs)
        for bi in range(nb):
            b=bi*8; g=bi//G
            Eb=Vv[:,b:b+8].clone(); Gb=Gm[:,b:b+8].clone()
            Hbb=H_reg[b:b+8,b:b+8]
            cstar=cstar_all[:,bi]
            if is_gs:
                gs=gstab[GSidx[:,g]]
                Pc,cc,cs=screen102(cstar/gs.unsqueeze(-1),kind,K=32)
                Pc=Pc*gs.unsqueeze(-1).unsqueeze(1) if False else Pc*gs.view(-1,1,1)
            else:
                Pc,cc,cs=screen102(cstar/Delta,kind,K=32)
                Pc=Pc*Delta
            Pc=torch.cat([Pc,Eb.unsqueeze(1)],dim=1)
            dP=Pc-Eb.unsqueeze(1)
            dJ=((dP@Hbb)*dP).sum(-1)-2.0*(dP*Gb.unsqueeze(1)).sum(-1)
            best=dJ.argmin(1); rows=torch.arange(M,device=DEV)
            acc=(dJ[rows,best]<0)
            acc_tot=acc_tot+acc.sum()
            dch=torch.where(acc.unsqueeze(-1),Pc[rows,best]-Eb,torch.zeros_like(Eb))
            Vv[:,b:b+8]=Eb+dch
            Gm[:,b:b+8]-=dch@Hbb
            if b+8<N: Gm[:,b+8:]-=dch@H_reg[b:b+8,b+8:]
        J1=float(-((Vv-U_star)*Gm).sum())
        return Vv,dict(J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))),acc_frac=float(acc_tot)/(M*nb),rms_after=rms_now(Vv),gamma=gamma)
    hist=[]; trig={'revert':0,'fallback':0}
    gam=list(gammas)
    for ps in range(P):
        prev_rms=rms_now(V)
        if proactive and P>=4:
            if ps==2 and prev_rms>rms_limit-0.01:
                gam[2]=max(gam[2],0.14)
                if len(gam)>3: gam[3]=max(gam[3],0.08)
            if ps==3 and prev_rms>rms_limit-0.004:
                gam[3]=max(gam[3],0.15)
        Vn,rec=run_pass(gam[min(ps,len(gam)-1)],V)
        rec['pass_']=ps; rec['prev_rms']=prev_rms
        accept=(rec['rms_after']<=max(rms_limit,prev_rms)) and rec['mono_ok']
        rec['accepted']=bool(accept); hist.append(rec)
        if accept: V=Vn; continue
        trig['revert']+=1; rec['reverted']=True
        Vf,recf=run_pass(gam[min(ps,len(gam)-1)]*1.5,V)
        recf['pass_']=ps; recf['fallback']=True; recf['prev_rms']=prev_rms
        recf['accepted']=bool((recf['rms_after']<=max(rms_limit,prev_rms)) and recf['mono_ok'])
        hist.append(recf)
        if recf['accepted']: V=Vf
        break
    return V,hist,trig,round(time.time()-t00,2)
def pack_codes102(c_np,s_np,kind,M,ng):
    c=c_np.astype(np.int64); s=s_np.astype(np.int64)
    if kind=='Sym8-2048-HT':
        b=(s&1)|(((s>>1)&1)<<1)|(((s>>3)&1)<<2)|(((s>>4)&1)<<3)|(((s>>6)&1)<<4)
        return ((c<<5)|b).astype(np.uint16).reshape(M,ng*8)
    if kind in SPLIT4D and kind not in ('GScale2006','GScale2069'):
        lo=s&7; hi=(s>>4)&7
        return ((c<<6)|lo|(hi<<3)).astype(np.uint16).reshape(M,ng*8)
    raise ValueError(kind)
def pack_gs2006(c_np,s_np,gsidx_np,M,ng):
    """128-bit words: 8x15-bit codes + 8-bit scale at bits 120..127. Returns uint4 words [M,ng,4] uint32."""
    c=c_np.astype(np.uint64).reshape(M,ng,8); s=s_np.astype(np.uint64).reshape(M,ng,8)
    lo3=s&7; hi3=(s>>4)&7
    codes=((c<<6)|lo3|(hi3<<3))
    offs=np.arange(8)*15
    lo64=np.zeros((M,ng),dtype=np.uint64); hi64=np.zeros((M,ng),dtype=np.uint64)
    for b in range(8):
        off=offs[b]; code=codes[:,:,b]
        lo64|=np.where(off<64,code<<(np.minimum(off,63).astype(np.uint64)),np.uint64(0))
        hi64|=np.where((off>0)&(off<64),code>>(np.minimum(64-off,63).astype(np.uint64)),np.uint64(0))
        hi64|=np.where(off>=64,code<<(np.minimum(off-64,63).astype(np.uint64)),np.uint64(0))
    hi64|=(gsidx_np.astype(np.uint64).reshape(M,ng)<<56)
    words=np.stack([lo64&0xFFFFFFFF,(lo64>>32)&0xFFFFFFFF,hi64&0xFFFFFFFF,(hi64>>32)&0xFFFFFFFF],axis=-1).astype(np.uint32)
    return words
@torch.no_grad()
def quantize_102_module(key,Hraw,kind,cap=0.328,mult=1.04):
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,0.65)
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    is_gs=kind in ('GScale2006','GScale2069')
    gstab=None
    if is_gs: gstab=torch.tensor(gs_table(kind),dtype=torch.float32,device=DEV)
    # Delta sweep (skip for GS: group scale absorbs; use Delta=1)
    Delta=1.0
    if not is_gs:
        bestD=None
        for Dcand in (0.8,0.9,1.0,1.1,1.2,1.35):
            Pp,c_,s_=encode_unit102((U/Dcand).reshape(-1,8),kind)
            Vd=(Pp*Dcand).reshape(M,N)
            Wd=decode_U85(Vd,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
            sq=sq_metrics(Whf,Wd,Hraw)['sqnr']
            if bestD is None or sq>bestD[0]: bestD=(sq,Dcand)
            del Wd,Vd,Pp; gc.collect()
        Delta=bestD[1]
    damp_star=None; chosen=None; iter0_rms=None
    for damp in DAMPS:
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V0,GSidx0,GSval0,esec=iter0_initB_102(U,H_it,kind,Delta)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=(V0,GSidx0,GSval0,esec); iter0_rms=r_; break
    if chosen is None:
        damp_star=DAMPS[-1]
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V0,GSidx0,GSval0,esec=iter0_initB_102(U,H_it,kind,Delta)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=(V0,GSidx0,GSval0,esec)
    V0,GSidx,GSval,esec=chosen
    rlim=min(0.348,max(0.335,iter0_rms+0.005))
    V2,hist,trig,bsec=bcd_102(U,ctx['H_rot'],ctx['M_rms'],hs,V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],Whf,4096,kind,Delta,GSidx=GSidx if is_gs else None,gstab=gstab,gammas=GAM_R0,P=4,rms_limit=rlim,proactive=True)
    su_final=su_eff
    H_reg=ctx['H_rot']+GAM_R0[-1]*hs*ctx['M_rms']
    num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
    su_new=(num/den).half().float()
    W0=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
    W1=decode_U85(V2,su_new,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
    refit=False
    if sq_metrics(Whf,W1,Hraw)['sqnr']>sq_metrics(Whf,W0,Hraw)['sqnr'] and rms_rel(W1,Whf)<=rlim:
        su_final=su_new; refit=True
    del W0,W1
    ng=(N//8)//8
    if is_gs:
        Vg=V2.reshape(M,ng,8,8)
        Pp,cc,ss=encode_unit102((Vg/GSval.view(M,ng,1,1)).reshape(-1,8),kind)
        Vrec=(Pp.reshape(M,ng,8,8)*GSval.view(M,ng,1,1)).reshape(M,N)
        codes_c=cc.reshape(M,N//8); codes_s=ss.reshape(M,N//8)
    else:
        Pp,cc,ss=encode_unit102((V2/Delta).reshape(-1,8),kind)
        Vrec=(Pp*Delta).reshape(M,N)
        codes_c=cc.reshape(M,N//8); codes_s=ss.reshape(M,N//8)
    biterr=float((Vrec.float()-V2.float()).abs().max())
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=esec,iter0_rms=round(iter0_rms,4),bcd_sec=bsec,
               bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,
               trig={k:int(v) for k,v in trig.items()},
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4))
    out=dict(W=W_unp.cpu(),tidx=codes_c.cpu(),s8=codes_s.cpu(),gsidx=(GSidx.cpu() if is_gs else None),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),stats=stats,Whf_cpu=Whf)
    del ctx,V0,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out
