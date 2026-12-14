"""exp101 Sym8 quantizer core: exact/screened NN encode, decode, stream quantize, InitB-LDLQ + Sym8-BCD module pipeline."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, DAMPS, GAM_R0, codebook
import train101 as T101
WORK=Path('../exp_opt101/work')
_CB=None
def CB101():
    global _CB
    if _CB is None:
        d=torch.load(str(WORK/'sym8_101.pt'),weights_only=False,map_location='cpu')
        _CB=dict(templates={k:v.to(DEV).float() for k,v in d['templates'].items()},
                 betas=d['betas'],C65536=d['C65536'].to(DEV).float())
        _CB['U100']=torch.tensor(np.array(torch.load('../exp_opt100/work/prefix100.pt',weights_only=False,map_location='cpu')['U'][:256]),device=DEV)
        _CB['bp100']=torch.tensor(np.array(torch.load('../exp_opt100/work/prefix100.pt',weights_only=False,map_location='cpu')['base_par'][:256]),device=DEV)
    return _CB
@torch.no_grad()
def encode_unit(Xb,kind):
    """Xb [...,8] unit-space targets -> (points_unit, c, s8raw). s8raw = smask (8 sign bits)."""
    cb=CB101()
    shp=Xb.shape; X=Xb.reshape(-1,8)
    if kind=='Sym8-256':
        c,s=T101.enc256(X,cb['templates']['Sym8-256'],1.0)
        U=cb['templates']['Sym8-256']
    elif kind=='Sym8-512':
        c,s=T101.enc512_top32(X,cb['templates']['Sym8-512'],1.0)
        U=cb['templates']['Sym8-512']
    elif kind=='Sym8-1024':
        c,s=T101.enc1024_top32(X,cb['templates']['Sym8-1024'],1.0)
        U=cb['templates']['Sym8-1024']
    elif kind=='E8P':
        c,s,Vh=_e8p_encode(X,1.0)
        return Vh.reshape(shp),c.reshape(shp[:-1]),s.reshape(shp[:-1])
    else: raise ValueError(kind)
    sgn=1.0-2.0*((s.unsqueeze(1)>>torch.arange(8,device=DEV))&1).float()
    P=sgn*U[c]
    return P.reshape(shp),c.reshape(shp[:-1]),s.reshape(shp[:-1])
@torch.no_grad()
def _e8p_encode(X,beta):
    """Exact NN over 65536 E8P points via per-template parity-constrained scoring (chunked GEMM over templates)."""
    cb=CB101(); U100=cb['U100'].float(); bp=cb['bp100']
    # Build per-template best over (g, s7): score(c) for point p=g*(s*u/2-0.25): dist^2 = ||x||^2 -2 x.p + ||p||^2
    # x.p = g*(0.5*sum_i s_i x_i u_i - 0.25*sum x_i); ||p||^2 = sum(u^2)/4 -0.5*g*sum_i s_i u_i*0.5... expand: p_i=g*(s_i u_i/2-0.25); p_i^2 = u_i^2/4 -0.25*s_i*u_i + 0.0625 (g^2=1)
    # => maximize over (g,s): g*(0.5*sum s_i x_i u_i - 0.25*sum x) - 0.5*(sum u^2/4 -0.25*sum s_i u_i + 0.5)
    # s7 free (bits 0..6 = neg flags), s_7 determined: bit7 = bp ^ popc(s7bits); s_7 = -1 if bit7 else +1.
    OC=[];OS=[];OV=[]
    C=cb['C65536']*beta
    nrm=(C**2).sum(1)
    for ss in range(0,X.shape[0],8192):
        xb=X[ss:ss+8192]
        sc=2*xb@C.T-nrm[None,:]
        idx=sc.argmax(1)
        OC.append(idx//256); OS.append(idx%256); OV.append(C[idx])
    return torch.cat(OC),torch.cat(OS),torch.cat(OV)
@torch.no_grad()
def decode_unit(c,s8raw,kind):
    cb=CB101()
    if kind=='E8P':
        idx=c*256+s8raw
        return cb['C65536'][idx] if False else _e8p_points(c,s8raw)
    U=cb['templates'][kind]
    sgn=1.0-2.0*((s8raw.unsqueeze(-1)>>torch.arange(8,device=DEV))&1).float()
    return sgn*U[c]
@torch.no_grad()
def _e8p_points(c,s8raw):
    cb=CB101(); U100=cb['U100'].float(); bp=cb['bp100']
    u=U100[c]; s7=s8raw&127; b=(s8raw>>7)&1
    pop=torch.tensor([bin(v).count('1') for v in range(128)],device=DEV)
    bit7=bp[c]^(pop[s7]&1)
    sm=s7|(bit7<<7)
    sgn=1.0-2.0*((sm.unsqueeze(-1)>>torch.arange(8,device=DEV))&1).float()
    g=torch.where(b==1,-1.0,1.0).unsqueeze(-1)
    return g*(sgn*u*0.5-0.25)
def pack_codes(c_np,s_np,kind,M,ng):
    if kind=='Sym8-256': code=((c_np.astype(np.int64)<<8)|s_np.astype(np.int64))
    elif kind=='Sym8-512': code=((c_np.astype(np.int64)<<7)|(s_np.astype(np.int64)&127))
    elif kind=='Sym8-1024':
        s=s_np.astype(np.int64); code=((c_np.astype(np.int64)<<6)|(s&7)|(((s>>4)&7)<<3))
    elif kind=='E8P': code=((c_np.astype(np.int64)<<8)|s_np.astype(np.int64))
    return code.astype(np.uint16).reshape(M,ng*8)
@torch.no_grad()
def quantize_stream_V(V,kind,chunk_rows=512):
    """Beta sweep (subsample) + full encode for kernel streams. V [M,N] cuda."""
    M,N=V.shape; nb=N//8
    Xb=V.reshape(-1,8); sub=Xb[::8]
    best=None
    for beta in np.exp(np.linspace(np.log(0.3),np.log(1.6),15)):
        P,c,s=encode_unit(sub/beta,kind) if kind!='E8P' else (None,None,None)
        if kind=='E8P':
            cc,ss,Vh=_e8p_encode(sub/float(beta),float(beta)); P=Vh/float(beta)
        else:
            P=P*1.0
        Vh=(P*float(beta))
        mse=float(((sub-Vh)**2).mean())
        if best is None or mse<best[0]: best=(mse,float(beta))
    beta=best[1]
    Vhat=torch.empty_like(V); Call=torch.empty((M,nb),dtype=torch.int64,device=DEV); Sall=torch.empty((M,nb),dtype=torch.int64,device=DEV)
    for r0 in range(0,M,chunk_rows):
        r1=min(r0+chunk_rows,M)
        Xc=V[r0:r1].reshape(-1,8)
        if kind=='E8P':
            cc,ss,Vh=_e8p_encode(Xc/beta,beta)
            Vh=Vh  # _e8p_encode returns beta-scaled points already (C*beta)
            Sall[r0:r1]=ss.reshape(r1-r0,nb); Call[r0:r1]=cc.reshape(r1-r0,nb); Vhat[r0:r1]=Vh.reshape(r1-r0,N)
        else:
            P,c,s=encode_unit(Xc/beta,kind)
            Vhat[r0:r1]=(P*beta).reshape(r1-r0,N); Call[r0:r1]=c.reshape(r1-r0,nb); Sall[r0:r1]=s.reshape(r1-r0,nb)
    return dict(Vhat=Vhat,tidx=Call,s8=Sall,beta=beta)
# ---------------- screening candidates for BCD ----------------
@torch.no_grad()
def screen_candidates(y,kind,K=32):
    """y [M,8] unit targets -> points [M,K,8], c [M,K], s8 [M,K] (exact per-template signs)."""
    cb=CB101(); M=y.shape[0]
    if kind=='E8P':
        C=cb['C65536']; nrm=(C**2).sum(1)
        sc=2*y@C.T-nrm[None,:]
        top=sc.topk(K,dim=1).indices
        return C[top],top//256,top%256
    U=cb['templates'][kind]
    if kind=='Sym8-256':
        sc=2*y.abs()@U.T-(U**2).sum(1)[None,:]
        top=sc.topk(K,dim=1).indices
        Ut=U[top]  # [M,K,8]
        sgn=torch.sign(y).unsqueeze(1)
        P=sgn*Ut
        s8=((y<0).to(torch.int64)<<torch.arange(8,device=DEV)).sum(1).unsqueeze(1).expand(-1,K)
        return P,top,s8
    # 512 / 1024: screen then exact parity signs per candidate
    scr=y.abs()@U.abs().T-0.5*(U**2).sum(1)[None,:]
    top=scr.topk(K,dim=1).indices
    Ut=U[top]
    a=(y.unsqueeze(1)*Ut); neg=(a<0); aa=a.abs()
    if kind=='Sym8-512':
        par=neg.sum(-1)&1; mn,am=aa.min(-1)
        sm=neg.clone()
        rows=torch.arange(M,device=DEV).unsqueeze(1).expand(-1,K)
        odd=par.bool()
        sm[rows[odd],torch.arange(K,device=DEV).unsqueeze(0).expand(M,-1)[odd],am[odd]]=~sm[rows[odd],torch.arange(K,device=DEV).unsqueeze(0).expand(M,-1)[odd],am[odd]]
        sgn=1.0-2.0*sm.float()
        s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(-1)
        return sgn*Ut,top,s8
    else:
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
# ---------------- InitB LDLQ ----------------
@torch.no_grad()
def iter0_initB_sym(U_star,H_it,kind,Delta,G=8):
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    L=CQ.block_ldl(H_it,8)
    V=torch.zeros_like(U_star)
    def Q(t):
        P,c,s=encode_unit(t/Delta,kind)
        return P*Delta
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
        Vg=torch.zeros(M,G,8,device=DEV)
        for gi in range(G-1,-1,-1):
            b=b0+gi
            t=t_ext[:,gi,:].clone()
            if gi+1<G:
                err=(t_ext[:,gi+1:,:]-Vg[:,gi+1:,:]).reshape(M,-1)
                t=t+err@L[(b+1)*8:c1,b*8:(b+1)*8]
            Vg[:,gi,:]=Q(t)
        V[:,c0:c1]=Vg.reshape(M,G*8)
    return V,round(time.time()-t00,2)
# ---------------- Sym8-BCD ----------------
@torch.no_grad()
def bcd_sym(U_star,H_rot,M_rms,h_scale,V0,su_eff,sv,Dc,din,dout,W_hf,blk,kind,Delta,
            gammas=GAM_R0,P=4,rms_limit=0.335,proactive=True):
    t00=time.time()
    M,N=U_star.shape; nb=N//8; G=8; ng=nb//G
    V=V0.clone()
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,sv,Dc,din,dout,blk,128)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,V_in):
        H_reg=H_rot+gamma*h_scale*M_rms
        Gm=(U_star-V_in)@H_reg
        J0=float(-((V_in-U_star)*Gm).sum())
        Vv=V_in.clone(); acc_tot=torch.zeros((),device=DEV)
        for b in range(0,N,8):
            Eb=Vv[:,b:b+8].clone(); Gb=Gm[:,b:b+8].clone()
            Hbb=H_reg[b:b+8,b:b+8]
            hb=Hbb.diagonal().mean().clamp_min(1e-12)
            y=Eb-Gb/hb
            Pc,cc,cs=screen_candidates(y/Delta,kind,K=32)
            Pc=Pc*Delta
            Pc=torch.cat([Pc,Eb.unsqueeze(1)],dim=1)
            dP=Pc-Eb.unsqueeze(1)
            dJ=((dP@Hbb)*dP).sum(-1)-2.0*(dP*Gb.unsqueeze(1)).sum(-1)
            best=dJ.argmin(1); rows=torch.arange(M,device=DEV)
            dbest=dJ[rows,best]
            acc=(dbest<0)
            acc_tot=acc_tot+acc.sum()
            dch=torch.where(acc.unsqueeze(-1),Pc[rows,best]-Eb,torch.zeros_like(Eb))
            Vv[:,b:b+8]=Eb+dch
            Gm[:,b:b+8]-=dch@Hbb
            # cross terms to later blocks handled by full Gm recompute avoidance: update all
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
# ---------------- module pipeline ----------------
@torch.no_grad()
def quantize_sym_module(key,Hraw,kind,cap=0.328,mult=1.04):
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,0.65)
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    # Delta* sweep (Euclidean encode, H-metric via decode)
    bestD=None
    for Delta in (0.85,0.925,1.0,1.075,1.15):
        Pp,c_,s_=encode_unit((U/Delta).reshape(-1,8),kind)
        Vd=(Pp*Delta).reshape(M,N)
        Wd=decode_U85(Vd,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        sq=sq_metrics(Whf,Wd,Hraw)['sqnr']
        if bestD is None or sq>bestD[0]: bestD=(sq,Delta)
        del Wd,Vd,Pp
    Delta=bestD[1]
    damp_star=None; chosen=None; iter0_rms=None
    t_it=time.time()
    for damp in DAMPS:
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V0,esec=iter0_initB_sym(U,H_it,kind,Delta)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=(V0,esec); iter0_rms=r_; break
    if chosen is None:
        damp_star=DAMPS[-1]
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V0,esec=iter0_initB_sym(U,H_it,kind,Delta)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=(V0,esec)
    V0,esec=chosen
    rlim=min(0.348,max(0.335,iter0_rms+0.005))
    V2,hist,trig,bsec=bcd_sym(U,ctx['H_rot'],ctx['M_rms'],hs,V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],Whf,4096,kind,Delta,gammas=GAM_R0,P=4,rms_limit=rlim,proactive=True)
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
    Pp,codes_c,codes_s=encode_unit((V2/Delta).reshape(-1,8),kind)
    Vrec=(Pp*Delta).reshape(M,N)
    biterr=float((Vrec.float()-V2.float()).abs().max())
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=esec,iter0_rms=round(iter0_rms,4),bcd_sec=bsec,
               bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,
               trig={k:int(v) for k,v in trig.items()},
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4))
    out=dict(W=W_unp.cpu(),tidx=codes_c.reshape(M,N//8).cpu(),s8=codes_s.reshape(M,N//8).cpu(),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),stats=stats,Whf_cpu=Whf)
    del ctx,V0,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out
