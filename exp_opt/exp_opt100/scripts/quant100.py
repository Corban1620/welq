"""exp100 torch Prefix8/E8P quantizer core: encode/decode, InitB (LDLQ+rho bisection on sum w<=112),
GH-BCD port (240 roots, width feasibility), module pipeline mirroring fastcore.quantize_sphere8."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed79 import q_e8_fast, R241
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, DAMPS, GAM_R0, codebook
WORK=Path('../exp_opt100/work')
_R241=R241.to(DEV).float()
def _gen_templates():
    def rec(pos,rem,cur,out):
        if pos==8: out.append(tuple(cur)); return
        for u in range(1,22,2):
            if u*u>rem: break
            cur.append(u); rec(pos+1,rem-u*u,cur,out); cur.pop()
    Smax=64
    while True:
        out=[]; rec(0,Smax,[],out)
        if len(out)>=2384: break
        Smax+=16
    out.sort(key=lambda u:(sum(x*x for x in u),u))
    return np.array(out[:2384],dtype=np.int64)
class PrefixCB:
    def __init__(self):
        pt=WORK/'prefix100.pt'
        if pt.exists():
            d=torch.load(str(pt),weights_only=False,map_location='cpu')
            U=d['U']; base_par=d['base_par']; order=d['order']; skeys=d['sorted_keys']
            self.configs={k:dict(counts=tuple(v['counts']),widths=tuple(v['widths']),gpg=v['gpg'],budget=v['budget']) for k,v in d['configs'].items()}
            self.best=d['best']
        else:
            U=_gen_templates(); base_par=((U.sum(1)>>1)&1).astype(np.int64)
            tkey=np.zeros(2384,dtype=np.int64)
            for i in range(8): tkey|=((U[:,i]-1)//2)<<(3*i)
            order=np.argsort(tkey); skeys=tkey[order]
            self.configs={'Prefix8_B':dict(counts=(8,32,128,1024),widths=(11,13,15,18),gpg=8,budget=112)}
            self.best='Prefix8_B'
        self.U=U; self.base_par=base_par
        self.U_t=torch.tensor(U,device=DEV)
        self.bp_t=torch.tensor(base_par,device=DEV)
        self.skeys_t=torch.tensor(skeys,device=DEV)
        self.order_t=torch.tensor(order,device=DEV)
        self.pop128=torch.tensor([bin(v).count('1') for v in range(128)],device=DEV)
    def widths_for(self,cfgname):
        if cfgname=='E8P_FIXED16':
            wa=torch.full((2384,),10**6,dtype=torch.int64,device=DEV); wa[:256]=16; return wa
        cfg=self.configs[cfgname]
        wa=torch.full((2384,),10**6,dtype=torch.int64,device=DEV); b=0
        for c,w in zip(cfg['counts'],cfg['widths']):
            wa[b:b+c]=w; b+=c
        return wa
    def cfg_arrays(self,cfgname):
        cfg=self.configs[cfgname]
        bases=[]; b=0
        for c in cfg['counts']: bases.append(b); b+=c
        return bases,list(cfg['widths']),cfg
_CB=None
def CB():
    global _CB
    if _CB is None: _CB=PrefixCB()
    return _CB
@torch.no_grad()
def encode_prefix_torch(P):
    """P [...,8] float unit shifted-lattice points -> tidx, s8, hit (flat last dims preserved)."""
    cb=CB(); shp=P.shape
    v=P+0.25
    V2=torch.round(2*v).to(torch.int64)
    oc=((V2&1)==1).all(-1); ec=((V2&1)==0).all(-1)
    y=torch.where(oc.unsqueeze(-1),V2,1-V2); u=y.abs()
    key=torch.zeros(V2.shape[:-1],dtype=torch.int64,device=DEV)
    uc=u.clamp(1,15)
    for i in range(8): key=key|(((uc[...,i]-1)//2)<<(3*i))
    pos=torch.searchsorted(cb.skeys_t,key.reshape(-1))
    posc=pos.clamp(max=2383)
    hit=((oc|ec).reshape(-1)&(u.amax(-1)<=15).reshape(-1)&(pos<2384)&(cb.skeys_t[posc]==key.reshape(-1)))
    tidx=torch.where(hit,cb.order_t[posc],torch.full_like(posc,-1))
    s8=torch.zeros(V2.shape[:-1],dtype=torch.int64,device=DEV)
    for i in range(7): s8=s8|(((y[...,i]<0).to(torch.int64))<<i)
    s8=s8|(((~oc).to(torch.int64))<<7)
    return tidx.reshape(shp[:-1]),s8.reshape(shp[:-1]),hit.reshape(shp[:-1])
@torch.no_grad()
def decode_prefix_torch(tidx,s8):
    cb=CB()
    UU=cb.U_t[tidx.clamp(0,2383)].float(); bp=cb.bp_t[tidx.clamp(0,2383)]
    s7=s8&127; bit7=bp^((cb.pop128[s7]&1))
    smask=s7|(bit7<<7)
    bits=((smask.unsqueeze(-1)>>torch.arange(8,device=DEV))&1)
    sgn=(1.0-2.0*bits.float())
    g=torch.where((s8>>7)&1==1,-1.0,1.0)
    return g.unsqueeze(-1)*(sgn*UU*0.5-0.25)
@torch.no_grad()
def nearest_points(Xb,Delta):
    """Xb [...,8], Delta broadcastable [...] -> unit points P (shifted lattice)."""
    P=q_e8_fast(Xb/Delta.unsqueeze(-1)+0.25)-0.25
    return P
@torch.no_grad()
def quantize_initb_prefix(X,cfgname,fixed16=False,chunk_rows=1024,niter=25):
    """Per-group Delta bisection (Euclidean) for kernel streams. X [M,N] cuda fp32."""
    cb=CB(); wa=cb.widths_for(cfgname if not fixed16 else 'E8P_FIXED16')
    cfg=cb.configs[cfgname] if not fixed16 else dict(counts=(256,),widths=(16,),gpg=8,budget=128)
    gpg=cfg['gpg']; budget=cfg['budget']
    M,N=X.shape; nb=N//8; ng=nb//gpg
    Vhat=torch.empty_like(X); TIDX=torch.empty((M,nb),dtype=torch.int64,device=DEV); S8=torch.empty((M,nb),dtype=torch.int64,device=DEV)
    DELTA=torch.empty((M,ng),device=DEV)
    for r0 in range(0,M,chunk_rows):
        r1=min(r0+chunk_rows,M)
        Xc=X[r0:r1]; mm=r1-r0
        Xb=Xc.reshape(mm,ng,gpg,8)
        lo=torch.zeros(mm,ng,device=DEV); hi=torch.full((mm,ng),4.0,device=DEV)
        def feas_of(D):
            P=nearest_points(Xb.reshape(-1,8),D.reshape(-1).repeat_interleave(gpg))
            tidx,s8,hit=encode_prefix_torch(P)
            w=torch.where(hit,wa[tidx.clamp(0,2383)],torch.full_like(tidx,10**6))
            if fixed16: f=(tidx<=255)&hit
            else: f=None
            return P,tidx,s8,hit,w
        for _ in range(6):
            P,tidx,s8,hit,w=feas_of(hi)
            ws=w.reshape(mm,ng,gpg).sum(-1)
            bad=(ws>budget) if not fixed16 else ~(hit.reshape(mm,ng,gpg).all(-1)&(tidx.reshape(mm,ng,gpg)<=255).all(-1))
            if not bool(bad.any()): break
            hi=torch.where(bad,hi*2,hi)
        for _ in range(niter):
            mid=(lo+hi)/2
            P,tidx,s8,hit,w=feas_of(mid)
            ws=w.reshape(mm,ng,gpg).sum(-1)
            if fixed16: feas=hit.reshape(mm,ng,gpg).all(-1)&(tidx.reshape(mm,ng,gpg)<=255).all(-1)&(ws<=budget)
            else: feas=ws<=budget
            hi=torch.where(feas,mid,hi); lo=torch.where(feas,lo,mid)
        P,tidx,s8,hit,w=feas_of(hi)
        Vhat[r0:r1]=(hi.view(mm,ng,1,1)*P.reshape(mm,ng,gpg,8)).reshape(mm,N)
        TIDX[r0:r1]=tidx.reshape(mm,nb); S8[r0:r1]=s8.reshape(mm,nb); DELTA[r0:r1]=hi
        del Xb,P,tidx,s8,hit,w
    return dict(Vhat=Vhat,tidx=TIDX,s8=S8,Delta=DELTA)
def pack_prefix_codes(tidx_np,s8_np,cfgname,M,ng,gpg=8):
    """funnel pack -> uint4 words [M,ng,4] uint32 (x,y,z,w)."""
    cb=CB(); cfg=cb.configs[cfgname]; counts=cfg['counts']
    tier_of=np.zeros(2384,dtype=np.int64); base_of=np.zeros(2384,dtype=np.int64); wa=np.full(2384,10**6,dtype=np.int64)
    b0=0
    for ti,(c,w) in enumerate(zip(counts,cfg['widths'])):
        tier_of[b0:b0+c]=ti; base_of[b0:b0+c]=b0; wa[b0:b0+c]=w; b0+=c
    T=tidx_np.reshape(M,ng*gpg); S=s8_np.reshape(M,ng*gpg)
    tiers=tier_of[T].reshape(M,ng,gpg); local=(T-base_of[T]).reshape(M,ng,gpg)
    codes=((local<<8)|S.reshape(M,ng,gpg)).astype(np.uint64)
    ws=wa[T].reshape(M,ng,gpg).astype(np.int64)
    offs=np.zeros_like(ws); offs[:,:,1:]=np.cumsum(ws[:,:,:-1],axis=2)
    lo64=np.zeros((M,ng),dtype=np.uint64); hi64=np.zeros((M,ng),dtype=np.uint64)
    for b in range(gpg):
        off=offs[:,:,b]; code=codes[:,:,b]
        lo64|=np.where(off<64,code<<(np.minimum(off,63).astype(np.uint64)),np.uint64(0))
        hi64|=np.where((off>0)&(off<64),code>>(np.minimum(64-off,63).astype(np.uint64)),np.uint64(0))
        hi64|=np.where(off>=64,code<<(np.minimum(off-64,63).astype(np.uint64)),np.uint64(0))
    for b in range(gpg):
        hi64|=(tiers[:,:,b].astype(np.uint64)<<(48+2*b))
    words=np.stack([lo64&0xFFFFFFFF,(lo64>>32)&0xFFFFFFFF,hi64&0xFFFFFFFF,(hi64>>32)&0xFFFFFFFF],axis=-1).astype(np.uint32)
    return words
def pack_e8p16_codes(tidx_np,s8_np,M,ng):
    codes=(((tidx_np.astype(np.uint64)<<8)|s8_np.astype(np.uint64)).reshape(M,ng,8))
    words=np.zeros((M,ng,4),dtype=np.uint32)
    for b in range(4):
        words[:,:,b]=(codes[:,:,2*b]|(codes[:,:,2*b+1]<<16)).astype(np.uint32)
    return words
# ---------------- InitB (LDLQ + rho bisection on sum w) ----------------
@torch.no_grad()
def iter0_initB_prefix(U_star,H_it,cfgname,fixed16=False,G=8):
    cb=CB(); wa=cb.widths_for(cfgname if not fixed16 else 'E8P_FIXED16')
    budget=128 if fixed16 else cb.configs[cfgname]['budget']
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    L=CQ.block_ldl(H_it,8)
    V=torch.zeros_like(U_star)
    def Qpts(t): return q_e8_fast(t+0.25)-0.25
    def group_feas(Vg):
        tidx,s8,hit=encode_prefix_torch(Vg.reshape(-1,8))
        w=torch.where(hit,wa[tidx.clamp(0,2383)],torch.full_like(tidx,10**6)).reshape(M,G)
        if fixed16: return (hit.reshape(M,G).all(-1)&(tidx.reshape(M,G)<=255).all(-1))
        return w.sum(-1)<=budget
    overflow_rows=0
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
        def run_intra(rho):
            Vg=torch.zeros(M,G,8,device=DEV)
            for gi in range(G-1,-1,-1):
                b=b0+gi
                t=t_ext[:,gi,:]*rho.view(-1,1)
                if gi+1<G:
                    err=(t_ext[:,gi+1:,:]*rho.view(-1,1,1)-Vg[:,gi+1:,:]).reshape(M,-1)
                    t=t+err@L[(b+1)*8:c1,b*8:(b+1)*8]
                Vg[:,gi,:]=Qpts(t)
            return Vg
        rho=torch.ones(M,device=DEV)
        Vg=run_intra(rho)
        feas=group_feas(Vg)
        overflow_rows+=int((~feas).sum())
        if not bool(feas.all()):
            lo=torch.zeros(M,device=DEV); hi=torch.ones(M,device=DEV)
            lo=torch.where(feas,torch.ones(M,device=DEV),lo); hi=torch.where(feas,torch.ones(M,device=DEV),hi)
            for _ in range(8):
                mid=(lo+hi)/2
                Vg2=run_intra(mid)
                f2=group_feas(Vg2)
                lo=torch.where(f2,mid,lo); hi=torch.where(f2,hi,mid)
            Vg=run_intra(lo)
        V[:,c0:c1]=Vg.reshape(M,G*8)
    tidx,s8,hit=encode_prefix_torch(V.reshape(-1,8))
    w_cur=torch.where(hit,wa[tidx.clamp(0,2383)],torch.full_like(tidx,10**6)).reshape(M,nb)
    return V,tidx.reshape(M,nb),s8.reshape(M,nb),w_cur,overflow_rows/(M*ng),round(time.time()-t00,2)
# ---------------- BCD-prefix (240-root GH-BCD port, width feasibility) ----------------
@torch.no_grad()
def _score240_prefix(Eb,Gb,Hbb,v0,w_others,wa,budget,fixed16):
    M=Eb.shape[0]
    cand=(v0.unsqueeze(1)+_R241.unsqueeze(0)).reshape(-1,8)
    tidx_c,s8_c,hit_c=encode_prefix_torch(cand)
    tidx_c=tidx_c.reshape(M,241); s8_c=s8_c.reshape(M,241); hit_c=hit_c.reshape(M,241)
    w_c=torch.where(hit_c,wa[tidx_c.clamp(0,2383)],torch.full_like(tidx_c,10**6))
    a0=(v0-Eb)@Hbb-Gb
    dot_r=a0@_R241.T
    q_root=((_R241@Hbb)*_R241).sum(-1)
    delta=q_root[None,:]+2.0*dot_r
    if fixed16: feas=hit_c&(tidx_c<=255)
    else: feas=hit_c&((w_others[:,None].int()+w_c.int())<=budget)
    scores=torch.where(feas,delta,torch.full_like(delta,float('inf')))
    best_r=scores.argmin(1)
    v_best=v0+_R241[best_r]
    w_best=w_c.gather(1,best_r.unsqueeze(1)).squeeze(1)
    tidx_best=tidx_c.gather(1,best_r.unsqueeze(1)).squeeze(1)
    s8_best=s8_c.gather(1,best_r.unsqueeze(1)).squeeze(1)
    feas_best=feas.gather(1,best_r.unsqueeze(1)).squeeze(1)
    dc=v_best-Eb
    dJ=-2.0*(dc*Gb).sum(-1)+((dc@Hbb)*dc).sum(-1)
    dJ=torch.where(feas_best,dJ,torch.full_like(dJ,float('inf')))
    return v_best,w_best,tidx_best,s8_best,dJ
@torch.no_grad()
def _shrink_prefix(cstar,Eb,wleft,wa,budget,fixed16):
    def Qpts(t): return q_e8_fast(t+0.25)-0.25
    v=Qpts(cstar)
    def widths_of(vv):
        tidx,s8,hit=encode_prefix_torch(vv.reshape(-1,8))
        w=torch.where(hit,wa[tidx.clamp(0,2383)],torch.full_like(tidx,10**6))
        if fixed16: w=torch.where(hit&(tidx<=255),w,torch.full_like(w,10**6))
        return w.reshape(vv.shape[:-1])
    cs=cstar; w=widths_of(v)
    for f0 in (0.98,0.94):
        over=w>wleft
        cs=torch.where(over.unsqueeze(-1),cs*f0,cs)
        v=torch.where(over.unsqueeze(-1),Qpts(cs),v)
        w=widths_of(v)
    v=torch.where((w>wleft).unsqueeze(-1),Eb,v)
    return v
@torch.no_grad()
def bcd_prefix(U_star,W_rot,H_rot,M_rms,h_scale,V0,w_cur0,su_eff,sv,Dc,din,dout,W_hf,blk,cfgname,fixed16=False,
               gammas=GAM_R0,P=4,local_last=True,rms_limit=0.335,S=32,proactive=True):
    cb=CB(); wa=cb.widths_for(cfgname if not fixed16 else 'E8P_FIXED16')
    budget=128 if fixed16 else cb.configs[cfgname]['budget']
    G=8
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    V=V0.clone(); w_cur=w_cur0.clone()
    group_w=w_cur.reshape(M,ng,G).sum(-1).to(torch.int64)
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,sv,Dc,din,dout,blk,128)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,local,V_in,w_in,gw_in):
        H_reg=H_rot+gamma*h_scale*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        Gm=(U_star-V_in)@H_reg
        J0=float(-((V_in-U_star)*Gm).sum())
        Vv=V_in.clone(); ww=w_in.clone(); gw=gw_in.clone(); acc_tot=torch.zeros((),device=DEV)
        for sb in range(0,nb,S):
            se=min(sb+S,nb); c0,c1=sb*8,se*8
            Gtile=Gm[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
            if not local:
                Eb_all=Vv[:,c0:c1].reshape(M,se-sb,8)
                Gb_all0=Gtile.reshape(M,se-sb,8)
                invs_sb=invs[sb:se]
                cstar_all=Eb_all+torch.einsum('msi,sij->msj',Gb_all0,invs_sb)
                gidx=torch.arange(sb,se,device=DEV)//G
                wleft_all=(budget-(gw[:,gidx]-ww[:,sb:se])).clamp_min(0)
                v0_all=_shrink_prefix(cstar_all.reshape(-1,8),Eb_all.reshape(-1,8),wleft_all.reshape(-1),wa,budget,fixed16).reshape(M,se-sb,8)
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8; g=bi//G
                Eb=Vv[:,b:b+8].clone(); Gb=Gtile[:,jj*8:jj*8+8].clone()
                Hbb=H_reg[b:b+8,b:b+8]
                w_others=(gw[:,g]-ww[:,bi]).to(torch.int64)
                if local: v0=Eb
                else: v0=v0_all[:,jj,:]
                v_best,w_best,tidx_best,s8_best,dJ=_score240_prefix(Eb,Gb,Hbb,v0,w_others,wa,budget,fixed16)
                acc=(dJ<0)&torch.isfinite(dJ)
                acc_tot=acc_tot+acc.sum()
                dch=torch.where(acc.view(-1,1),v_best-Eb,torch.zeros_like(Eb))
                w_old=ww[:,bi].clone()
                Vv[:,b:b+8]=Vv[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch
                ww[:,bi]=torch.where(acc,w_best,ww[:,bi])
                gw[:,g]=gw[:,g]+torch.where(acc,w_best-w_old,torch.zeros_like(w_best))
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            Gm-=Dtile@H_reg[c0:c1,:]
        J1=float(-((Vv-U_star)*Gm).sum())
        return Vv,ww,gw,dict(J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))),acc_frac=float(acc_tot)/(M*nb),rms_after=rms_now(Vv),gamma=gamma,local=bool(local))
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
        local=bool(local_last and ps==P-1)
        V_new,w_new,gw_new,rec=run_pass(gam[min(ps,len(gam)-1)],local,V,w_cur,group_w)
        rec['pass_']=ps; rec['prev_rms']=prev_rms
        accept=(rec['rms_after']<=max(rms_limit,prev_rms)) and rec['mono_ok']
        rec['accepted']=bool(accept); hist.append(rec)
        if accept:
            V,w_cur,group_w=V_new,w_new,gw_new; continue
        trig['revert']+=1; rec['reverted']=True
        trig['fallback']+=1
        Vf,wf,gwf,recf=run_pass(gam[min(ps,len(gam)-1)]*1.5,True,V,w_cur,group_w)
        recf['pass_']=ps; recf['fallback']=True; recf['prev_rms']=prev_rms
        recf['accepted']=bool((recf['rms_after']<=max(rms_limit,prev_rms)) and recf['mono_ok'])
        hist.append(recf)
        if recf['accepted']: V,w_cur,group_w=Vf,wf,gwf
        break
    return V,w_cur,hist,trig,round(time.time()-t00,2)
# ---------------- module pipeline ----------------
@torch.no_grad()
def quantize_prefix_module(key,Hraw,cfgname,fixed16=False,cap=0.328,mult=1.04):
    cb=CB()
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,0.65)
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    damp_star=None; chosen=None; iter0_rms=None
    for damp in DAMPS:
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V,kc_t,kc_s,wc,ovf,esec=iter0_initB_prefix(U,H_it,cfgname,fixed16=fixed16)
        Wd=decode_U85(V,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=(V,kc_t,kc_s,wc,ovf,esec); iter0_rms=r_; break
    if chosen is None:
        damp_star=DAMPS[-1]
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V,kc_t,kc_s,wc,ovf,esec=iter0_initB_prefix(U,H_it,cfgname,fixed16=fixed16)
        Wd=decode_U85(V,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=(V,kc_t,kc_s,wc,ovf,esec)
    V0,tidx0,s80,w0,ovf,esec=chosen
    rlim=min(0.348,max(0.335,iter0_rms+0.005))
    t_bcd=time.time()
    V2,w2,hist,trig,bsec=bcd_prefix(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V0,w0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],Whf,4096,cfgname,fixed16=fixed16,gammas=GAM_R0,P=4,local_last=True,rms_limit=rlim,proactive=True)
    bcd_sec=round(time.time()-t_bcd,2)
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
    tidx,s8,hit=encode_prefix_torch(V2.reshape(-1,8))
    tidx=tidx.reshape(M,N//8); s8=s8.reshape(M,N//8); hit=hit.reshape(M,N//8)
    assert bool(hit.all()), f'{key} encode hit fail'
    Vrec=decode_prefix_torch(tidx,s8).reshape(M,N)
    biterr=float((Vrec.float()-V2.float()).abs().max())
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(damp_star=damp_star,iter0_s=esec,iter0_rms=round(iter0_rms,4),overflow=round(float(ovf),3),
               bcd_sec=bcd_sec,bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,
               trig={k:int(v) for k,v in trig.items()},
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4))
    out=dict(W=W_unp.cpu(),tidx=tidx.cpu(),s8=s8.cpu(),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),stats=stats,Whf_cpu=Whf)
    del ctx,V0,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out
