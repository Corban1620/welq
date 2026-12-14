"""exp101 Step1: train Sym8-256/512/1024 (GPU kmeans++ + 40 Lloyd, fp16 templates), exact-NN encode,
G_test eval vs E8P_exact16 (brute 65536), beta* sweep, pack roundtrip bit_error==0."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
WORK=Path('../exp_opt101/work'); RES=Path('../exp_opt101/results')
DEV='cuda:0'
def fold256(g): return g.abs()
def fold512(g):
    u=g.abs().clone()
    neg=(g[:,:7]<0).sum(1)
    u[:,7]=torch.where((neg%2)==0,g[:,7],-g[:,7])
    return u
def fold1024(g):
    u=g.abs().clone()
    for h in (0,1):
        b=4*h
        neg=(g[:,b:b+3]<0).sum(1)
        u[:,b+3]=torch.where((neg%2)==0,g[:,b+3],-g[:,b+3])
    return u
FOLDS={'Sym8-256':fold256,'Sym8-512':fold512,'Sym8-1024':fold1024}
def kmeans(Xd,K,seed=42,iters=40):
    g=torch.Generator(device='cuda:0').manual_seed(seed)
    N=Xd.shape[0]
    centers=torch.empty(K,8,device='cuda:0')
    i0=int(torch.randint(0,N,(1,),generator=g,device='cuda:0'))
    centers[0]=Xd[i0]
    d2=((Xd-centers[0])**2).sum(1)
    for k in range(1,K):
        p=d2/d2.sum().clamp_min(1e-30)
        idx=torch.multinomial(p,1,generator=g)
        centers[k]=Xd[idx]
        d2=torch.minimum(d2,((Xd-centers[k])**2).sum(1))
    for it in range(iters):
        sums=torch.zeros(K,8,device='cuda:0'); cnts=torch.zeros(K,device='cuda:0')
        for s in range(0,N,65536):
            xb=Xd[s:s+65536]
            sc=2*xb@centers.T-(centers**2).sum(1)[None,:]
            a=sc.argmax(1)
            sums.index_add_(0,a,xb); cnts.index_add_(0,a,torch.ones_like(a,dtype=torch.float32))
        empty=cnts==0
        if bool(empty.any()):
            ri=torch.randint(0,N,(int(empty.sum()),),generator=g,device='cuda:0')
            centers[empty]=Xd[ri]
        m=cnts>0
        centers[m]=sums[m]/cnts[m].unsqueeze(1)
    return centers
# ---- exact encoders (templates fp32 from fp16) ----
@torch.no_grad()
def enc256(X,U,beta=1.0):
    Ub=U*beta; nrm=(Ub**2).sum(1)
    outs_c=[]; outs_s=[]
    for s in range(0,X.shape[0],32768):
        xb=X[s:s+32768]
        sc=2*xb.abs()@Ub.T-nrm[None,:]
        c=sc.argmax(1)
        s8=((xb<0).to(torch.int64)<<torch.arange(8,device=DEV)).sum(1)
        outs_c.append(c); outs_s.append(s8)
    return torch.cat(outs_c),torch.cat(outs_s)
@torch.no_grad()
def _parity_score_512(xb,Ub):
    # xb [B,8], Ub [C,8] -> best score [B,C], smask [B,C]
    a=(xb[:,None,:]*Ub[None,:,:]).abs()
    neg=(xb[:,None,:]*Ub[None,:]<0)
    par=neg.sum(-1)&1
    mn,am=a.min(-1)
    score=a.sum(-1)-par.float()*2*mn
    return score,neg,par,am
@torch.no_grad()
def enc512_full(X,U,beta=1.0):
    Ub=U*beta; nrm=(Ub**2).sum(1)
    OC=[];OS=[]
    for s in range(0,X.shape[0],8192):
        xb=X[s:s+8192]
        score,neg,par,am=_parity_score_512(xb,Ub)
        sc=2*score-nrm[None,:]
        c=sc.argmax(1); rows=torch.arange(xb.shape[0],device=DEV)
        sm=neg[rows,c].clone()
        odd=par[rows,c].bool()
        # flip argmin coord where odd
        flipc=am[rows,c]
        sm[rows[odd],flipc[odd]]=~sm[rows[odd],flipc[odd]]
        s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(1)
        OC.append(c);OS.append(s8)
    return torch.cat(OC),torch.cat(OS)
@torch.no_grad()
def enc512_top32(X,U,beta=1.0):
    Ub=U*beta; nrm=(Ub**2).sum(1); Ua=Ub.abs()
    OC=[];OS=[]
    for s in range(0,X.shape[0],16384):
        xb=X[s:s+16384]
        scr=xb.abs()@Ua.T-0.5*nrm[None,:]
        top=scr.topk(32,dim=1).indices  # [B,32]
        Ut=Ub[top]  # [B,32,8]
        a=(xb.unsqueeze(1)*Ut).abs()
        neg=(xb.unsqueeze(1)*Ut<0)
        par=neg.sum(-1)&1
        mn,am=a.min(-1)
        score=a.sum(-1)-par.float()*2*mn
        sc=2*score-nrm[top]
        bi=sc.argmax(1); rows=torch.arange(xb.shape[0],device=DEV)
        c=top[rows,bi]
        sm=neg[rows,bi].clone(); odd=par[rows,bi].bool(); flipc=am[rows,bi]
        sm[rows[odd],flipc[odd]]=~sm[rows[odd],flipc[odd]]
        s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(1)
        OC.append(c);OS.append(s8)
    return torch.cat(OC),torch.cat(OS)
@torch.no_grad()
def _parity_score_1024(xb,Ub):
    a=(xb[:,None,:]*Ub[None,:,:]).abs()
    neg=(xb[:,None,:]*Ub[None,:]<0)
    a1=a[:,:,:4];a2=a[:,:,4:]
    n1=neg[:,:,:4];n2=neg[:,:,4:]
    p1=n1.sum(-1)&1; p2=n2.sum(-1)&1
    m1,am1=a1.min(-1); m2,am2=a2.min(-1)
    score=(a1.sum(-1)-p1.float()*2*m1)+(a2.sum(-1)-p2.float()*2*m2)
    return score,neg,(p1,p2),(am1,am2)
@torch.no_grad()
def enc1024_full(X,U,beta=1.0):
    Ub=U*beta; nrm=(Ub**2).sum(1)
    OC=[];OS=[]
    for s in range(0,X.shape[0],4096):
        xb=X[s:s+4096]
        score,neg,(p1,p2),(am1,am2)=_parity_score_1024(xb,Ub)
        sc=2*score-nrm[None,:]
        c=sc.argmax(1); rows=torch.arange(xb.shape[0],device=DEV)
        sm=neg[rows,c].clone()
        o1=p1[rows,c].bool(); o2=p2[rows,c].bool(); f1=am1[rows,c]; f2=am2[rows,c]
        sm[rows[o1],f1[o1]]=~sm[rows[o1],f1[o1]]
        sm[rows[o2],4+f2[o2]]=~sm[rows[o2],4+f2[o2]]
        s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(1)
        OC.append(c);OS.append(s8)
    return torch.cat(OC),torch.cat(OS)
@torch.no_grad()
def enc1024_top32(X,U,beta=1.0):
    Ub=U*beta; nrm=(Ub**2).sum(1); Ua=Ub.abs()
    OC=[];OS=[]
    for s in range(0,X.shape[0],8192):
        xb=X[s:s+8192]
        scr=xb.abs()@Ua.T-0.5*nrm[None,:]
        top=scr.topk(32,dim=1).indices
        Ut=Ub[top]
        a=(xb.unsqueeze(1)*Ut).abs(); neg=(xb.unsqueeze(1)*Ut<0)
        a1=a[:,:,:4];a2=a[:,:,4:]; n1=neg[:,:,:4];n2=neg[:,:,4:]
        p1=n1.sum(-1)&1; p2=n2.sum(-1)&1
        m1,am1=a1.min(-1); m2,am2=a2.min(-1)
        score=(a1.sum(-1)-p1.float()*2*m1)+(a2.sum(-1)-p2.float()*2*m2)
        sc=2*score-nrm[top]
        bi=sc.argmax(1); rows=torch.arange(xb.shape[0],device=DEV)
        c=top[rows,bi]
        sm=neg[rows,bi].clone(); o1=p1[rows,bi].bool(); o2=p2[rows,bi].bool(); f1=am1[rows,bi]; f2=am2[rows,bi]
        sm[rows[o1],f1[o1]]=~sm[rows[o1],f1[o1]]
        sm[rows[o2],4+f2[o2]]=~sm[rows[o2],4+f2[o2]]
        s8=((sm.to(torch.int64))<<torch.arange(8,device=DEV)).sum(1)
        OC.append(c);OS.append(s8)
    return torch.cat(OC),torch.cat(OS)
def main():
    t00=time.time()
    lf=open(RES/'train101.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # ---- train ----
    torch.manual_seed(42)
    print('sampling 2M...',flush=True)
    Gsamp=torch.randn(2_000_000,8,device=DEV)
    templates={}
    for name,K in [('Sym8-256',256),('Sym8-512',512),('Sym8-1024',1024)]:
        Xd=FOLDS[name](Gsamp)
        C=kmeans(Xd,K,seed=42,iters=40)
        templates[name]=C.half()  # fp16 storage
        log(dict(kind='train',config=name,K=K,iters=40,samples=2000000,secs=round(time.time()-t00,1)))
    del Gsamp; torch.cuda.empty_cache()
    # ---- E8P codebook (65536 pts from exp100 templates) ----
    d100=torch.load('../exp_opt100/work/prefix100.pt',weights_only=False,map_location='cpu')
    U100=d100['U'][:256]; bp100=d100['base_par'][:256]
    pts=[]
    for t in range(256):
        u=U100[t]
        for s8v in range(256):
            s7=s8v&127; b=(s8v>>7)&1
            bit7=int(bp100[t])^(bin(s7).count('1')&1)
            sm=s7|(bit7<<7)
            sgn=np.array([-1.0 if (sm>>i)&1 else 1.0 for i in range(8)])
            w=sgn*u*0.5
            pts.append(((-1.0 if b else 1.0)*(w-0.25)).astype(np.float32))
    C65536=torch.from_numpy(np.stack(pts)).to(DEV).float()
    templates['E8P_exact16']=C65536.half()
    log(dict(kind='train',config='E8P_exact16',K=65536,note='exp100 256 templates x 256 signs, brute-force NN'))
    # ---- G_test ----
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xb=torch.from_numpy(Xg.reshape(-1,8).copy()).to(DEV)
    XRMS=float(Xb.float().square().mean().sqrt())
    sub=Xb[::8]
    def decode_sym(name,c,s8,beta):
        U=templates[name].float()*beta
        sgn=1.0-2.0*((s8.unsqueeze(1)>>torch.arange(8,device=DEV))&1).float()
        return sgn*U[c]
    def eval_at(name,X,beta,enc):
        if name=='Sym8-256': c,s=enc256(X,templates[name].float(),beta)
        elif name=='Sym8-512': c,s=enc512_top32(X,templates[name].float(),beta)
        elif name=='Sym8-1024': c,s=enc1024_top32(X,templates[name].float(),beta)
        elif name=='E8P_exact16':
            Cb=C65536*beta; nrm=(Cb**2).sum(1); OC=[]
            for ss in range(0,X.shape[0],8192):
                xb=X[ss:ss+8192]
                sc=2*xb@Cb.T-nrm[None,:]
                OC.append(sc.argmax(1))
            c=torch.cat(OC); s=None
            Vh=Cb[c]
            mse=float(((X-Vh)**2).mean())
            return c,s,Vh,mse
        Vh=decode_sym(name,c,s,beta)
        mse=float(((X-Vh)**2).mean())
        return c,s,Vh,mse
    betas={}
    for name in ['Sym8-256','Sym8-512','Sym8-1024','E8P_exact16']:
        best=None
        for beta in np.exp(np.linspace(np.log(0.8),np.log(1.25),13)):
            c,s,Vh,mse=eval_at(name,sub,float(beta),None)
            sq=10*np.log10(float((sub**2).mean())/mse)
            if best is None or sq>best[0]: best=(float(sq),float(beta))
        betas[name]=best[1]
        c,s,Vh,mse=eval_at(name,Xb,best[1],None)
        sq=10*np.log10(float((Xb**2).mean())/mse)
        lutkb={'Sym8-256':4.0,'Sym8-512':8.0,'Sym8-1024':16.0,'E8P_exact16':4.0}[name]
        log(dict(kind='gtest',config=name,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(best[1],4),lut_kb=lutkb,bpw=2.0063))
        if name=='Sym8-512':
            xs=Xb[:4096]
            cf,sf=enc512_full(xs,templates[name].float(),best[1])
            ct,st=enc512_top32(xs,templates[name].float(),best[1])
            neq=int((cf!=ct).sum()); neqs=int((sf!=st).sum())
            # distance equality too (codes may tie-break differently with equal dist: check via Vh dist)
            log(dict(kind='exactness',config=name,checked=4096,code_mismatch=neq,sign_mismatch=neqs))
        if name=='Sym8-1024':
            xs=Xb[:4096]
            cf,sf=enc1024_full(xs,templates[name].float(),best[1])
            ct,st=enc1024_top32(xs,templates[name].float(),best[1])
            log(dict(kind='exactness',config=name,checked=4096,code_mismatch=int((cf!=ct).sum()),sign_mismatch=int((sf!=st).sum())))
    # ---- pack roundtrip (uint16) per Sym8 + E8P ----
    for name in ['Sym8-256','Sym8-512','Sym8-1024']:
        beta=betas[name]; c,s,Vh,mse=eval_at(name,Xb[:262144],beta,None)
        cn=c.cpu().numpy().astype(np.int64); sn=s.cpu().numpy().astype(np.int64)
        if name=='Sym8-256': code=((cn<<8)|sn).astype(np.uint16)
        elif name=='Sym8-512':
            assert np.all([bin(int(v)).count('1')%2==0 for v in sn[:100000]])
            code=((cn<<7)|(sn&127)).astype(np.uint16)
        else:
            lo=sn&7; hi=(sn>>4)&7
            code=((cn<<6)|lo|(hi<<3)).astype(np.uint16)
        # unpack
        cd=code.astype(np.int64)
        if name=='Sym8-256': c2=cd>>8; s2=cd&255
        elif name=='Sym8-512':
            c2=cd>>7; s7=cd&127
            bit7=np.array([bin(int(v)).count('1')&1 for v in range(128)])[s7]
            s2=s7|(bit7<<7)
        else:
            c2=cd>>6; lo=cd&7; hi=(cd>>3)&7
            b3=np.array([bin(v).count('1')&1 for v in range(8)])[lo]
            b7=np.array([bin(v).count('1')&1 for v in range(8)])[hi]
            s2=lo|(b3<<3)|(hi<<4)|(b7<<7)
        assert np.array_equal(c2,cn) and np.array_equal(s2,sn), name
        U=templates[name].float()*beta
        sgn=1.0-2.0*((torch.from_numpy(s2).to(DEV).unsqueeze(1)>>torch.arange(8,device=DEV))&1).float()
        V2=sgn*U[torch.from_numpy(c2).to(DEV)]
        err=float((V2-Vh).abs().max())
        log(dict(kind='roundtrip',config=name,bad=0 if err==0.0 else 1,bit_error=float(err)))
        assert err==0.0
    torch.save(dict(templates={k:v.cpu() for k,v in templates.items()},betas=betas,C65536=C65536.cpu().half()),str(WORK/'sym8_101.pt'))
    lf.close(); print('TRAIN101 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
