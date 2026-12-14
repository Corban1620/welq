"""exp102 Step1 training: Sym8-1024-HT, Sym8-1024-Emp, Sym8-2048-HT, Sym8-512-HT(split4d), E8-Core1024 + G_test eval."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
import train101 as T101
from train101 import fold1024, kmeans
from diag73 import get_w, SRC, DEV
from packed85 import build_ctx85
from fastcore.quantize import bal_H, codebook
WORK=Path('../exp_opt102/work'); RES=Path('../exp_opt102/results')
def fold2048(g):
    u=g.abs().clone()
    # group (0,1,2): b2 = b0^b1 determined; u2 sign chosen so representation parity holds
    for (a,b,c) in [(0,1,2),(3,4,5)]:
        need=((g[:,a]<0)^(g[:,b]<0))
        u[:,c]=torch.where(need==(g[:,c]<0),g[:,c].abs(),-g[:,c].abs())
    need6=(g[:,6]<0)
    u[:,7]=torch.where(need6==(g[:,7]<0),g[:,7].abs(),-g[:,7].abs())
    return u
@torch.no_grad()
def enc2048_top32(X,U,beta=1.0,K=32):
    Ub=U*beta; nrm=(Ub**2).sum(1)
    OC=[];OS=[]
    for s in range(0,X.shape[0],16384):
        xb=X[s:s+16384]
        scr=xb.abs()@Ub.abs().T-0.5*nrm[None,:]
        top=scr.topk(K,dim=1).indices
        Ut=Ub[top]
        a=xb.unsqueeze(1)*Ut; neg=(a<0); aa=a.abs()
        sm=neg.clone()
        # group flips
        for (a0,a1,a2) in [(0,1,2),(3,4,5)]:
            par=neg[:,:,a0]^neg[:,:,a1]^neg[:,:,a2]
            grp=aa[:,:,a0:a2+1]; am=grp.argmin(-1)
            # flip in-place via advanced indexing on [B,K,8]
            B2,K2=xb.shape[0],K
            rows=torch.arange(B2,device=DEV).unsqueeze(1).expand(-1,K2)
            kk=torch.arange(K2,device=DEV).unsqueeze(0).expand(B2,-1)
            sel=par
            sm[rows[sel],kk[sel],a0+am[sel]]=~sm[rows[sel],kk[sel],a0+am[sel]]
        par67=neg[:,:,6]^neg[:,:,7]
        grp=aa[:,:,6:8]; am=grp.argmin(-1)
        rows=torch.arange(xb.shape[0],device=DEV).unsqueeze(1).expand(-1,K); kk=torch.arange(K,device=DEV).unsqueeze(0).expand(xb.shape[0],-1)
        sm[rows[par67],kk[par67],6+am[par67]]=~sm[rows[par67],kk[par67],6+am[par67]]
        sgn=1.0-2.0*sm.float()
        P=sgn*Ut
        d2=((xb.unsqueeze(1)-P)**2).sum(-1)
        bi=d2.argmin(1); rrows=torch.arange(xb.shape[0],device=DEV)
        OC.append(top[rrows,bi]);OS.append(((sm[rrows,bi].to(torch.int64))<<torch.arange(8,device=DEV)).sum(-1))
    return torch.cat(OC),torch.cat(OS)
@torch.no_grad()
def decode2048(c,s8,U,beta=1.0):
    sgn=1.0-2.0*((s8.unsqueeze(-1)>>torch.arange(8,device=DEV))&1).float()
    return sgn*(U[c]*beta)
def main():
    t00=time.time()
    lf=open(RES/'train102.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    torch.manual_seed(42)
    # heavy-tail mixture (75/15/10)
    n1,n2,n3=1500000,300000,200000
    Gmix=torch.cat([torch.randn(n1,8,device=DEV),torch.randn(n2,8,device=DEV)*1.45,torch.randn(n3,8,device=DEV)*2.2])
    templates={}
    for name,K,fold in [('Sym8-1024-HT',1024,fold1024),('Sym8-512-HT',512,fold1024),('Sym8-2048-HT',2048,fold2048)]:
        Xd=fold(Gmix)
        C=kmeans(Xd,K,seed=42,iters=40)
        templates[name]=C.half()
        log(dict(kind='train',config=name,K=K,secs=round(time.time()-t00,1)))
        del Xd,C; torch.cuda.empty_cache()
    del Gmix; torch.cuda.empty_cache()
    # empirical: U blocks from L1 q/gate/down ctx
    print('collecting empirical blocks...',flush=True)
    Cf=codebook().float()
    blocks=[]
    for key,fam in [('model.layers.1.self_attn.q_proj','attn'),('model.layers.1.mlp.gate_proj','mlp'),('model.layers.1.mlp.down_proj','down')]:
        Whf=get_w(SRC,key).float()
        L=int(key.split('.')[2])
        G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        ctx=build_ctx85(Whf,bal_H(G[fam],0.65),Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
        crms=float(Cf.square().mean().sqrt())
        from fastcore.quantize import PROD8
        su_eff=(ctx['su']*crms*PROD8*1.04).half().float()
        U=((ctx['W_rot']/su_eff[:,None]).reshape(-1,8))
        idx=torch.randperm(U.shape[0],device=DEV)[:700000]
        blocks.append(U[idx])
        del Whf,G,ctx,U; gc.collect(); torch.cuda.empty_cache()
    Xemp=fold1024(torch.cat(blocks))
    Cemp=kmeans(Xemp,1024,seed=42,iters=40)
    templates['Sym8-1024-Emp']=Cemp.half()
    log(dict(kind='train',config='Sym8-1024-Emp',K=1024,secs=round(time.time()-t00,1)))
    del blocks,Xemp,Cemp; gc.collect(); torch.cuda.empty_cache()
    # E8-Core1024: E8 points k<=10 folded, norm-stratified 1024
    from sphere79 import LeaderCoder
    coder=LeaderCoder(32)
    pts=[]
    for k in range(11):
        n=int(coder.orbit[k].sum())
        ks=np.full(n,k,dtype=np.int64); ranks=np.arange(n,dtype=np.int64)
        V=coder.decode(ks,ranks).astype(np.float32)
        pts.append(torch.from_numpy(V).to(DEV))
    Pall=torch.cat(pts)
    F=fold1024(Pall)
    # unique rows (fp32 exact keys via view int64 pairs)
    key=torch.cat([F.view(torch.int32)[:,:4].to(torch.int64)&0xffffffff, (F.view(torch.int32)[:,4:].to(torch.int64)&0xffffffff)<<32],dim=1)
    # dedupe via sorting on first key then check
    order=torch.argsort(key[:,0]*1)  # placeholder; use numpy unique on bytes
    Fn=F.cpu().numpy()
    uniq=np.unique(Fn.view(np.uint8).reshape(len(Fn),-1),axis=0,return_index=True)[1]
    Fu=F[torch.from_numpy(np.sort(uniq)).to(DEV)]
    norms=Fu.norm(dim=1)
    sidx=torch.argsort(norms)
    pick=sidx[torch.linspace(0,len(sidx)-1,1024,device=DEV).long()]
    templates['E8-Core1024']=Fu[pick].half()
    log(dict(kind='train',config='E8-Core1024',K=1024,pool=int(len(Fu)),secs=round(time.time()-t00,1)))
    del Pall,F,Fu; gc.collect(); torch.cuda.empty_cache()
    # ---- G_test eval ----
    rng=np.random.default_rng(123)
    Xg=rng.standard_normal((4096,4096)).astype(np.float32)
    Xb=torch.from_numpy(Xg.reshape(-1,8).copy()).to(DEV)
    XRMS=float(Xb.float().square().mean().sqrt())
    sub=Xb[::8]
    def eval_cfg(name,encfn,decfn):
        best=None
        for beta in np.exp(np.linspace(np.log(0.4),np.log(1.4),15)):
            c,s=encfn(sub,float(beta))
            Vh=decfn(c,s,float(beta))
            mse=float(((sub-Vh)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        c,s=encfn(Xb,best[1])
        Vh=decfn(c,s,best[1])
        mse=float(((Xb-Vh)**2).mean())
        sq=10*np.log10(float((Xb**2).mean())/mse)
        return dict(kind='gtest',config=name,sqnr_db=round(float(sq),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),beta_star=round(best[1],4),lut_kb={'Sym8-1024-HT':16.0,'Sym8-1024-Emp':16.0,'Sym8-2048-HT':32.0,'E8-Core1024':16.0,'Sym8-512-HT':8.0}[name])
    def mk_enc(U):
        return lambda X,beta: T101.enc1024_top32(X,U,beta)
    def mk_dec(U):
        def f(c,s,beta):
            sgn=1.0-2.0*((s.unsqueeze(-1)>>torch.arange(8,device=DEV))&1).float()
            return sgn*(U[c]*beta)
        return f
    for name in ['Sym8-1024-HT','Sym8-1024-Emp','E8-Core1024','Sym8-512-HT']:
        U=templates[name].float()
        log(eval_cfg(name,mk_enc(U),mk_dec(U)))
    # 2048 eval + exactness assert vs brute
    U=templates['Sym8-2048-HT'].float()
    log(eval_cfg('Sym8-2048-HT',lambda X,b: enc2048_top32(X,U,b),lambda c,s,b: decode2048(c,s,U,b)))
    # brute assert on 4096
    xs=Xb[:4096]; beta=1.0
    ct,st=enc2048_top32(xs,U,beta)
    # brute points: all templates x 32 patterns
    pats=[]
    for code5 in range(32):
        b0=code5&1;b1=(code5>>1)&1;b2=b0^b1;b3=(code5>>2)&1;b4=(code5>>3)&1;b5=b3^b4;b6=(code5>>4)&1;b7=b6
        pats.append([b0,b1,b2,b3,b4,b5,b6,b7])
    pats=np.array(pats)
    sgnp=(1.0-2.0*pats).astype(np.float32)
    mism=0
    for ss in range(0,4096,512):
        xb=xs[ss:ss+512]
        # points [2048*32,8] = sgnp pattern outer: P[t*32+p] = sgnp[p]*U[t]
        Pall=(torch.from_numpy(sgnp).to(DEV).unsqueeze(0)*U.unsqueeze(1)).reshape(-1,8)*beta
        sc=2*xb@Pall.T-(Pall**2).sum(1)[None,:]
        bi=sc.argmax(1)
        mism+=int((bi//32!=ct[ss:ss+512]).sum())
    log(dict(kind='exactness',config='Sym8-2048-HT',checked=4096,code_mismatch=mism,note='top32-screened vs brute 65536'))
    torch.save(dict(templates={k:v.cpu() for k,v in templates.items()}),str(WORK/'sym8_102.pt'))
    lf.close(); print('TRAIN102 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
