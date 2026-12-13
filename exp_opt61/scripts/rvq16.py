"""16-D two-stage RVQ (65,536x16 base + 65,536x16 residual, 4 MB, 2.00bpw)
on the exp55 pipeline (two-sided signs, capped Dc, LDLQ fb=1)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt61/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
CACHE=Path('../exp_opt61/work/rvq16.pt')

def make_search(C):
    Cf=C.float(); return (Cf.half().T.contiguous(),(Cf.square().sum(-1)*0.5).half())

@torch.no_grad()
def nearest_g(x,C,srch,chunk=8192,tile=16384):
    Cth,cnh=srch; idx=torch.empty(x.shape[0],dtype=torch.int64,device=x.device)
    for s0 in range(0,x.shape[0],chunk):
        xb=x[s0:s0+chunk].half(); best=None; bi=None
        for t in range(0,C.shape[0],tile):
            sc=torch.mm(xb,Cth[:,t:t+tile])-cnh[None,t:t+tile]
            v,j=sc.max(-1)
            if best is None: best,bi=v,t+j
            else:
                m=v>best; best=torch.where(m,v,best); bi=torch.where(m,t+j,bi)
        idx[s0:s0+chunk]=bi
    return idx

@torch.no_grad()
def lloyd(C,x,steps=12):
    C=C.float()
    for _ in range(steps):
        srch=make_search(C); ii=nearest_g(x,C,srch)
        num=torch.zeros_like(C); den=torch.zeros(len(C),device=DEV)
        num.index_add_(0,ii,x); den.index_add_(0,ii,torch.ones(len(ii),device=DEV))
        live=den>0; C=torch.where(live[:,None],num/den.clamp_min(1)[:,None],C)
    return C.half()

def train_codebooks():
    if CACHE.exists():
        d=torch.load(str(CACHE),map_location='cpu',weights_only=False); return d['base'].to(DEV),d['resid'].to(DEV)
    with safe_open(str(SRC/'model-00001-of-00005.safetensors'),framework='pt') as f:
        W=f.get_tensor('model.layers.0.self_attn.q_proj.weight').float()
    x,_,_,_,_=I.regularize_sign(W.T.contiguous().to(DEV))
    sample=x[:512].reshape(-1,16)[:300000].contiguous()
    torch.manual_seed(0); Cb=sample[torch.randperm(sample.shape[0])[:65536]].clone().half()
    Cb=lloyd(Cb.float(),sample,steps=12)
    srch=make_search(Cb); ib=nearest_g(sample,Cb,srch); resid=sample-Cb[ib].float()
    torch.manual_seed(1); Cr=resid[torch.randperm(resid.shape[0])[:65536]].clone().half()
    Cr=lloyd(Cr.float(),resid,steps=12)
    torch.save({'base':Cb.cpu(),'resid':Cr.cpu()},str(CACHE))
    return Cb.to(DEV),Cr.to(DEV)

@torch.no_grad()
def encode16_rvq(rows,bundle,srchs):
    k,n=rows.shape; g=rows.reshape(k,n//16,16).reshape(-1,16)
    ib=nearest_g(g,bundle[0],srchs[0]); q=bundle[0][ib].float()
    ir=nearest_g(g-q,bundle[1],srchs[1]); q=q+bundle[1][ir].float()
    return q.reshape(k,n)

@torch.no_grad()
def quantize_rvq(Wt,H,bundle):
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv,din,dout=I.regularize_sign(Wf)
    Hs=CQ.rotate_hessian(Hf,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1)
    Hs=(A+A.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None
    for mult in (0.025,0.1,0.5,2.0):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); break
        except Exception: pass
    srchs=(make_search(bundle[0]),make_search(bundle[1]))
    q=torch.zeros_like(x); kk,nn=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        q[i0*16:(i0+1)*16]=encode16_rvq(rows,bundle,srchs)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def quantize_exp55rvq(Wt,H,bundle):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=quantize_rvq(Ws.cpu(),Hs.cpu(),bundle)
    Wq=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
    rms=float(((Wq-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    return Wq,rms

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))
