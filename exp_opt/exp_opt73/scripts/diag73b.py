"""exp73 Part 2b: L0 k_proj deep dive.
Tests whether LDLQ damping base floor (1e-2 in diag60.quantize_incoh_mode) crushes
feedback on L0k whose H diag mean ~1e-4; forced ladder mults; no-refit; Dc alpha 0.5;
plain exp38 engine; high-gamma multipass BCD with larger probe/K on best iter0."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt73/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, diag60 as D60, incoh as I
from diag73 import sq_metrics, get_w, SRC, DEV
from fastbcd66 import build_balanced_ivf
from fastbcd71 import bcd_v71
from cslq import quantize as CQ
from welq4_engine import refit_gpu
from pathlib import Path
WORK=Path('../exp_opt73/work'); RES=Path('../exp_opt73/results')
KEY='model.layers.0.self_attn.k_proj'

@torch.no_grad()
def incoh_custom(Wt,H,C,base_floor=1e-2,force_mult=None,refit=True):
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv,din,dout=I.regularize_sign(Wf)
    Hs=CQ.rotate_hessian(Hf,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1)
    Hs=(A+A.T)/2
    diagmean=float(Hs.diag().mean())
    base=max(diagmean,base_floor); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None; used=None
    ladder=(force_mult,) if force_mult is not None else (0.025,0.1,0.5,2.0)
    for mult in ladder:
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); used=mult; break
        except Exception: pass
    if L is None: raise RuntimeError('ldl all fail')
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,nn=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        q[i0*16:(i0+1)*16]=S8.encode8(rows,C,srch)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    info=dict(diagmean_Hs=diagmean,base=base,mult_used=used)
    if refit:
        Hd=Hf+eye*0.025*Hf.diag().mean()
        y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
        info['refit']=True
    else: info['refit']=False
    return y.cpu(),info

def exp55_custom(Wt,H,C,cap=15.0,alpha=0.25,base_floor=1e-2,force_mult=None,refit=True):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**alpha).clamp(max=float(cap))
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs,info=incoh_custom(Ws.cpu(),Hs.cpu(),C,base_floor=base_floor,force_mult=force_mult,refit=refit)
    Wq=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
    return Wq,info

def main():
    t00=time.time()
    grams=torch.load(str(WORK/'grams73.pt'),weights_only=False)
    Hc=grams[KEY]['Hcal']; He=grams[KEY]['Heval']
    C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    Whf=get_w(SRC,KEY).float(); Wt=Whf.T.contiguous()
    lf=open(RES/'diag73b.jsonl','a')
    done={(json.loads(l)['variant']) for l in open(RES/'diag73b.jsonl')} if (RES/'diag73b.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['variant'],'%.0fs'%(time.time()-t00),flush=True)
    iters={}
    def run_iter(name,fn):
        if name in done: return
        t=time.time()
        try: W0,info=fn()
        except Exception as e: log(dict(variant=name,error=repr(e))); return
        rec=dict(variant=name,info=info,sec=round(time.time()-t,1),
                 cal=sq_metrics(Whf,W0.T.contiguous(),Hc),evl=sq_metrics(Whf,W0.T.contiguous(),He))
        log(rec); iters[name]=W0
        torch.save(W0.to(torch.bfloat16),str(WORK/f'iter0_{name}.pt'))
    run_iter('bfloor0_ladder',lambda: exp55_custom(Wt,Hc,C,base_floor=0.0))
    run_iter('bfloor0_mult0025',lambda: exp55_custom(Wt,Hc,C,base_floor=0.0,force_mult=0.025))
    run_iter('bfloor0_mult01',lambda: exp55_custom(Wt,Hc,C,base_floor=0.0,force_mult=0.1))
    run_iter('bfloor0_mult05',lambda: exp55_custom(Wt,Hc,C,base_floor=0.0,force_mult=0.5))
    run_iter('cap15_norefit',lambda: exp55_custom(Wt,Hc,C,refit=False))
    run_iter('alpha05_cap15',lambda: exp55_custom(Wt,Hc,C,alpha=0.5))
    def plain():
        Wq=S8.quantize_engine(Wt,Hc,C,fb=1.0,dev=DEV)
        return (Wq.cpu() if torch.is_tensor(Wq) else Wq),{'plain_exp38_engine':True}
    run_iter('plain_engine',plain)
    for name in ['bfloor0_ladder','bfloor0_mult0025','bfloor0_mult01','cap15_norefit','alpha05_cap15','plain_engine']:
        p=WORK/f'iter0_{name}.pt'
        if p.exists() and name not in iters: iters[name]=torch.load(str(p),weights_only=True).float()
    # BCD variants: on bfloor0_mult0025 (or ladder) and cap15; high-gamma + big-probe
    def run_bcd(vname,W0,gammas,P,nprobes,rlim,K=32):
        if vname in done: return
        rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
        t=time.time()
        Wb,trig=bcd_v71(Whf.to(DEV),W0.T.contiguous().to(DEV),Hc.float().to(DEV),C,ivf,gammas=gammas,nprobes=nprobes,P=P,rms_limit=rlim,K=K)
        Wb=Wb.cpu().float(); Wbb=Wb.to(torch.bfloat16).float()
        tag=f'0_k_{vname}'; torch.save(Wb.to(torch.bfloat16),str(WORK/f'cand_{tag}.pt'))
        log(dict(variant=vname,gammas=list(gammas),P=P,nprobes=list(nprobes),rlim=rlim,K=K,trig=trig,sec=round(time.time()-t,1),
                 fp32=dict(cal=sq_metrics(Whf,Wb,Hc),evl=sq_metrics(Whf,Wb,He)),
                 bf16=dict(cal=sq_metrics(Whf,Wbb,Hc),evl=sq_metrics(Whf,Wbb,He))))
    base_src='bfloor0_mult0025' if 'bfloor0_mult0025' in iters else 'bfloor0_ladder'
    if base_src in iters:
        run_bcd(f'bcd_std_{base_src}',iters[base_src],(0.40,0.20,0.10,0.05),4,(3,2,2),0.335)
        run_bcd(f'bcd_higamma_{base_src}',iters[base_src],(0.8,0.6,0.4,0.3),4,(3,2,2),0.335)
        run_bcd(f'bcd_bigprobe_{base_src}',iters[base_src],(0.40,0.20,0.10,0.05),4,(8,4,2),0.335,K=64)
        run_bcd(f'bcd_p6_{base_src}',iters[base_src],(0.4,0.4,0.3,0.2,0.15,0.1),6,(3,2,2),0.335)
    lf.close(); print('DIAG73B DONE %.0fs'%(time.time()-t00),flush=True)

if __name__=='__main__': main()
