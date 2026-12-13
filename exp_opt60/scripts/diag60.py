"""L_bb top-K re-ranking diagnostic on exp55 pipeline (Stage 1)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt45/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from sanitize_look1 import topk_search
from cslq import quantize as CQ
from welq4_engine import refit_gpu
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')

@torch.no_grad()
def encode_rerank(R,Ht,C,srch,K):
    k,n=R.shape; G=n//8
    Q0=C[S8.nearest8(R.reshape(-1,8),C,srch)].float().reshape(k,n)
    E0=R-Q0
    Qf=Q0.clone()
    for r in range(k):
        S=Ht[r]@E0-Ht[r,r]*E0[r]
        target=R[r]+S/Ht[r,r]
        idx=topk_search(target.reshape(-1,8),C,srch,K)
        cand=C[idx].float()                       # (G,K,8)
        e=R[r].reshape(G,1,8)-cand
        Sc=S.reshape(G,1,8)
        cost=Ht[r,r]*(e**2).sum(-1)+2*(e*Sc).sum(-1)
        kb=cost.argmin(1)
        qrow=cand.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1).reshape(n)
        Qf[r]=qrow; E0[r]=R[r]-qrow
    return Qf

@torch.no_grad()
def quantize_incoh_mode(Wt,H,C,K=None):
    """exp51 incoh pipeline; K=None plain encode8, K int -> Lbb rerank."""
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
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,nn=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        if K is None:
            q[i0*16:(i0+1)*16]=S8.encode8(rows,C,srch)
        else:
            Ht=Hs[i0*16:(i0+1)*16,i0*16:(i0+1)*16]
            q[i0*16:(i0+1)*16]=encode_rerank(rows,Ht,C,srch,K)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def quantize_exp55(Wt,H,C,K=None):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=quantize_incoh_mode(Ws.cpu(),Hs.cpu(),C,K=K)
    Wq=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
    rms=float(((Wq-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    return Wq,rms

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum())
    tot=CQ.h_weighted_error(E,H)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),diag_pct=round(dterm/max(tot,1e-30)*100,1),off_pct=round((tot-dterm)/max(tot,1e-30)*100,1))

def main():
    C=S8.prepare_codebook(DEV); cap=S8.capture_activations(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    # H_eval for L1 q/k from exp59 method: recompute from eval windows capture (reuse diag59 logic inline)
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    keys_ev=['model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']
    cape={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(128,x.shape[0])).long()
            cape.setdefault(k,[]).append(x[idx].float().cpu())
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys_ev and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    for w in meta['token_ids']:
        with torch.inference_mode(): model.model(input_ids=torch.tensor([w],dtype=torch.long,device=DEV),use_cache=False)
    for h in hs: h.remove()
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    Hev={k:(lambda X:(X.T@X)/X.shape[0])(torch.cat(v,0)) for k,v in cape.items()}
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    keys=keys_ev+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    out={}
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Wt=f.get_tensor(key+'.weight').float().T.contiguous()
        X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        rec={}
        for name,K in [('control',None),('K32',32),('K128',128)]:
            Wq,rms=quantize_exp55(Wt,H,C,K=K)
            fb=False
            if rms>1.02*base.get(key,9e9) or rms>0.36:
                Wq=quantize_incoh_mode(Wt,H,C,K=K); fb=True
            m=metrics(Wt,Wq,H); m['fallback']=fb
            if key in Hev:
                m['eval']=metrics(Wt,Wq,(Hev[key]+Hev[key].T)/2)
            rec[name]=m
        out[key]=rec
        print(key,{k:(v['sqnr'],v['rms'],v['maxd'],v.get('eval',{}).get('sqnr'),v.get('eval',{}).get('diag_pct')) for k,v in rec.items()},flush=True)
    json.dump(out,open('../exp_opt60/results/stage1.json','w'),indent=2)

if __name__=='__main__': main()
