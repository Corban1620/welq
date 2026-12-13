"""Post-LDLQ regularized global-Hessian BCD on exp55 baseline (Stage 1)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt62/scripts','../exp_opt51/scripts','../exp_opt45/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
from sanitize_look1 import topk_search
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); M55=Path('../exp_opt55/work/model_cap15')

@torch.no_grad()
def bcd(Wm,What0,Hcal,C,gamma,P=3,K=64):
    """Wm: (out,in) float GPU original-domain exp55 weights (start point)."""
    srch=S8.make_search(C)
    lam=gamma*float(Hcal.diagonal().mean())
    Hreg=Hcal+lam*torch.eye(Hcal.shape[0],device=DEV)
    W=Wm.clone(); What=What0.clone()
    G=(W-What)@Hreg
    inn=W.shape[1]
    order=sorted(range(0,inn,8),key=lambda b: float(Hcal[b:b+8,b:b+8].diagonal().sum()),reverse=True)
    invs={}
    for b in range(0,inn,8):
        invs[b]=torch.linalg.inv(Hreg[b:b+8,b:b+8])
    crms=float(C.float().square().mean().sqrt())
    for _ in range(P):
        for b in order:
            Eb=What[:,b:b+8]
            Gb=G[:,b:b+8]
            cstar=Eb+Gb@invs[b]
            s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
            idx=topk_search(cstar/s[:,None],C,srch,K)
            cand=C[idx].float()*s[:,None,None]
            delta=cand-Eb[:,None,:]                       # (out,K,8)
            Hbb=Hreg[b:b+8,b:b+8]
            dJ=-2.0*(delta*Gb[:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta,Hbb,delta)
            kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
            dchosen=delta.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
            dchosen=torch.where((best<0).view(-1,1),dchosen,torch.zeros_like(dchosen))
            What[:,b:b+8]+=dchosen
            G-=dchosen@Hreg[b:b+8,:]
    return What

@torch.no_grad()
def scale_refit(Wm,What,Hcal):
    s=What.square().mean(1).sqrt().clamp_min(1e-12)
    Wu=What/s[:,None]
    WH=Wm@Hcal; WuH=Wu@Hcal
    num=(WH*Wu).sum(1); den=(WuH*Wu).sum(1)+1e-12
    s_new=(num/den).clamp(0.90*s,1.10*s)
    return What*(s_new/s)[:,None]

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous()          # engine (in,out)
    We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum())
    tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wm.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))

def capture_eval(keys):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    cap={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(128,x.shape[0])).long()
            cap.setdefault(k,[]).append(x[idx].float().cpu())
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    for w in meta['token_ids']:
        with torch.inference_mode(): model.model(input_ids=torch.tensor([w],dtype=torch.long,device=DEV),use_cache=False)
    for h in hs: h.remove()
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {k:torch.cat(v,0) for k,v in cap.items()}

def main():
    C=S8.prepare_codebook(DEV); capc=S8.capture_activations(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    keys=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    cape=capture_eval(keys)
    out={}
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
        Xc=capc[key]; Hcal=(Xc.T@Xc)/Xc.shape[0]; Hcal=(Hcal+Hcal.T)/2
        Hev=None
        if key in cape:
            Xe=cape[key]; Hev=(Xe.T@Xe)/Xe.shape[0]; Hev=(Hev+Hev.T)/2
        Wm=Whf.to(DEV); What0=W55.to(DEV)
        rec={'iter0':{**metrics(Wm,What0,Hcal.to(DEV))}}
        if Hev is not None: rec['iter0']['eval']=metrics(Wm,What0,Hev.to(DEV))
        for gamma in (0.0,0.05,0.20):
            t=time.time(); Wb=bcd(Wm,What0,Hcal.to(DEV),C,gamma)
            m=dict(metrics(Wm,Wb,Hcal.to(DEV)),sec=round(time.time()-t,1))
            if Hev is not None: m['eval']=metrics(Wm,Wb,Hev.to(DEV))
            # post-pass scale refit (accept only if Hcal objective decreases and RMS<=33.5%)
            Wr=scale_refit(Wm,Wb,Hcal.to(DEV))
            mr=metrics(Wm,Wr,Hcal.to(DEV))
            def obj(Wq): 
                E=(Wq-Wm); return CQ.h_weighted_error(E.T.contiguous().cpu(),Hcal.cpu())
            if mr['rms']<=0.335 and obj(Wr)<obj(Wb): m['refit']={**mr,'accepted':True}
            else: m['refit']={**mr,'accepted':False}
            if Hev is not None and m['refit']['accepted']: m['refit']['eval']=metrics(Wm,Wr,Hev.to(DEV))
            rec[f'g{gamma}']=m
        out[key]=rec
        print(key,{k:(v['sqnr'],v['rms'],v['maxd'],v.get('eval',{}).get('sqnr'),v['sec'] if 'sec' in v else '') for k,v in rec.items()},flush=True)
    json.dump(out,open('../exp_opt62/results/stage1.json','w'),indent=2)

if __name__=='__main__': main()
