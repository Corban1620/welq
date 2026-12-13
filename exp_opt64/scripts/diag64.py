"""Step0 profiler + mini-ablation for fast GH-BCD (exp64)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt64/scripts','../exp_opt63/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag63 as D63
from fastbcd import build_ivf1024, bcd_fast2, ivf_argmin
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); M55=Path('../exp_opt55/work/model_cap15')

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))

@torch.no_grad()
def profile_exp63(Wm,What0,Hcal,C,ivf,gamma=0.20):
    """One exp63-style pass with per-phase timers (ms)."""
    lam=gamma*float(Hcal.diagonal().mean())
    Hreg=Hcal+lam*torch.eye(Hcal.shape[0],device=DEV)
    W=Wm.clone(); What=What0.clone(); G=(W-What)@Hreg
    inn=W.shape[1]; crms=float(C.float().square().mean().sqrt())
    invs={b:torch.linalg.inv(Hreg[b:b+8,b:b+8]) for b in range(0,inn,8)}
    order=sorted(range(0,inn,8),key=lambda b: float(Hcal[b:b+8,b:b+8].diagonal().sum()),reverse=True)
    idx_cur=torch.full((W.shape[0],inn//8),-1,dtype=torch.int64,device=DEV)
    acc=dict(cstar=0.,lookup=0.,deltaJ=0.,gupd=0.); torch.cuda.synchronize(); T=time.perf_counter()
    for b in order:
        bi=b//8
        torch.cuda.synchronize(); t=time.perf_counter()
        Eb=What[:,b:b+8]; Gb=G[:,b:b+8]; cstar=Eb+Gb@invs[b]
        s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
        torch.cuda.synchronize(); acc['cstar']+=time.perf_counter()-t; t=time.perf_counter()
        istar=D63.ivf_argmin(cstar/s[:,None],ivf,6)
        cand_idx=torch.cat([ivf['Nbr'][istar],idx_cur[:,bi][:,None]],1)
        cand=C[cand_idx].float()*s[:,None,None]
        torch.cuda.synchronize(); acc['lookup']+=time.perf_counter()-t; t=time.perf_counter()
        delta=cand-Eb[:,None,:]; Hbb=Hreg[b:b+8,b:b+8]
        dJ=-2.0*(delta*Gb[:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta,Hbb,delta)
        kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
        dch=delta.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
        newidx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
        accm=best<0
        dch=torch.where(accm.view(-1,1),dch,torch.zeros_like(dch))
        torch.cuda.synchronize(); acc['deltaJ']+=time.perf_counter()-t; t=time.perf_counter()
        What[:,b:b+8]+=dch; G-=dch@Hreg[b:b+8,:]
        idx_cur[:,bi]=torch.where(accm,newidx,idx_cur[:,bi])
        torch.cuda.synchronize(); acc['gupd']+=time.perf_counter()-t
    return {k:round(v*1000,1) for k,v in acc.items()}, round((time.perf_counter()-T)*1000,1)

def main():
    C=S8.prepare_codebook(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    # broad H for ablation modules + eval H for L1q (from diag63 method)
    keys=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj']
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(keys,bwins,per_seq_rows=None)
    # profiler with exp63 IVF256
    ivf256=D63.build_ivf(C)
    prof={}
    for key in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
        # Hcal for gate: use broad if captured else capture cal
        if key not in Hb:
            cap=S8.capture_activations(DEV); X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        else: H=Hb[key]
        ph,tot=profile_exp63(Whf.to(DEV),W55.to(DEV),H.float().to(DEV),C,ivf256)
        prof[key]=dict(phases_ms=ph,total_ms=tot); print('PROFILE',key,ph,'total',tot,flush=True)
    # compact IVF1024
    t=time.time(); ivf=build_ivf1024(C); print('IVF1024 built',round(time.time()-t,1),'Lmax',ivf['Lmax'],flush=True)
    # Hev for L1q
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(keys,ewins,per_seq_rows=128)
    out=dict(profile=prof,ablation={})
    configs=[('P3K32glob',3,32,False),('P2K32loc',2,32,True),('P3K16loc',3,16,True),('P3K32loc',3,32,True)]
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
        rec={}
        for name,P,K,loc in configs:
            t=time.time(); Wb=bcd_fast2(Whf.to(DEV),W55.to(DEV),Hb[key].float().to(DEV),C,ivf,gamma=0.20,P=P,K=K,local_after_first=loc)
            m=metrics(Whf.to(DEV),Wb,Hb[key].float().to(DEV)); m['eval']=metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)); m['sec']=round(time.time()-t,1)
            rec[name]=m; print('ABL',key,name,m,flush=True)
        out['ablation'][key]=rec
    json.dump(out,open('../exp_opt64/results/ablation.json','w'),indent=2)

if __name__=='__main__': main()
