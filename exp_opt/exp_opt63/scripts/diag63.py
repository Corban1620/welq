"""IVF-accelerated GH-BCD + full-rank H_cal ablation (exp63 Stage 1)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt45/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I, diag60 as D60
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); M55=Path('../exp_opt55/work/model_cap15')

# ---------- IVF index ----------
@torch.no_grad()
def build_ivf(C,nc=256,iters=15):
    Cf=C.float(); g=torch.Generator(device=DEV).manual_seed(0)
    cent=Cf[torch.randperm(Cf.shape[0],generator=g,device=DEV)[:nc]].clone()
    for _ in range(iters):
        a=torch.empty(Cf.shape[0],dtype=torch.int64,device=DEV)
        for s in range(0,Cf.shape[0],8192):
            a[s:s+8192]=(Cf[s:s+8192]@cent.T).argmax(-1) if False else (-((Cf[s:s+8192,None,:]-cent[None])**2).sum(-1)).argmax(-1)
        for j in range(nc):
            m=a==j
            if m.any(): cent[j]=Cf[m].mean(0)
    a=torch.empty(Cf.shape[0],dtype=torch.int64,device=DEV)
    for s in range(0,Cf.shape[0],8192):
        a[s:s+8192]=(-((Cf[s:s+8192,None,:]-cent[None])**2).sum(-1)).argmax(-1)
    counts=torch.bincount(a,minlength=nc); Lmax=int(counts.max())
    Cidx=torch.full((nc,Lmax),-1,dtype=torch.int64,device=DEV)
    Cmem=torch.zeros(nc,Lmax,8,dtype=torch.float16,device=DEV)
    pos=torch.zeros(nc,dtype=torch.int64,device=DEV)
    order=torch.argsort(a)
    sorted_a=a[order]
    offs=torch.cat([torch.zeros(1,dtype=torch.int64,device=DEV),counts.cumsum(0)[:-1]])
    dest=(pos[sorted_a]+torch.arange(Cf.shape[0],device=DEV)-offs[sorted_a])
    Cidx[sorted_a,dest]=order
    Cmem[sorted_a,dest]=Cf[order].half()
    # exact 32-NN graph (chunked)
    Nbr=torch.empty(Cf.shape[0],32,dtype=torch.int64,device=DEV)
    cn=Cf.square().sum(-1)
    for s in range(0,Cf.shape[0],4096):
        d=torch.addmm(cn[None,:],Cf[s:s+4096],Cf.T,beta=1.0,alpha=-2.0)
        Nbr[s:s+4096]=d.topk(32,dim=1,largest=False).indices
    return dict(cent=cent,Cidx=Cidx,Cmem=Cmem,mask=(Cidx<0),Nbr=Nbr,nc=nc)

@torch.no_grad()
def ivf_argmin(xn,ivf,nprobe=4,chunk=2048):
    out=torch.empty(xn.shape[0],dtype=torch.int64,device=xn.device)
    cent,Cidx,Cmem,mask=ivf['cent'],ivf['Cidx'],ivf['Cmem'],ivf['mask']
    for s in range(0,xn.shape[0],chunk):
        xb=xn[s:s+chunk]
        cl=(xb@cent.T).topk(nprobe,dim=1).indices
        mem=Cidx[cl]                                   # (m,P,L)
        cand=Cmem[cl].float()                          # (m,P,L,8)
        d=((cand-xb[:,None,None,:])**2).sum(-1)
        d=d.masked_fill(mask[cl],float('inf'))
        j=d.reshape(d.shape[0],-1).argmin(1)
        out[s:s+chunk]=mem.reshape(mem.shape[0],-1).gather(1,j.view(-1,1)).squeeze(1)
    return out

@torch.no_grad()
def bcd_fast(Wm,What0,Hcal,C,ivf,gamma,P=3,nprobe=4):
    lam=gamma*float(Hcal.diagonal().mean())
    Hreg=Hcal+lam*torch.eye(Hcal.shape[0],device=DEV)
    W=Wm.clone(); What=What0.clone()
    G=(W-What)@Hreg
    inn=W.shape[1]; B=inn//8
    crms=float(C.float().square().mean().sqrt())
    blocks=torch.stack([Hreg[b:b+8,b:b+8] for b in range(0,inn,8)])
    invs=torch.linalg.inv(blocks)
    order=sorted(range(B),key=lambda bi: float(Hcal[bi*8:bi*8+8,bi*8:bi*8+8].diagonal().sum()),reverse=True)
    idx_cur=torch.empty(W.shape[0],B,dtype=torch.int64,device=DEV)
    for bi in range(B):
        Eb=What[:,bi*8:bi*8+8]
        s=(Eb.square().mean(1).sqrt()/crms).clamp_min(1e-8)
        idx_cur[:,bi]=ivf_argmin(Eb/s[:,None],ivf,nprobe)
    for _ in range(P):
        for bi in order:
            b=bi*8; Eb=What[:,b:b+8]; Gb=G[:,b:b+8]
            cstar=Eb+Gb@invs[bi]
            s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
            istar=ivf_argmin(cstar/s[:,None],ivf,nprobe)
            cand_idx=torch.cat([ivf['Nbr'][istar],idx_cur[:,bi][:,None]],1)
            cand=C[cand_idx].float()*s[:,None,None]
            delta=cand-Eb[:,None,:]
            Hbb=Hreg[b:b+8,b:b+8]
            dJ=-2.0*(delta*Gb[:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta,Hbb,delta)
            kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
            dch=delta.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
            newidx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
            acc=best<0
            dch=torch.where(acc.view(-1,1),dch,torch.zeros_like(dch))
            idx_cur[:,bi]=torch.where(acc,newidx,idx_cur[:,bi])
            What[:,b:b+8]+=dch
            G-=dch@Hreg[b:b+8,:]
    return What

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum()); tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))

def capture_grams(keys,windows,per_seq_rows=None):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    grams={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x.reshape(-1,x.shape[-1])
            if per_seq_rows is not None:
                idx=torch.linspace(0,x.shape[0]-1,steps=min(per_seq_rows,x.shape[0])).long(); x=x[idx]
            g=(x.float().T@x.float()).cpu()
            grams[k]=grams.get(k,0)+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    ntok=sum(w.shape[1] for w in windows)
    return {k:(v/v.shape[0] if per_seq_rows is None else v/max(1,len(windows)*per_seq_rows)) for k,v in grams.items()}

def main():
    t0=time.time(); C=S8.prepare_codebook(DEV)
    ivf=build_ivf(C); print('IVF built',round(time.time()-t0,1),'s Nc',ivf['nc'],'Lmax',ivf['Cmem'].shape[1],flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    capc=S8.capture_activations(DEV)
    keys=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    # H_eval (20 WT2 windows x128 rows) for all 9
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=capture_grams(keys,ewins,per_seq_rows=128)
    # broad H_cal: 128 train windows, full-token grams
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hbroad=capture_grams(keys,bwins,per_seq_rows=None)
    ev=torch.linalg.eigvalsh(Hbroad[keys[1]].float().to(DEV)).cpu()
    print('broad L1q eig min/max',float(ev.min()),float(ev.max()),'time',round(time.time()-t0,1),flush=True)
    # recall sanity: random regularized vectors vs exact
    with safe_open(str(shard[keys[1]+'.weight']),framework='pt') as f: Wt1=f.get_tensor(keys[1]+'.weight').float().T.contiguous()
    xr,_,_,_,_=I.regularize_sign(Wt1.to(DEV))
    sample=xr[:256].reshape(-1,8)[:20000].contiguous().float()
    exact=S8.nearest8(sample,C,S8.make_search(C)); fast=ivf_argmin(sample,ivf,4)
    recall=float((exact==fast).float().mean())
    nprobe=4 if recall>=0.98 else 6
    print('IVF recall@Top4',round(recall,4),'using nprobe',nprobe,flush=True)
    out=dict(recall_top4=recall,nprobe=nprobe,conditions={})
    # ---- Condition A: 1-seq H_cal, gamma sweep
    condA={}
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
        X=capc[key]; Hcal=(X.T@X)/X.shape[0]; Hcal=(Hcal+Hcal.T)/2
        rec={'iter0':{**metrics(Whf.to(DEV),W55.to(DEV),Hcal.to(DEV)),'eval':metrics(Whf.to(DEV),W55.to(DEV),Hev[key].to(DEV))}}
        for gamma in (0.20,0.50,1.0,2.0):
            t=time.time(); Wb=bcd_fast(Whf.to(DEV),W55.to(DEV),Hcal.to(DEV),C,ivf,gamma,P=3,nprobe=nprobe)
            rec[f'g{gamma}']={**metrics(Whf.to(DEV),Wb,Hcal.to(DEV)),'eval':metrics(Whf.to(DEV),Wb,Hev[key].to(DEV)),'sec':round(time.time()-t,1)}
        condA[key]=rec; print('A',key,{k:(v['eval']['sqnr'],v['rms'],v.get('sec','')) for k,v in rec.items()},flush=True)
    out['conditions']['A_1seq']=condA
    # ---- Condition B: broad H_cal; iter0 = exp55 recipe with Hbroad (diag60 quantize_exp55 K=None)
    condB={}
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        W0_b,_rms=D60.quantize_exp55(Wt,Hbroad[key],C,K=None)
        # D60.quantize_exp55 returns (Wq,rms) with guardrail inside? it returns scaled or fallback handled by caller in diag60; here apply fallback:
        base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
        if _rms>1.02*base.get(key,9e9) or _rms>0.36:
            W0_b=D60.quantize_incoh_mode(Wt,Hbroad[key],C,K=None)
        rec={'iter0':{**metrics(Whf.to(DEV),W0_b.T.contiguous().to(DEV),Hbroad[key].to(DEV)),'eval':metrics(Whf.to(DEV),W0_b.T.contiguous().to(DEV),Hev[key].to(DEV))}}
        for gamma in (0.01,0.05,0.20,0.50,1.0):
            t=time.time(); Wb=bcd_fast(Whf.to(DEV),W0_b.T.contiguous().to(DEV),Hbroad[key].to(DEV),C,ivf,gamma,P=3,nprobe=nprobe)
            rec[f'g{gamma}']={**metrics(Whf.to(DEV),Wb,Hbroad[key].to(DEV)),'eval':metrics(Whf.to(DEV),Wb,Hev[key].to(DEV)),'sec':round(time.time()-t,1)}
        condB[key]=rec; print('B',key,{k:(v['eval']['sqnr'],v['rms'],v.get('sec','')) for k,v in rec.items()},flush=True)
    out['conditions']['B_broad128']=condB
    # pass convergence on L1 q/k at best gamma by eval sqnr (from condB)
    conv={}
    for key in keys[1:3]:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        bestg=max((g for g in condB[key] if g.startswith('g')),key=lambda g:condB[key][g]['eval']['sqnr'])
        W0_b,_=D60.quantize_exp55(Wt,Hbroad[key],C,K=None)
        conv[key]={}
        for P in (1,2,3,5):
            Wb=bcd_fast(Whf.to(DEV),W0_b.T.contiguous().to(DEV),Hbroad[key].to(DEV),C,ivf,float(bestg[1:]),P=P,nprobe=nprobe)
            conv[key][f'P{P}']={**metrics(Whf.to(DEV),Wb,Hbroad[key].to(DEV)),'eval':metrics(Whf.to(DEV),Wb,Hev[key].to(DEV))}
        print('CONV',key,bestg,{k:v['eval']['sqnr'] for k,v in conv[key].items()},flush=True)
    out['convergence']=conv
    json.dump(out,open('../exp_opt63/results/diag63.json','w'),indent=2)
    print('DONE',round(time.time()-t0,1),flush=True)

if __name__=='__main__': main()
