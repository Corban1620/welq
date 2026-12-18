import sys,json,time,math,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'exp_opt/exp_opt118/scripts'))
import numpy as np,torch
import step0_lmhead118 as L
import lmhead_trials118 as T
from safetensors import safe_open
from welq.quant.engram_codec import had128_matrix

def eval_combo(encoded,hidden,Wdeq,mode,H2048,H128,signs):
    dev='cuda:0'; acc={d:dict(tokens=0,kl_sum=0.0,nll_teacher=0.0,nll_quant=0.0,top1=0) for d in L.DOMAINS}
    Wg=Wdeq.to(dev)
    for item in encoded:
        cid=item['conv']['id']; dom=item['conv']['domain']; tpos=item['tpos']; nt=len(tpos)
        ids=item['ids']; tgt=torch.tensor([ids[p] for p in tpos],dtype=torch.long)
        x=hidden[cid].to(dev,dtype=torch.float32)
        if mode=='had2048_sign': x=x*signs.to(dev)[None,:]
        xr=(x@H2048.to(dev)).to(torch.bfloat16)
        t_np=np.load(Path(L.TCACHE)/f'{cid}.npy',mmap_mode='r')
        for a in range(0,nt,128):
            b=min(nt,a+128)
            logits=(xr[a:b]@Wg.t()).float()
            qlp=torch.log_softmax(logits,dim=-1).to(torch.float16).cpu()
            tl=torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float32)); tl=tl-torch.logsumexp(tl,dim=1,keepdim=True)
            ql=qlp.float(); tp=torch.exp(tl); d=acc[dom]; d['tokens']+=b-a
            d['kl_sum']+=float((tp*(tl-ql)).sum()); d['nll_teacher']+=float(-tl.gather(1,tgt[a:b,None]).sum())
            d['nll_quant']+=float(-ql.gather(1,tgt[a:b,None]).sum()); d['top1']+=int((ql.argmax(-1)==tl.argmax(-1)).sum())
            del logits,qlp,tl,ql,tp
        del x,xr
    toks=sum(d['tokens'] for d in acc.values()); kl=sum(d['kl_sum'] for d in acc.values())/toks
    top1=100.0*sum(d['top1'] for d in acc.values())/toks
    ppl=math.exp(sum(d['nll_quant'] for d in acc.values())/toks)
    return kl,top1,ppl

def quant_had(W,dev,H2048,signs=None,factor=1.0,refine=2):
    Wdeq=torch.empty_like(W)
    for a in range(0,W.shape[0],4096):
        b=min(W.shape[0],a+4096); Wf=W[a:b].to(dev).float()
        if signs is not None: Wf=Wf*signs.to(dev)[None,:]
        y=Wf@H2048.to(dev)
        maxabs=y.abs().amax(-1,keepdim=True)
        s=((maxabs/31.0)/factor).to(torch.float16).float().clamp_min(1e-30)
        q=torch.round(y/s).clamp(-31,31)
        for _ in range(refine):
            s=((y*q).sum(-1,keepdim=True)/(q*q).sum(-1,keepdim=True).clamp_min(1e-12)).to(torch.float16).float().clamp_min(1e-30)
            q=torch.round(y/s).clamp(-31,31)
        Wdeq[a:b]=(q*s).to(torch.bfloat16).cpu()
    return Wdeq

@torch.no_grad()
def main():
    encoded,hidden=L.load_hidden_encoded(); BASE=L.BASE
    idx=json.load(open(BASE/'model.safetensors.index.json')); wm=idx['weight_map']
    with safe_open(str(BASE/wm['lm_head.weight']),framework='pt',device='cpu') as fh:
        W=fh.get_tensor('lm_head.weight').to(torch.bfloat16).contiguous()
    dev='cuda:0'; H=T.had2048('cpu'); H128=had128_matrix('cpu',torch.float32)
    out=[]
    for tag,signseed,factor in [('had2048_sign42_f1.0',42,1.0),('had2048_nosign_f1.05',None,1.05),('had2048_nosign_f1.10',None,1.10),('had2048_sign7_f1.05',7,1.05)]:
        t0=time.time(); signs=None
        if signseed is not None:
            g=torch.Generator().manual_seed(signseed); signs=(torch.randint(0,2,(2048,),generator=g)*2-1).float()
        Wdeq=quant_had(W,dev,H, signs=signs, factor=factor)
        kl,top1,ppl=eval_combo(encoded,hidden,Wdeq,'had2048_sign' if signs is not None else 'had2048',H,H128,signs)
        rec=dict(tag=tag,kl=kl,top1=top1,ppl=ppl,wall_s=round(time.time()-t0,1))
        print(rec,flush=True); out.append(rec)
        del Wdeq; gc.collect(); torch.cuda.empty_cache()
    with open(ROOT/'exp_opt/exp_opt118/results/step0_lmhead_trials2_118.jsonl','w') as f:
        for r in out: f.write(json.dumps(r,sort_keys=True)+'\n')
if __name__=='__main__': main()
