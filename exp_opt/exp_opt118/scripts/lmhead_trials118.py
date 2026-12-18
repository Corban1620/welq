"""Fast trial of INT6 lm_head transforms/codebooks within exact 381.92 MB budget (smoke cached hidden)."""
import sys, json, time, math, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
import step0_lmhead118 as L
from welq.quant.engram_codec import had128_matrix
from safetensors import safe_open
from math import sqrt

def had2048(device='cpu'):
    h = torch.ones((1,1), dtype=torch.float32)
    while h.shape[0] < 2048:
        h = torch.cat([torch.cat([h,h],0), torch.cat([h,-h],0)],1)
    return (h / sqrt(2048.0)).to(device)

def lloyd_gaussian(n=64, device='cuda:0', n_samples=2_000_000, iters=60, seed=42):
    from statistics import NormalDist
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(n_samples, device=device, generator=g)
    nd = NormalDist()
    lev = torch.tensor([nd.inv_cdf((i+0.5)/n) for i in range(n)], dtype=torch.float32, device=device)
    for _ in range(iters):
        b = (lev[:-1]+lev[1:])*0.5
        idx = torch.bucketize(x, b)
        s = torch.zeros(n, device=device); cnt = torch.zeros(n, device=device)
        s.index_add_(0, idx, x); cnt.index_add_(0, idx, torch.ones_like(x))
        lev = torch.where(cnt>0, s/cnt.clamp_min(1), lev)
    return lev.sort().values

def transform_w(W, mode, dev, H128=None, H2048=None, signs=None):
    Wf = W.float()
    if mode == 'none': return Wf
    if mode == 'had128':
        return (Wf.reshape(Wf.shape[0], 16, 128) @ H128.to(dev)).reshape(Wf.shape)
    if mode == 'had128_sign':
        Ws = Wf * signs.to(dev)[None, :]
        return (Ws.reshape(Wf.shape[0], 16, 128) @ H128.to(dev)).reshape(Wf.shape)
    if mode == 'had2048':
        return Wf @ H2048.to(dev)
    raise ValueError(mode)

def transform_x(x, mode, dev, H128=None, H2048=None, signs=None):
    xf = x.float()
    if mode == 'none': return xf.to(torch.bfloat16)
    if mode in ('had128','had128_sign'):
        if mode == 'had128_sign': xf = xf * signs.to(dev)[None, :]
        return (xf.reshape(xf.shape[0],16,128) @ H128.to(dev)).reshape(xf.shape).to(torch.bfloat16)
    if mode == 'had2048':
        return (xf @ H2048.to(dev)).to(torch.bfloat16)

def quantize_uniform(y, refine=0):
    maxabs = y.abs().amax(-1, keepdim=True)
    s = (maxabs/31.0).to(torch.float16).float().clamp_min(1e-30)
    q = torch.round(y/s).clamp(-31,31)
    for _ in range(refine):
        den = (q*q).sum(-1, keepdim=True).clamp_min(1e-12)
        s = (y*q).sum(-1, keepdim=True)/den
        s = s.to(torch.float16).float().clamp_min(1e-30)
        q = torch.round(y/s).clamp(-31,31)
    return (q*s).to(torch.bfloat16)

def quantize_gauss(y, levels, refine=2):
    # levels sorted fp32 [64] on device
    n = levels.numel()
    # initial scale via RMS ratio
    lrms = levels.square().mean().sqrt()
    s = (y.square().mean(-1, keepdim=True).sqrt()/lrms).clamp_min(1e-30)
    s = s.to(torch.float16).float().clamp_min(1e-30)
    bounds = (levels[:-1]+levels[1:])*0.5
    idx = torch.bucketize(y/s, bounds)
    for _ in range(refine):
        qv = levels[idx]
        den = (qv*qv).sum(-1, keepdim=True).clamp_min(1e-12)
        s = ((y*qv).sum(-1, keepdim=True)/den).to(torch.float16).float().clamp_min(1e-30)
        idx = torch.bucketize(y/s, bounds)
    return (levels[idx]*s).to(torch.bfloat16)

@torch.no_grad()
def main():
    encoded, hidden = L.load_hidden_encoded()
    BASE=L.BASE; idx=json.load(open(BASE/'model.safetensors.index.json')); wm=idx['weight_map']
    with safe_open(str(BASE/wm['lm_head.weight']),framework='pt',device='cpu') as fh:
        Wbase = fh.get_tensor('lm_head.weight').to(torch.bfloat16).contiguous()
    V,N = Wbase.shape
    dev='cuda:0'
    H128=had128_matrix('cpu',torch.float32); H2048=had2048('cpu')
    gen=torch.Generator().manual_seed(42); signs=(torch.randint(0,2,(N,),generator=gen)*2-1).float()
    levels = lloyd_gaussian(64,device=dev)
    print('levels',levels[:5].tolist(),levels[-3:].tolist(),flush=True)
    trials=[('had128_unif_ref2','had128','unif',2),
            ('had128_gauss64','had128','gauss',2),
            ('had2048_unif_ref2','had2048','unif',2),
            ('had2048_gauss64','had2048','gauss',2),
            ('had128sign_gauss64','had128_sign','gauss',2)]
    out=[]
    for name,mode,codec,ref in trials:
        t0=time.time(); Wdeq=torch.empty((V,N),dtype=torch.bfloat16)
        chunk=4096
        with torch.no_grad():
            for a in range(0,V,chunk):
                b=min(V,a+chunk)
                y=transform_w(Wbase[a:b].to(dev),mode,dev,H128,H2048,signs)
                if codec=='unif': deq=quantize_uniform(y,ref)
                else: deq=quantize_gauss(y,levels.to(dev),ref)
                Wdeq[a:b]=deq.cpu()
                del y,deq
        qtime=time.time()-t0
        # score with custom transform_x: need monkey-like custom scoring
        # temporarily patch L.score_candidate? write inline using Wdeq rotated weights and x transformed
        # score_candidate supports had flag only; implement local score function using transform_x
        acc={d:dict(tokens=0,kl_sum=0.0,nll_teacher=0.0,nll_quant=0.0,top1=0) for d in L.DOMAINS}
        Wg=Wdeq.to(dev)
        for item in encoded:
            cid=item['conv']['id']; dom=item['conv']['domain']; tpos=item['tpos']; nt=len(tpos)
            ids=item['ids']; tgt=torch.tensor([ids[p] for p in tpos],dtype=torch.long)
            x=hidden[cid].to(dev,dtype=torch.bfloat16)
            xr=transform_x(x,mode,dev,H128,H2048,signs)
            t_np=np.load(Path(L.TCACHE)/f'{cid}.npy',mmap_mode='r')
            CH=128
            for a0 in range(0,nt,CH):
                b0=min(nt,a0+CH); xb=xr[a0:b0]
                logits=(xb@Wg.t()).float()
                qlp=torch.log_softmax(logits,dim=-1).to(torch.float16).cpu()
                tl=torch.from_numpy(np.asarray(t_np[a0:b0]).astype(np.float32))
                tl=tl-torch.logsumexp(tl,dim=1,keepdim=True)
                ql=qlp.float(); tp=torch.exp(tl)
                d=acc[dom]; d['tokens']+=b0-a0
                d['kl_sum']+=float((tp*(tl-ql)).sum())
                d['nll_teacher']+=float(-tl.gather(1,tgt[a0:b0,None]).sum())
                d['nll_quant']+=float(-ql.gather(1,tgt[a0:b0,None]).sum())
                d['top1']+=int((ql.argmax(-1)==tl.argmax(-1)).sum())
                del logits,qlp,tl,ql,tp,xb
            del x,xr
        toks=sum(d['tokens'] for d in acc.values()); kl=sum(d['kl_sum'] for d in acc.values())/toks
        top1=100.0*sum(d['top1'] for d in acc.values())/toks
        nt_=sum(d['nll_teacher'] for d in acc.values()); nq_=sum(d['nll_quant'] for d in acc.values())
        ppl=math.exp(nq_/toks)
        rec=dict(trial=name,mode=mode,codec=codec,refine=ref,kl=kl,top1=top1,ppl=ppl,quant_s=round(qtime,2),wall_s=round(time.time()-t0,1))
        out.append(rec); print(rec,flush=True)
        del Wdeq,Wg; gc.collect(); torch.cuda.empty_cache()
    with open(ROOT/'exp_opt/exp_opt118/results/step0_lmhead_trials118.jsonl','w') as f:
        for r in out: f.write(json.dumps(r,sort_keys=True)+'\n')
if __name__=='__main__': main()
