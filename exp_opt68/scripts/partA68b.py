"""exp68 Part A (checkpointed): streaming GPU grams -> per-module files, resumable metrics."""
import os,sys,json,math,time,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, profile_exl3 as P41
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
FAMS=['gate_proj','up_proj','o_proj','down_proj']
HD=Path('../exp_opt68/work/hev'); HD.mkdir(parents=True,exist_ok=True)

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float().to(DEV); Hg=H.float().to(DEV); Wg=Wt.float().to(DEV)
    hp=CQ.h_weighted_error(E,Hg)/max(CQ.h_weighted_error(Wg,Hg),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wg.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))

def capture_grams(keys,windows):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    grams={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(128,x.shape[0])).long()
            xs=x[idx].float()
            g=(xs.T@xs).half().cpu()
            grams[k]=grams.get(k,0)+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=torch.tensor([w],dtype=torch.long,device=DEV),use_cache=False)
    for h in hs: h.remove()
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    n=sum(w.shape[0] if isinstance(w,torch.Tensor) else len(w) for w in windows)
    # normalize by subsampled rows count: 128 per window
    rows=128*len(windows)
    for k in grams: grams[k]=(grams[k]/rows).half()
    return grams

def main():
    t0=time.time()
    keys=[f'model.layers.{l}.mlp.{k}' if k!='o_proj' else f'model.layers.{l}.self_attn.{k}' for l in range(36) for k in FAMS]
    # Phase 1: grams (checkpointed per module)
    need=[k for k in keys if not (HD/(k.replace('/','_')+'.pt')).exists()]
    print('grams missing',len(need),flush=True)
    if need:
        meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
        grams=capture_grams(need,meta['token_ids'])
        for k,g in grams.items(): torch.save(g,HD/(k.replace('/','_')+'.pt'))
        print('grams saved',round(time.time()-t0,1),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    rec66={r['key']:r for r in [json.loads(l) for l in open('../exp_opt66/results/metrics.jsonl')]}
    done=set()
    jf=Path('../exp_opt68/results/gapmap.jsonl')
    if jf.exists():
        done={json.loads(l)['key'] for l in open(jf)}
    print('metrics done already',len(done),flush=True)
    lf=open(jf,'a')
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in keys:
            if key in done: continue
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66h=f.get_tensor(key+'.weight').float()
            Wt=Whf.T.contiguous(); W66=W66h.T.contiguous(); Wex=P41.dequant(fx,key)
            H=torch.load(str(HD/(key.replace('/','_')+'.pt')),weights_only=True).float(); H=(H+H.T)/2
            m66=metrics(Wt,W66,H); mex=metrics(Wt,Wex,H)
            rec=dict(key=key,kind=key.split('.')[-1],layer=int(key.split('.')[2]),
                     sqnr66=m66['sqnr'],sqnr_exl3=mex['sqnr'],gap=round(mex['sqnr']-m66['sqnr'],3),
                     rms66=m66['rms'],rms_exl3=mex['rms'],maxd66=m66['maxd'],maxd_exl3=mex['maxd'],
                     fb05=bool(rec66[key].get('fallback_gamma05')),kl66=rec66[key]['kl_proxy'])
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            if len(done)%36==0: print('GAP',key,round(time.time()-t0,1),flush=True)
            done.add(key)
    lf.close()
    rows=[json.loads(l) for l in open(jf)]
    bands={'L0-3':(0,3),'L4-11':(4,11),'L12-23':(12,23),'L24-35':(24,35)}
    bandout={}
    for b,(lo,hi) in bands.items():
        bandout[b]={}
        for fam in FAMS:
            sel=[r for r in rows if r['kind']==fam and lo<=r['layer']<=hi]
            bandout[b][fam]=dict(n=len(sel),dsqnr=round(sum(r['gap'] for r in sel)/len(sel),2),
                                 drms_pts=round(sum((r['rms66']-r['rms_exl3'])*100 for r in sel)/len(sel),2))
        print(b,bandout[b],flush=True)
    print('TOP15')
    for r in sorted(rows,key=lambda z:-z['gap'])[:15]: print(r)
    # A2 norm structure
    def normstats(W):
        rn=W.float().norm(dim=1); cn=W.float().norm(dim=0)
        f=lambda x:(round(float(x.std()/x.mean().clamp_min(1e-12)),3),round(float(x.max()/x.median().clamp_min(1e-12)),2))
        return f(rn),f(cn)
    worst_gate=max([r for r in rows if r['kind']=='gate_proj'],key=lambda z:z['gap'])['key']
    print('worst gate by gap:',worst_gate,flush=True)
    a2={}
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in ['model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj',worst_gate]:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66h=f.get_tensor(key+'.weight').float()
            Wexh=P41.dequant(fx,key).T.contiguous().float()
            rcv,ccv=normstats(Whf)
            entry=dict(row_cv=rcv[0],row_maxmed=rcv[1],col_cv=ccv[0],col_maxmed=ccv[1])
            for nm,Wq in [('exp66',W66h),('exl3',Wexh)]:
                E=(Wq-Whf).float(); rn=E.norm(dim=1); cn=E.norm(dim=0); tot=float((E**2).sum())
                def share(v,p):
                    s,_=torch.sort(v**2,descending=True); return round(float(s[:max(1,int(len(s)*p))].sum()/tot*100),2)
                sc=(Whf.norm(dim=1)/Wq.norm(dim=1).clamp_min(1e-12)); Wr=Wq*sc[:,None]
                entry[nm]=dict(top1pct_rows=share(rn,0.01),top10pct_rows=share(rn,0.10),top1pct_cols=share(cn,0.01),top10pct_cols=share(cn,0.10),
                               rms_rows_normmatched=round(float(((Wr-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4))
            a2[key]=entry; print('A2',key,entry,flush=True)
    # A3 Gaussian floor
    C=S8.prepare_codebook(DEV)
    g=torch.Generator(device=DEV).manual_seed(0)
    Gsyn=torch.randn(4096,4096,generator=g,device=DEV)
    Cg=C.float(); cn2=Cg.square().sum(-1)
    Xg=Gsyn.reshape(-1,8); idx=torch.empty(Xg.shape[0],dtype=torch.int64,device=DEV)
    for s in range(0,Xg.shape[0],4096):
        xb=Xg[s:s+4096]
        d=torch.addmm(cn2[None,:],xb,Cg.T,beta=1.0,alpha=-2.0).add_(xb.square().sum(-1)[:,None])
        idx[s:s+4096]=d.argmin(-1)
    Qg=Cg[idx].reshape(4096,4096); mse=float(((Qg-Gsyn)**2).mean()); sqnr_g=-10*math.log10(mse)
    norms=Cg.norm(dim=1).cpu()
    qs=torch.quantile(norms.float(),torch.tensor([0.,0.1,0.5,0.9,0.99,1.0]))
    try:
        from scipy.stats import chi2
        chi_q=[round(math.sqrt(float(chi2.ppf(q,8))),3) for q in (0.001,0.1,0.5,0.9,0.99,0.999)]
    except Exception: chi_q=None
    print('GAUSS sqnr',round(sqnr_g,3),'rms%',round(math.sqrt(mse)*100,2),'Cnorm',[round(float(x),3) for x in qs],'chi8',chi_q,flush=True)
    json.dump(dict(bands=bandout,a2=a2,worst_gate=worst_gate,gauss=dict(sqnr=round(sqnr_g,3),rms_pct=round(math.sqrt(mse)*100,2),cnorm_quantiles=[round(float(x),3) for x in qs],chi8=chi_q)),
              open('../exp_opt68/results/partA.json','w'),indent=2)
    print('PARTA DONE',round(time.time()-t0,1),flush=True)

if __name__=='__main__': main()
