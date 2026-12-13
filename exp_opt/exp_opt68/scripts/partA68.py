"""exp68 Part A: gap map (144 modules), norm structure, Gaussian floor, drift."""
import os,sys,json,math,time,shutil,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, profile_exl3 as P41
from cslq import quantize as CQ
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
FAMS=['gate_proj','up_proj','o_proj','down_proj']

"""exp68 Part A: gap map (144 modules), norm structure, Gaussian floor, drift."""
import os,sys,json,math,time,shutil,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, profile_exl3 as P41
from cslq import quantize as CQ
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
FAMS=['gate_proj','up_proj','o_proj','down_proj']

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float().to(DEV); Hg=H.float().to(DEV); Wg=Wt.float().to(DEV)
    hp=CQ.h_weighted_error(E,Hg)/max(CQ.h_weighted_error(Wg,Hg),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))

def main():
    t0=time.time()
    # Hev for gap modules: capture eval activations (20 win x128 rows) for gate/up/o/down all layers
    keys=[f'model.layers.{l}.mlp.{k}' if k!='o_proj' else f'model.layers.{l}.self_attn.{k}' for l in range(36) for k in FAMS]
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
    print('FORWARDS DONE',round(time.time()-t0,1),flush=True)
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    Hev={}
    for ki,(k,v) in enumerate(list(cap.items())):
        X=torch.cat(v,0); Xf=X.float(); Hev[k]=(((Xf.T@Xf)/X.shape[0]).half())
        del cap[k]
        if ki%12==0: print('GRAM',ki,k,round(time.time()-t0,1),flush=True)
    print('Hev captured',round(time.time()-t0,1),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    rec66={r['key']:r for r in [json.loads(l) for l in open('../exp_opt66/results/metrics.jsonl')]}
    rows=[]
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in keys:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66h=f.get_tensor(key+'.weight').float()
            print('PRE',key,round(time.time()-t0,1),flush=True)
            Wt=Whf.T.contiguous(); W66=W66h.T.contiguous(); Wex=P41.dequant(fx,key)
            print('POSTDEQ',key,round(time.time()-t0,1),flush=True)
            H=Hev[key]; H=(H+H.T)/2
            m66=metrics(Wt,W66,H); mex=metrics(Wt,Wex,H)
            rows.append(dict(key=key,kind=key.split('.')[-1],layer=int(key.split('.')[2]),
                             sqnr66=m66['sqnr'],sqnr_exl3=mex['sqnr'],gap=round(mex['sqnr']-m66['sqnr'],3),
                             rms66=m66['rms'],rms_exl3=mex['rms'],maxd66=m66['maxd'],maxd_exl3=mex['maxd'],
                             fb05=bool(rec66[key].get('fallback_gamma05')),kl66=rec66[key]['kl_proxy']))
            print('GAP',len(rows),key,round(time.time()-t0,1),flush=True)
    json.dump(rows,open('../exp_opt68/results/gapmap.json','w'),indent=2)
    # band summary
    bands={'L0-3':(0,3),'L4-11':(4,11),'L12-23':(12,23),'L24-35':(24,35)}
    print('BANDS')
    bandout={}
    for b,(lo,hi) in bands.items():
        bandout[b]={}
        for fam in FAMS:
            sel=[r for r in rows if r['kind']==fam and lo<=r['layer']<=hi]
            bandout[b][fam]=dict(n=len(sel),dsqnr=round(sum(r['gap'] for r in sel)/len(sel),2),
                                 drms_pts=round(sum((r['rms66']-r['rms_exl3'])*100 for r in sel)/len(sel),2))
        print(b,bandout[b],flush=True)
    print('TOP15 gaps')
    for r in sorted(rows,key=lambda z:-z['gap'])[:15]: print(r)
    # ---- A2 norm structure on L1down, L16o, L7up, worst gate by gap
    worst_gate=max([r for r in rows if r['kind']=='gate_proj'],key=lambda z:z['gap'])['key']
    print('worst gate by gap:',worst_gate,flush=True)
    def normstats(W):
        rn=W.float().norm(dim=1); cn=W.float().norm(dim=0)
        def cv(x): return float(x.std()/x.mean().clamp_min(1e-12)), float(x.max()/x.median().clamp_min(1e-12))
        return cv(rn),cv(cn)
    a2={}
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in ['model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj',worst_gate]:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66h=f.get_tensor(key+'.weight').float()
            Wexh=P41.dequant(fx,key).T.contiguous().float()
            rcv,ccv=normstats(Whf)
            entry=dict(row_cv=round(rcv[0],3),row_maxmed=round(rcv[1],2),col_cv=round(ccv[0],3),col_maxmed=round(ccv[1],2))
            for nm,Wq in [('exp66',W66h),('exl3',Wexh)]:
                E=(Wq-Whf).float()
                rn=E.norm(dim=1); cn=E.norm(dim=0)
                tot=float((E**2).sum())
                def share(v,p): 
                    s,_=torch.sort(v**2,descending=True); return round(float(s[:max(1,int(len(s)*p))].sum()/tot*100),2)
                # row-normalized RMS: rescale Wq rows to W row norms
                sc=(Whf.norm(dim=1)/Wq.norm(dim=1).clamp_min(1e-12))
                Wr=Wq*sc[:,None]
                entry[nm]=dict(top1pct_rows=share(rn,0.01),top10pct_rows=share(rn,0.10),
                               top1pct_cols=share(cn,0.01),top10pct_cols=share(cn,0.10),
                               rms_rows_normmatched=round(float(((Wr-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4))
            a2[key]=entry; print('A2',key,entry,flush=True)
    # ---- A3 Gaussian floor
    C=S8.prepare_codebook(DEV)
    g=torch.Generator(device=DEV).manual_seed(0)
    Gsyn=torch.randn(4096,4096,generator=g,device=DEV)
    Cg=C.float()
    cn2=Cg.square().sum(-1)
    idx=torch.empty(Gsyn.reshape(-1,8).shape[0],dtype=torch.int64,device=DEV)
    Xg=Gsyn.reshape(-1,8)
    for s in range(0,Xg.shape[0],4096):
        xb=Xg[s:s+4096]
        d=torch.addmm(cn2[None,:],xb,Cg.T,beta=1.0,alpha=-2.0).add_(xb.square().sum(-1)[:,None])
        idx[s:s+4096]=d.argmin(-1)
    Qg=Cg[idx].reshape(4096,4096)
    mse=float(((Qg-Gsyn)**2).mean()); sqnr_g=-10*math.log10(mse)
    norms=Cg.norm(dim=1).cpu()
    qs=torch.quantile(norms.float(),torch.tensor([0.,0.1,0.5,0.9,0.99,1.0]))
    try:
        from scipy.stats import chi2
        chi_q=torch.tensor([math.sqrt(float(chi2.ppf(q,8))) for q in (0.001,0.1,0.5,0.9,0.99,0.999)])
    except Exception: chi_q=None
    print('GAUSS sqnr',round(sqnr_g,3),'rms%',round(math.sqrt(mse)*100,2),'Cnorm quantiles',[round(float(x),3) for x in qs],'chi8',[round(float(x),3) for x in chi_q] if chi_q is not None else None,flush=True)
    json.dump(dict(bands=bandout,a2=a2,gauss=dict(sqnr=round(sqnr_g,3),rms_pct=round(math.sqrt(mse)*100,2),
        cnorm_quantiles=[round(float(x),3) for x in qs],chi8=[round(float(x),3) for x in chi_q] if chi_q is not None else None)),
        open('../exp_opt68/results/partA.json','w'),indent=2)
    print('PARTA DONE',round(time.time()-t0,1),flush=True)

if __name__=='__main__': main()
