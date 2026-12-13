import os,sys,json,math,time,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import profile_exl3 as P41
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
HD=Path('../exp_opt68/work/hev2'); HD.mkdir(parents=True,exist_ok=True)
def metrics(Wt,Wq,H):
    E=(Wq-Wt).float().to(DEV); Hg=H.float().to(DEV); Wg=Wt.float().to(DEV)
    hp=CQ.h_weighted_error(E,Hg)/max(CQ.h_weighted_error(Wg,Hg),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wg.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))
def capture_batch(keys,windows):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    grams={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(128,x.shape[0])).long()
            xs=x[idx].float()
            g=(xs.T@xs).cpu()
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
    return grams
def main():
    t0=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    rows=[json.loads(l) for l in open('../exp_opt68/results/gapmap.jsonl')]
    by={r['key']:r for r in rows}
    nan_keys=[r['key'] for r in rows if isinstance(r['sqnr66'],float) and math.isnan(r['sqnr66'])]
    print('nan keys',len(nan_keys),flush=True)
    # capture grams in batches of 9 layers
    for b0 in range(0,36,9):
        keys=[f'model.layers.{l}.mlp.{k}' for l in range(b0,b0+9) for k in ('gate_proj','up_proj')]
        need=[k for k in keys if not (HD/(k.replace('/','_')+'.pt')).exists()]
        if not need: continue
        grams=capture_batch(need,meta['token_ids'])
        for k,g in grams.items(): torch.save((g/(128*len(meta['token_ids']))).half(),HD/(k.replace('/','_')+'.pt'))
        print('batch',b0,'grams saved',round(time.time()-t0,1),flush=True)
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in nan_keys:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66h=f.get_tensor(key+'.weight').float()
            Wt=Whf.T.contiguous(); W66=W66h.T.contiguous(); Wex=P41.dequant(fx,key)
            _p=HD/(key.replace('/','_')+'.pt')
            if not _p.exists(): _p=Path('../exp_opt68/work/hev')/(key.replace('/','_')+'.pt')
            H=torch.load(str(_p),weights_only=True).float(); H=(H+H.T)/2
            m66=metrics(Wt,W66,H); mex=metrics(Wt,Wex,H)
            r=by[key]; r.update(sqnr66=m66['sqnr'],sqnr_exl3=mex['sqnr'],gap=round(mex['sqnr']-m66['sqnr'],3),
                                 rms66=m66['rms'],rms_exl3=mex['rms'],maxd66=m66['maxd'],maxd_exl3=mex['maxd'])
    with open('../exp_opt68/results/gapmap.jsonl','w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    bands={'L0-3':(0,3),'L4-11':(4,11),'L12-23':(12,23),'L24-35':(24,35)}
    bandout={}
    for b,(lo,hi) in bands.items():
        bandout[b]={}
        for fam in ('gate_proj','up_proj','o_proj','down_proj'):
            sel=[r for r in rows if r['kind']==fam and lo<=r['layer']<=hi]
            bandout[b][fam]=dict(n=len(sel),dsqnr=round(sum(r['gap'] for r in sel)/len(sel),2),
                                 drms_pts=round(sum((r['rms66']-r['rms_exl3'])*100 for r in sel)/len(sel),2))
        print(b,bandout[b],flush=True)
    print('TOP15')
    for r in sorted(rows,key=lambda z:-z['gap'])[:15]: print(r)
    json.dump(dict(bands=bandout),open('../exp_opt68/results/bands.json','w'),indent=2)
    print('FIX DONE',round(time.time()-t0,1),flush=True)
if __name__=='__main__': main()
