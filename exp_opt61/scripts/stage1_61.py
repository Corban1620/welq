import sys,json,math,time,torch
sys.path[:0]=['../exp_opt61/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, rvq16 as R
from rvq16 import quantize_exp55rvq, metrics
from methods import harness as B3
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
def main():
    t0=time.time(); Cb,Cr=R.train_codebooks(); bundle=(Cb,Cr)
    print('codebooks trained',round(time.time()-t0,1),'base bytes',Cb.numel()*2,'resid bytes',Cr.numel()*2,flush=True)
    cap=S8.capture_activations(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    # H_eval for L1 q/k (20 WT2 windows, 128 rows each) like exp59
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
    Hev={k:(lambda X:((X.T@X)/X.shape[0]))(torch.cat(v,0)) for k,v in cape.items()}
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    jobs=[('L0_q','model.layers.0.self_attn.q_proj',B3.load_case('L0').H),
          ('L1_q','model.layers.1.self_attn.q_proj',None),
          ('L1_k','model.layers.1.self_attn.k_proj',None)]
    for l in (1,2,3):
        for kind in ('gate_proj','down_proj'):
            k=f'model.layers.{l}.mlp.{kind}'; X=cap[k]; jobs.append((f'L{l}_{kind}',k,(X.T@X)/X.shape[0]))
    out={}
    for tag,key,H in jobs:
        if H is None:
            X=cap[key]; H=(X.T@X)/X.shape[0]
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Wt=f.get_tensor(key+'.weight').float().T.contiguous()
        Wq,rms=quantize_exp55rvq(Wt,H,bundle); fb=False
        if rms>1.02*base.get(key,9e9) or rms>0.36:
            Wq=R.quantize_rvq(Wt,H,bundle); fb=True
        rec=dict(metrics(Wt,Wq,H),fallback=fb)
        if key in Hev: rec['eval']=metrics(Wt,Wq,(Hev[key]+Hev[key].T)/2)
        out[tag]=rec; print(tag,rec,round(time.time()-t0,1),flush=True)
    json.dump(out,open('../exp_opt61/results/stage1.json','w'),indent=2)

if __name__=='__main__': main()
