"""exp85 Part A3: real X_quant vs X_fp16 output-error check on worst-3 v_proj layers."""
import sys,os,json,torch,time,gc
sys.path[:0]=['../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt85/work'); RES=Path('../exp_opt85/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); V83=Path('../exp_opt83/work/model_v83')
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    recs=[json.loads(l) for l in open(RES/'bulk85.jsonl')]
    worst=sorted([r for r in recs if r['kind']=='v_proj'],key=lambda x:x['delta_bulk'])[:3]
    keys=[r['key'] for r in worst]
    print('worst v by delta_bulk',[(k,round(r['delta_bulk'],3)) for k,r in zip(keys,worst)],flush=True)
    cache=Path('../exp_opt1/work/eval/2.0')
    windows=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    from transformers import AutoModelForCausalLM
    def capture(base):
        model=AutoModelForCausalLM.from_pretrained(str(base),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        acts={k:[] for k in keys}
        def mk(k):
            def hook(mod,inp,out):
                x=inp[0].detach()
                if x.ndim==3: x=x[0]
                acts[k].append(x.float().cpu())
            return hook
        hs=[]
        for name,mod in model.named_modules():
            if name in keys: hs.append(mod.register_forward_hook(mk(name)))
        for w in windows:
            with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        for h in hs: h.remove()
        del model; gc.collect(); torch.cuda.empty_cache()
        return {k:torch.cat(v,0) for k,v in acts.items()}
    Xq=capture(V83); Xf=capture(SRC)
    out=[]
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in keys:
            W=get_w(SRC,key).float().to(DEV); Ww=get_w(V83,key).float().to(DEV); We=P41.dequant(fx,key).T.contiguous().to(torch.bfloat16).float().to(DEV)
            r={}
            for tag,X in [('Xquant',Xq[key]),('Xfp16',Xf[key])]:
                Xg=X.to(DEV)
                base=float(((W@Xg.T)**2).sum().sqrt())
                ew=float((((Ww-W)@Xg.T)**2).sum().sqrt())/base
                ee=float((((We-W)@Xg.T)**2).sum().sqrt())/base
                r[tag]=dict(welq_err=round(ew,4),exl3_err=round(ee,4),ratio=round(ew/max(ee,1e-30),3))
                del Xg
            out.append(dict(key=key,**r)); print(key,r,flush=True)
            del W,Ww,We; gc.collect(); torch.cuda.empty_cache()
    json.dump(out,open(RES/'xquant85.json','w'),indent=2)
    print('XQUANT85 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
