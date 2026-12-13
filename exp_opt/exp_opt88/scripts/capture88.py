"""exp88 capture: eval20 mlp_in grams for L0-3 (gate hook)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt88/work')
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    cache=Path('../exp_opt1/work/eval/2.0')
    windows=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    keys=[f'model.layers.{L}.mlp.gate_proj' for L in range(4)]
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    grams={}; ntok=0
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[k]=g if k not in grams else grams[k]+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==4
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
    for h in hs: h.remove()
    del model; gc.collect(); torch.cuda.empty_cache()
    out={}
    for k,v in grams.items():
        H=(v/ntok).float(); out[k]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[k]).all()
    torch.save(out,str(WORK/'grams88_eval_mlp03.pt'))
    print('CAPTURE88 DONE ntok',ntok,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
