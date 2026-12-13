"""exp87 captures: cal256 mlp_in grams (36 layers, gate hook) + eval20 grams (v all36, mlp diag6)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt87/work')
def capture(model,keys,windows,tag):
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
    assert len(hs)==len(keys),(len(hs),len(keys))
    t0=time.time()
    for i,w in enumerate(windows):
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
        if i%32==0: print(tag,i,'%.0fs'%(time.time()-t0),flush=True)
    for h in hs: h.remove()
    out={}
    for k,v in grams.items():
        H=(v/ntok).float(); H=((H+H.T)/2).contiguous()
        assert torch.isfinite(H).all(), k
        out[k]=H
    return out,ntok
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
    from datasets import load_dataset
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    wins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    assert not ({tuple(w[0,:16].tolist()) for w in wins}&eval_starts)
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    gkeys=[f'model.layers.{L}.mlp.gate_proj' for L in range(36)]
    cal,ntok=capture(model,gkeys,wins,'cal256mlp')
    print('cal256 mlp ntok',ntok,'%.0fs'%(time.time()-t00),flush=True)
    torch.save(cal,str(WORK/'grams87_cal256_mlp.pt'))
    cache=Path('../exp_opt1/work/eval/2.0')
    ewindows=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    vkeys=[f'model.layers.{L}.self_attn.v_proj' for L in range(36)]
    diag_layers=[1,3,12,16,28,34]
    ekeys=vkeys+[f'model.layers.{L}.mlp.gate_proj' for L in diag_layers]
    ev,ntok2=capture(model,ekeys,ewindows,'eval20')
    print('eval20 ntok',ntok2,'%.0fs'%(time.time()-t00),flush=True)
    torch.save(ev,str(WORK/'grams87_eval.pt'))
    del model; gc.collect(); torch.cuda.empty_cache()
    print('CAPTURE87 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
