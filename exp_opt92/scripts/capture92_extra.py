"""exp92 extra grams: calFWE_64, calWT2_64 (diag inputs); 2048-context mix grams for tail modules (M_Mix proportions)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt92/work'); GD=WORK/'grams92'
HOOKMAP={'attn0':'model.layers.0.self_attn.q_proj','attn1':'model.layers.1.self_attn.q_proj','attn21':'model.layers.21.self_attn.v_proj',
 'mlp1':'model.layers.1.mlp.gate_proj','mlp2':'model.layers.2.mlp.gate_proj','mlp7':'model.layers.7.mlp.gate_proj',
 'o16':'model.layers.16.self_attn.o_proj','down1':'model.layers.1.mlp.down_proj','down35':'model.layers.35.mlp.down_proj'}
def capture(model,windows,hookmap,batch=2):
    grams={}; ntok=0
    def mk(gk):
        def hook(mod,inp,out):
            x=inp[0].detach().float().reshape(-1,inp[0].shape[-1])
            g=(x.T@x).cpu()
            grams[gk]=g if gk not in grams else grams[gk]+g
        return hook
    hs=[]; inv={v:k for k,v in hookmap.items()}
    for name,mod in model.named_modules():
        if name in inv and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(inv[name])))
    assert len(hs)==len(hookmap)
    for i in range(0,len(windows),batch):
        b=torch.cat(windows[i:i+batch],dim=0)
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
        ntok+=sum(w.shape[-1] for w in windows[i:i+batch])
    for h in hs: h.remove()
    out={}
    for k,v in grams.items():
        H=(v/ntok).float(); out[k]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[k]).all(),k
    return out,ntok
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time(); GD.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    fewin=[ftoks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(64)]
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wids=tok.encode(text,add_special_tokens=False)
    wt2win=[torch.tensor([wids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(64)]
    # 2048-context windows: C4train 64x2048 (first 131072 tok) + WT2 64x2048 (first 131072 tok)
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)
    c4_2048=[ctoks[i*2048:(i+1)*2048].unsqueeze(0) for i in range(64)]
    wt2_2048=[torch.tensor([wids[i*2048:(i+1)*2048]],dtype=torch.long) for i in range(64)]
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    g,nt=capture(model,fewin,HOOKMAP); torch.save(g,str(GD/'calFWE_64.pt')); print('calFWE_64 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    g,nt=capture(model,wt2win,HOOKMAP); torch.save(g,str(GD/'calWT2_64.pt')); print('calWT2_64 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    tail={'attn0':HOOKMAP['attn0'],'attn1':HOOKMAP['attn1'],'down35':HOOKMAP['down35']}
    g1,nt1=capture(model,c4_2048,tail,batch=1); g2,nt2=capture(model,wt2_2048,tail,batch=1)
    mix2048={k:(g1[k].float()+g2[k].float())/2 for k in tail}
    torch.save(mix2048,str(GD/'calMix_2048ctx.pt')); print('calMix2048 ntok',nt1+nt2,'per-half',nt1,nt2,'%.0fs'%(time.time()-t00),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    print('CAPTURE92_EXTRA DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
