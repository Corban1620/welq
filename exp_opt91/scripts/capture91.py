"""exp91 captures: OOD3 (lambada test) windows + H_eval_OOD3 grams; cal128 grams: C4train / FineWeb-Edu / WT2-train for 9 diag inputs."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt91/work'); GD=WORK/'grams91'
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
    assert len(hs)==len(hookmap),(len(hs),hookmap)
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
    # OOD3 windows: lambada test streaming concat
    ds=load_dataset('EleutherAI/lambada_openai',split='test',streaming=True)
    texts=[]; ids=[]
    for ex in ds:
        texts.append(ex['text'])
        if len(texts)%50==0:
            ids=tok.encode("\n\n".join(texts),add_special_tokens=False)
            if len(ids)>=20480: break
    if not ids: ids=tok.encode("\n\n".join(texts),add_special_tokens=False)
    oodwin=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(20)]
    torch.save(oodwin,str(WORK/'ood3_windows.pt'))
    print('OOD3 windows tokens',len(ids),'docs',len(texts),'%.0fs'%(time.time()-t00),flush=True)
    # FineWeb-Edu 128 windows
    ds=load_dataset('HuggingFaceFW/fineweb-edu','sample-10BT',split='train',streaming=True)
    texts=[]; fids=[]
    for ex in ds:
        texts.append(ex['text'])
        if len(texts)%20==0:
            fids=tok.encode("\n\n".join(texts),add_special_tokens=False)
            if len(fids)>=128*1024: break
    if not fids: fids=tok.encode("\n\n".join(texts),add_special_tokens=False)
    torch.save(torch.tensor(fids[:128*1024],dtype=torch.long),str(WORK/'fineweb_tokens.pt'))
    print('FWE tokens',len(fids),'%.0fs'%(time.time()-t00),flush=True)
    # WT2 train windows 0-127
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    wids=tok.encode(text,add_special_tokens=False)
    wt2win=[torch.tensor([wids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    # C4train first 128 from exp90 tokens
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)
    c4win=[ctoks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(128)]
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    g,nt=capture(model,oodwin,HOOKMAP); torch.save(g,str(GD/'evalOOD3.pt')); print('evalOOD3 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    g,nt=capture(model,c4win,HOOKMAP); torch.save(g,str(GD/'calC4_128.pt')); print('calC4_128 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    fewin=[torch.tensor([fids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    g,nt=capture(model,fewin,HOOKMAP); torch.save(g,str(GD/'calFWE_128.pt')); print('calFWE_128 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    g,nt=capture(model,wt2win,HOOKMAP); torch.save(g,str(GD/'calWT2_128.pt')); print('calWT2_128 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    print('CAPTURE91 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
