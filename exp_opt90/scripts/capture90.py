"""exp90 captures: C4val windows; eval grams (C4,WT2) for 9 diagnostic inputs; cal256_C4train (+256 extra windows);
calWT2 mlp grams (L1,L2,L7). Inputs keyed: attn{L}, mlp{L}, o{L}, down{L}."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt90/work'); GD=WORK/'grams90'
HOOKMAP={  # gram key -> module hook
 'attn0':'model.layers.0.self_attn.q_proj','attn1':'model.layers.1.self_attn.q_proj','attn21':'model.layers.21.self_attn.v_proj',
 'mlp1':'model.layers.1.mlp.gate_proj','mlp2':'model.layers.2.mlp.gate_proj','mlp7':'model.layers.7.mlp.gate_proj',
 'o16':'model.layers.16.self_attn.o_proj','down1':'model.layers.1.mlp.down_proj','down35':'model.layers.35.mlp.down_proj'}
def stream_tokens(split,need,max_docs=20000):
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ds=load_dataset('allenai/c4','en',split=split,streaming=True)
    texts=[]; ids=[]
    for ex in ds:
        texts.append(ex['text'])
        if len(texts)%20==0:
            ids=tok.encode("\n\n".join(texts),add_special_tokens=False)
            if len(ids)>=need: break
        if len(texts)>=max_docs: break
    if not ids: ids=tok.encode("\n\n".join(texts),add_special_tokens=False)
    return ids
def capture(model,windows,hookmap):
    grams={}; ntok=0
    def mk(gk):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[gk]=g if gk not in grams else grams[gk]+g
        return hook
    hs=[]
    inv={v:k for k,v in hookmap.items()}
    for name,mod in model.named_modules():
        if name in inv and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(inv[name])))
    assert len(hs)==len(hookmap),(len(hs),hookmap)
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
    for h in hs: h.remove()
    out={}
    for k,v in grams.items():
        H=(v/ntok).float(); out[k]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[k]).all(),k
    return out,ntok
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time(); GD.mkdir(parents=True,exist_ok=True)
    # windows
    val_ids=stream_tokens('validation',20480)
    valwin=[torch.tensor([val_ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(20)]
    torch.save(valwin,str(WORK/'c4val_windows.pt'))
    print('c4val windows built tokens',len(val_ids),'%.0fs'%(time.time()-t00),flush=True)
    tr_ids=stream_tokens('train',512*1024)
    torch.save(torch.tensor(tr_ids,dtype=torch.long),str(WORK/'c4train_tokens.pt'))
    cal256=[torch.tensor([tr_ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    extra256=[torch.tensor([tr_ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256,512)]
    print('c4train tokens',len(tr_ids),'%.0fs'%(time.time()-t00),flush=True)
    cache=Path('../exp_opt1/work/eval/2.0')
    wt2win=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    # WT2 cal windows (wikitext train first 256, disjoint from eval starts)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    wids=tok.encode(text,add_special_tokens=False)
    wt2cal=[torch.tensor([wids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    assert not ({tuple(w[0,:16].tolist()) for w in wt2cal}&eval_starts)
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    g,nt=capture(model,valwin,HOOKMAP); torch.save(g,str(GD/'evalC4.pt')); print('evalC4 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    g,nt=capture(model,wt2win,HOOKMAP); torch.save(g,str(GD/'evalWT2.pt')); print('evalWT2 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    g,nt=capture(model,cal256,HOOKMAP); torch.save(g,str(GD/'calC4_256.pt')); print('calC4_256 ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    sub={k:HOOKMAP[k] for k in ('attn21','o16','down1','down35')}
    g,nt=capture(model,extra256,sub); torch.save(g,str(GD/'calC4_extra256.pt')); print('calC4_extra ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    sub2={k:HOOKMAP[k] for k in ('mlp1','mlp2','mlp7')}
    g,nt=capture(model,wt2cal,sub2); torch.save(g,str(GD/'calWT2_mlp.pt')); print('calWT2_mlp ntok',nt,'%.0fs'%(time.time()-t00),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    print('CAPTURE90 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
