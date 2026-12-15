"""exp111: build tokenized items for 4 downstream tasks (N=500 first500 Lambada, exact exp95/96 splits)."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt111/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
from diag73 import SRC
def main():
    from transformers import AutoTokenizer
    from datasets import load_dataset
    t0=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    items={}
    ds=load_dataset('EleutherAI/lambada_openai',split='test',streaming=True)
    lam=[]
    for ex in ds:
        text=ex['text'].strip()
        if ' ' not in text: continue
        ctx,last=text.rsplit(' ',1)
        cids=tok.encode(ctx,add_special_tokens=False); oids=tok.encode(' '+last,add_special_tokens=False)
        if not oids: continue
        lam.append((ctx,last,cids,oids))
        if len(lam)>=500: break
    enc_lam=[]
    for ctx,last,cids,oids in lam:
        enc_lam.append((cids,[oids],0,ctx,last))
    items['lambada']=enc_lam
    ds=load_dataset('Rowan/hellaswag',split='validation',streaming=True)
    hs=[]
    for ex in ds:
        ctx=(ex['activity_label'].strip()+': '+ex['ctx_a'].strip()+' '+ex['ctx_b'].strip())
        cids=tok.encode(ctx,add_special_tokens=False)
        opts=[tok.encode(' '+e.strip(),add_special_tokens=False) for e in ex['endings']]
        hs.append((cids,opts,int(ex['label'])))
        if len(hs)>=500: break
    items['hellaswag']=hs
    ds=load_dataset('allenai/ai2_arc','ARC-Challenge',split='test',streaming=True)
    arc=[]
    for ex in ds:
        ch=ex['choices']['text']; lab=ex['choices']['label']
        if ex['answerKey'] not in lab: continue
        ctx=f"Question: {ex['question'].strip()}\nAnswer:"
        cids=tok.encode(ctx,add_special_tokens=False)
        opts=[tok.encode(' '+c.strip(),add_special_tokens=False) for c in ch]
        arc.append((cids,opts,lab.index(ex['answerKey'])))
        if len(arc)>=500: break
    items['arc']=arc
    ds=load_dataset('allenai/winogrande','winogrande_xl',split='validation',streaming=True)
    wg=[]
    for ex in ds:
        sent=ex['sentence']
        if '_' not in sent: continue
        pre,post=sent.split('_',1)
        cids=tok.encode(pre.strip(),add_special_tokens=False)
        opts=[tok.encode(' '+o.strip()+post.strip(),add_special_tokens=False) for o in [ex['option1'],ex['option2']]]
        wg.append((cids,opts,0 if ex['answer']=='1' else 1))
        if len(wg)>=500: break
    items['winogrande']=wg
    torch.save(items,'../exp_opt111/work/eval_items111.pt')
    print('items saved',{k:len(v) for k,v in items.items()},'%.0fs'%(time.time()-t0),flush=True)
if __name__=='__main__': main()
