"""exp95 Step3: zero-shot downstream accuracy — Lambada greedy, HellaSwag acc_norm, ARC-Challenge acc_norm (+Winogrande if available)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt95/work'); RES=Path('../exp_opt95/results')
def load_items(tok):
    from datasets import load_dataset
    items={}
    ds=load_dataset('EleutherAI/lambada_openai',split='test',streaming=True)
    lam=[]
    for ex in ds:
        text=ex['text'].strip()
        if ' ' not in text: continue
        ctx,last=text.rsplit(' ',1)
        lam.append((ctx,last))
        if len(lam)>=500: break
    items['lambada']=lam
    ds=load_dataset('Rowan/hellaswag',split='validation',streaming=True)
    hs=[]
    for ex in ds:
        ctx=(ex['activity_label'].strip()+': '+ex['ctx_a'].strip()+' '+ex['ctx_b'].strip())
        hs.append((ctx,[e.strip() for e in ex['endings']],int(ex['label'])))
        if len(hs)>=500: break
    items['hellaswag']=hs
    ds=load_dataset('allenai/ai2_arc','ARC-Challenge',split='test',streaming=True)
    arc=[]
    for ex in ds:
        ch=ex['choices']['text']; lab=ex['choices']['label']
        if ex['answerKey'] not in lab: continue
        arc.append((f"Question: {ex['question'].strip()}\nAnswer:",[c.strip() for c in ch],lab.index(ex['answerKey'])))
        if len(arc)>=500: break
    items['arc']=arc
    try:
        ds=load_dataset('allenai/winogrande','winogrande_xl',split='validation',streaming=True)
        wg=[]
        for ex in ds:
            sent=ex['sentence']
            if '_' not in sent: continue
            pre,post=sent.split('_',1)
            wg.append((pre.strip(),post.strip(),[ex['option1'].strip(),ex['option2'].strip()],0 if ex['answer']=='1' else 1))
            if len(wg)>=500: break
        items['winogrande']=wg
    except Exception as e:
        print('winogrande unavailable:',type(e).__name__,str(e)[:150],flush=True)
    return items
def prepare(tok,items):
    # tokenize all (ctx, choices) into id lists once
    out={}
    for name,data in items.items():
        enc=[]
        for entry in data:
            if name=='lambada':
                ctx,last=entry
                cids=tok.encode(ctx,add_special_tokens=False); oids=tok.encode(' '+last,add_special_tokens=False)
                enc.append((cids,[oids],0))
            elif name=='winogrande':
                pre,post,opts,_=entry
                cids=tok.encode(pre,add_special_tokens=False)
                enc.append((cids,[tok.encode(' '+o+post,add_special_tokens=False) for o in opts],entry[3]))
            else:
                ctx,choices,ans=entry
                cids=tok.encode(ctx,add_special_tokens=False)
                enc.append((cids,[tok.encode(' '+c,add_special_tokens=False) for c in choices],ans))
        out[name]=enc
    return out
def score_model(model,enc_items,pad_id,batch=16):
    dev=model.device
    correct=[]; lls=[]
    # flatten (item, choice) sequences
    seqs=[]; meta=[]
    for ii,(cids,opts,ans) in enumerate(enc_items):
        for ci,oids in enumerate(opts):
            ids=cids+oids
            if len(ids)>1024: 
                ids=ids[:1024]; oids=oids[:max(1,1024-len(cids))]
            seqs.append((ids,len(cids))); meta.append((ii,ci,ans))
    sums={}; counts={}
    greedy_ok={}
    for s0 in range(0,len(seqs),batch):
        chunk=seqs[s0:s0+batch]
        maxlen=max(len(x[0]) for x in chunk)
        input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long)
        attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
        for r,(ids,cl) in enumerate(chunk):
            input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
        with torch.inference_mode():
            lg=model(input_ids=input_ids.to(dev),attention_mask=attn.to(dev),use_cache=False).logits.float()
        lp=torch.log_softmax(lg,-1).cpu()
        for r,(ids,cl) in enumerate(chunk):
            ii,ci,ans=meta[s0+r]
            if len(ids)>cl:
                tgt=torch.tensor(ids[cl:])
                vals=lp[r,cl-1:len(ids)-1].gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
                sums[(ii,ci)]=float(vals.sum()); counts[(ii,ci)]=int(len(tgt))
                if ci==0 and False: pass
            # greedy first-token check handled per-item below via choice0 sequence start
        del lg,lp,input_ids,attn; gc.collect(); torch.cuda.empty_cache()
    # per-item means + greedy (first-token argmax recomputed from stored? do second pass only for lambada greedy via argmax at ctx end: reuse sums structure not available -> handled by caller variant)
    return sums,counts
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t00=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    pad_id=tok.eos_token_id
    items=load_items(tok)
    enc=prepare(tok,items)
    lf=open(RES/'zeroshot95.jsonl','a')
    done={(json.loads(l)['task'],json.loads(l)['model']) for l in open(RES/'zeroshot95.jsonl')} if (RES/'zeroshot95.jsonl').exists() else set()
    models=[('teacher_bf16',SRC),('welq_v95',WORK/'model_v95'),('stock_exl3','../exp_opt89/work/model_exl3_hf')]
    results={}
    for mname,path in models:
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        for task in ['lambada','hellaswag','arc','winogrande']:
            if task not in enc: continue
            if (task,mname) in done: continue
            sums,counts=score_model(model,enc[task],pad_id,batch=4)
            # greedy accuracy for lambada: argmax first cont token == cont[0] -- recompute via sums not possible; use mean-ll argmax over single choice = always correct -> instead do dedicated greedy pass below
            n=len(enc[task]); correct=[]
            tot_ll=0.0; tot_tok=0
            for ii,(cids,opts,ans) in enumerate(enc[task]):
                scores=[sums[(ii,ci)]/max(counts[(ii,ci)],1) for ci in range(len(opts))]
                correct.append(1 if int(max(range(len(opts)),key=lambda ci:scores[ci]))==ans else 0)
                if task=='lambada':
                    tot_ll+=sums[(ii,0)]; tot_tok+=counts[(ii,0)]
            acc=sum(correct)/n
            results[(task,mname)]=correct
            rec=dict(task=task,model=mname,acc=acc,n=n,correct=correct)
            if task=='lambada': rec['mean_target_ll']=tot_ll/max(tot_tok,1)
            lf.write(json.dumps(rec)+chr(10)); lf.flush()
            print(task,mname,'acc %.3f'%(acc*100),'%.0fs'%(time.time()-t00),flush=True)
        # lambada greedy first-word accuracy (dedicated forward per item, batched)
        if ('lambada_greedy',mname) not in done:
            enc_l=enc['lambada']; ok=0
            glist=[]
            for s0 in range(0,len(enc_l),16):
                chunk=enc_l[s0:s0+16]
                seqs=[c+o[0] for c,o,a in chunk]; maxlen=max(len(s) for s in seqs)
                input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long); attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
                for r,ids in enumerate(seqs): input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
                with torch.inference_mode(): lg=model(input_ids=input_ids.to(DEV),attention_mask=attn.to(DEV),use_cache=False).logits
                for r,(c,o,a) in enumerate(chunk):
                    pred=int(lg[r,len(c)-1].argmax())
                    glist.append(1 if pred==o[0][0] else 0)
                    if pred==o[0][0]: ok+=1
                del lg; gc.collect(); torch.cuda.empty_cache()
            rec=dict(task='lambada_greedy',model=mname,acc=ok/len(enc_l),n=len(enc_l),correct=glist)
            lf.write(json.dumps(rec)+chr(10)); lf.flush()
            print('lambada_greedy',mname,'acc %.3f'%(ok/len(enc_l)*100),'%.0fs'%(time.time()-t00),flush=True)
            results[('lambada_greedy',mname)]=[1 if False else 0]*len(enc_l)  # placeholder; correctness recomputed below via stored? (acc only)
        del model; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('ZEROSHOT95 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
