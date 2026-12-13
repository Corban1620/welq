"""exp96 Part1: full-split Lambada greedy + leapfrog/drop + target-position diagnostics for 5 models."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt96/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt96/work'); RES=Path('../exp_opt96/results')
MODELS=[('teacher_bf16',SRC),('welq_v95','../exp_opt95/work/model_v95'),('welq_v92','../exp_opt92/work/model_v92'),
        ('welq_v89','../exp_opt89/work/model_v89'),('stock_exl3','../exp_opt89/work/model_exl3_hf')]
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    pad_id=tok.eos_token_id
    ds=load_dataset('EleutherAI/lambada_openai',split='test',streaming=True)
    items=[]
    for ex in ds:
        text=ex['text'].strip()
        if ' ' not in text: continue
        ctx,last=text.rsplit(' ',1)
        cids=tok.encode(ctx,add_special_tokens=False); oids=tok.encode(' '+last,add_special_tokens=False)
        if not oids: continue
        items.append((ctx,last,cids,oids))
    print('lambada items',len(items),'%.0fs'%(time.time()-t00),flush=True)
    torch.save([(c,l) for c,l,_,_ in items],str(WORK/'lambada_texts.pt'))
    lf=open(RES/'lambada96.jsonl','a')
    done={(json.loads(l)['model'],json.loads(l)['subset']) for l in open(RES/'lambada96.jsonl')} if (RES/'lambada96.jsonl').exists() else set()
    first500={}
    for mname,path in MODELS:
        pending=[s for s in ['first500','full'] if (mname,s) not in done]
        if not pending: continue
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device
        correct=[]; top1=[]; nlls=[]; margins=[]; lstds=[]; lrms=[]; top2_store={}; tdist=[]
        B=16
        for s0 in range(0,len(items),B):
            chunk=items[s0:s0+B]
            seqs=[c+o for _,_,c,o in chunk]; maxlen=max(len(s) for s in seqs)
            input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long)
            attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
            for r,ids in enumerate(seqs): input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
            with torch.inference_mode(): lg=model(input_ids=input_ids.to(dev),attention_mask=attn.to(dev),use_cache=False).logits
            for r,(ctx,last,cids,oids) in enumerate(chunk):
                gi=s0+r; cl=len(cids)
                pos_logits=torch.log_softmax(lg[r,cl-1].float(),-1).cpu()
                topv,topi=torch.topk(pos_logits,2)
                pred=int(topi[0]); top1.append(pred)
                correct.append(1 if pred==oids[0] else 0)
                tgt=torch.tensor(oids)
                _clp=torch.log_softmax(lg[r,cl-1:cl-1+len(oids)].float(),-1).cpu()
                vals=_clp.gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
                nlls.append(float(-vals.mean()))
                margins.append(float(topv[0]-topv[1])); lstds.append(float(pos_logits.std())); lrms.append(float(pos_logits.pow(2).mean().sqrt()))
                if gi<500:
                    top2_store[gi]=[(int(topi[0]),round(float(topv[0].exp()),4)),(int(topi[1]),round(float(topv[1].exp()),4))]
                    if mname=='teacher_bf16': tdist.append(pos_logits.half())
            del lg,input_ids,attn; gc.collect(); torch.cuda.empty_cache()
        del model; gc.collect(); torch.cuda.empty_cache()
        for subset,sel in [('first500',list(range(min(500,len(items))))),('full',list(range(len(items))))]:
            if (mname,subset) in done: continue
            acc=sum(correct[i] for i in sel)/len(sel)
            rec=dict(model=mname,subset=subset,n=len(sel),acc=acc,
                     correct=[correct[i] for i in sel],top1=[top1[i] for i in sel],
                     mean_nll=round(sum(nlls[i] for i in sel)/len(sel),4),
                     mean_margin=round(sum(margins[i] for i in sel)/len(sel),4),
                     mean_logit_std=round(sum(lstds[i] for i in sel)/len(sel),4),
                     mean_logit_rms=round(sum(lrms[i] for i in sel)/len(sel),4))
            lf.write(json.dumps(rec)+chr(10)); lf.flush()
            print(mname,subset,'acc %.3f'%(acc*100),'%.0fs'%(time.time()-t00),flush=True)
        first500[mname]=dict(correct=correct[:500],top1=top1[:500],top2=top2_store,
                             single=[1 if len(items[i][3])==1 else 0 for i in range(500)],
                             nll=nlls[:500],margin=margins[:500])
        if mname=='teacher_bf16' and tdist: torch.save(tdist,str(WORK/'teacher_dist500.pt'))
        del correct,top1,nlls,margins,lstds,lrms,top2_store,tdist; gc.collect()
    lf.close()
    json.dump({k:{kk:vv for kk,vv in v.items() if kk!='top2'} for k,v in first500.items()},open(str(WORK/'lambada96_first500.json'),'w'))
    json.dump({k:v['top2'] for k,v in first500.items()},open(str(WORK/'lambada96_top2.json'),'w'))
    print('LAMBADA96 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
