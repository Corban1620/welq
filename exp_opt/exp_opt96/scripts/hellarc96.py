"""exp96 Part2: HellaSwag + ARC acc_norm for v89/v92/v95/EXL3 (N=500, exp95 protocol, batch8 sliced scoring)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt96/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt96/work'); RES=Path('../exp_opt96/results')
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    pad_id=tok.eos_token_id
    tasks={}
    ds=load_dataset('Rowan/hellaswag',split='validation',streaming=True)
    hs=[]
    for ex in ds:
        ctx=(ex['activity_label'].strip()+': '+ex['ctx_a'].strip()+' '+ex['ctx_b'].strip())
        hs.append((ctx,[e.strip() for e in ex['endings']],int(ex['label'])))
        if len(hs)>=500: break
    tasks['hellaswag']=hs
    ds=load_dataset('allenai/ai2_arc','ARC-Challenge',split='test',streaming=True)
    arc=[]
    for ex in ds:
        ch=ex['choices']['text']; lab=ex['choices']['label']
        if ex['answerKey'] not in lab: continue
        arc.append((f"Question: {ex['question'].strip()}\nAnswer:",[c.strip() for c in ch],lab.index(ex['answerKey'])))
        if len(arc)>=500: break
    tasks['arc']=arc
    enc={}
    for name,data in tasks.items():
        enc[name]=[(tok.encode(c,add_special_tokens=False),[tok.encode(' '+x,add_special_tokens=False) for x in chs],ans) for c,chs,ans in data]
    lf=open(RES/'hellarc96.jsonl','a')
    done={(json.loads(l)['task'],json.loads(l)['model']) for l in open(RES/'hellarc96.jsonl')} if (RES/'hellarc96.jsonl').exists() else set()
    for mname,path in [('welq_v89','../exp_opt89/work/model_v89'),('welq_v92','../exp_opt92/work/model_v92'),('welq_v95','../exp_opt95/work/model_v95'),('stock_exl3','../exp_opt89/work/model_exl3_hf')]:
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device
        for task in ['hellaswag','arc']:
            if (task,mname) in done: continue
            seqs=[]; meta=[]
            for ii,(cids,opts,ans) in enumerate(enc[task]):
                for ci,oids in enumerate(opts):
                    ids=(cids+oids)[:1024]
                    seqs.append((ids,len(cids))); meta.append((ii,ci))
            sums={}; counts={}
            B=8
            for s0 in range(0,len(seqs),B):
                chunk=seqs[s0:s0+B]; maxlen=max(len(x[0]) for x in chunk)
                input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long)
                attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
                for r,(ids,cl) in enumerate(chunk): input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
                with torch.inference_mode(): lg=model(input_ids=input_ids.to(dev),attention_mask=attn.to(dev),use_cache=False).logits
                for r,(ids,cl) in enumerate(chunk):
                    ii,ci=meta[s0+r]
                    if len(ids)>cl:
                        tgt=torch.tensor(ids[cl:])
                        lp=torch.log_softmax(lg[r,cl-1:len(ids)-1].float(),-1).cpu()
                        vals=lp.gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
                        sums[(ii,ci)]=float(vals.sum()); counts[(ii,ci)]=int(len(tgt))
                del lg,input_ids,attn; gc.collect(); torch.cuda.empty_cache()
            correct=[]
            for ii,(cids,opts,ans) in enumerate(enc[task]):
                scores=[sums[(ii,ci)]/max(counts[(ii,ci)],1) for ci in range(len(opts))]
                correct.append(1 if int(max(range(len(opts)),key=lambda ci:scores[ci]))==ans else 0)
            rec=dict(task=task,model=mname,acc=sum(correct)/len(correct),n=len(correct),correct=correct)
            lf.write(json.dumps(rec)+chr(10)); lf.flush()
            print(task,mname,'acc %.1f'%(rec['acc']*100),'%.0fs'%(time.time()-t00),flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('HELLARC96 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
