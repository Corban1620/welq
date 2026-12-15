"""exp113 Step2: 4-task downstream zero-shot eval (N=500 exact exp95/96 protocol): Lambada greedy+KLD, HellaSwag, ARC-C, Winogrande."""
import sys,os,json,math,time,gc,torch,argparse
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from diag73 import SRC, DEV
RES=Path('../exp_opt113/results'); WORK=Path('../exp_opt113/work')
def fwd_batch(model,dev,seqs,cls,idxs,pad_id,maxlen_cap=1024):
    chunk=[]
    for k in idxs:
        ids=seqs[k][:maxlen_cap]; cl=min(cls[k],len(ids)); chunk.append((k,ids,cl))
    maxlen=max(len(c[1]) for c in chunk)
    input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long)
    attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
    for r,(_,ids,cl) in enumerate(chunk):
        input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
    with torch.inference_mode():
        lg=model(input_ids=input_ids.to(dev),attention_mask=attn.to(dev),use_cache=False).logits
    return chunk,lg
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--tasks',default='lambada,hellaswag,arc,winogrande')
    args=ap.parse_args(); mname=args.model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t00=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False); pad_id=tok.eos_token_id
    items=torch.load(str(Path('../exp_opt111/work/eval_items111.pt')),weights_only=False)
    path={'teacher_bf16':SRC,'welq_v113':WORK/'model_v113','welq_v112':Path('../exp_opt112/work/model_v112'),'welq_v111':Path('../exp_opt111/work/model_v111'),'welq_v95':Path('../exp_opt95/work/model_v95'),'stock_exl3':Path('../exp_opt89/work/model_exl3_hf')}[mname]
    model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device
    lf=open(RES/'zeroshot113.jsonl','a')
    teacher_ls_path=Path('../exp_opt111/work/teacher_ls111.pt'); teacher_top_path=Path('../exp_opt111/work/teacher_top111.pt')
    for task in args.tasks.split(','):
        if task=='lambada':
            data=items['lambada']
            seqs=[cids+opts[0] for cids,opts,ans,ctx,last in data]
            cls=[len(cids) for cids,opts,ans,ctx,last in data]
            teacher_ls=None
            if mname!='teacher_bf16' and teacher_ls_path.exists(): teacher_ls=torch.load(str(teacher_ls_path),weights_only=False)
            teacher_top=torch.load(str(teacher_top_path),weights_only=False) if teacher_top_path.exists() else None
            n=len(data); correct=[0]*n; top1=[0]*n; klds=[0.0]*(n if mname!='teacher_bf16' else 0); ls_store=[None]*n if mname=='teacher_bf16' else None
            order=sorted(range(n),key=lambda i: len(seqs[i]))
            for s0 in range(0,n,16):
                idxs=order[s0:s0+16]
                chunk,lg=fwd_batch(model,dev,seqs,cls,idxs,pad_id)
                for r,(k,ids,cl) in enumerate(chunk):
                    oids=data[k][1][0]
                    pos=lg[r,cl-1].float()
                    lp=torch.log_softmax(pos,-1)
                    pred=int(lp.argmax()); top1[k]=pred; correct[k]=1 if pred==oids[0] else 0
                    if mname=='teacher_bf16':
                        ls_store[k]=lp.to(torch.float32)
                    else:
                        t_ls=teacher_ls[k]; klds[k]=float((t_ls.exp()*(t_ls-lp)).sum())
                del lg; gc.collect(); torch.cuda.empty_cache()
            if mname=='teacher_bf16':
                torch.save(ls_store,str(teacher_ls_path)); torch.save(top1,str(teacher_top_path)); agree=1.0
            else:
                agree=float(sum(1 for a,b in zip(top1,teacher_top) if a==b)/n) if teacher_top is not None else None
            rec=dict(task='lambada',model=mname,acc=sum(correct)/n,n=n,correct=correct,top1=top1,teacher_agreement=agree,
                     target_kld_mean=(sum(klds)/len(klds) if klds else 0.0),target_kld_vs='teacher_bf16 target-position KL(T||S)',
                     single_token_first_target=int(sum(1 for cids,opts,a,ctx,last in data if len(opts[0])==1)))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print('lambada',mname,'acc %.3f'%(rec['acc']*100),'kld %.4f'%rec['target_kld_mean'],'agree',agree,'%.0fs'%(time.time()-t00),flush=True)
            del seqs,cls; gc.collect(); torch.cuda.empty_cache()
        elif task in ('hellaswag','arc','winogrande'):
            data=items[task]
            seqs=[]; cls=[]; meta=[]
            for ii,(cids,opts,ans) in enumerate(data):
                for ci,oids in enumerate(opts):
                    seqs.append(cids+oids); cls.append(len(cids)); meta.append((ii,ci))
            sums={}; counts={}
            order=sorted(range(len(seqs)),key=lambda i: len(seqs[i]))
            for s0 in range(0,len(seqs),8):
                idxs=order[s0:s0+8]
                chunk,lg=fwd_batch(model,dev,seqs,cls,idxs,pad_id)
                for r,(j,ids,cl) in enumerate(chunk):
                    ii,ci=meta[j]
                    if len(ids)>cl:
                        tgt=torch.tensor(ids[cl:])
                        lp=torch.log_softmax(lg[r,cl-1:len(ids)-1].float().cpu(),-1)
                        vals=lp.gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
                        sums[(ii,ci)]=float(vals.sum()); counts[(ii,ci)]=int(len(tgt))
                del lg; gc.collect(); torch.cuda.empty_cache()
            correct=[]
            for ii,(cids,opts,ans) in enumerate(data):
                scores=[sums[(ii,ci)]/max(counts[(ii,ci)],1) for ci in range(len(opts))]
                correct.append(1 if int(max(range(len(opts)),key=lambda ci:scores[ci]))==ans else 0)
            rec=dict(task=task,model=mname,acc=sum(correct)/len(correct),n=len(correct),correct=correct,scoring='mean_per_token_logprob (acc_norm, exp95/96 protocol)')
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(task,mname,'acc %.3f'%(rec['acc']*100),'%.0fs'%(time.time()-t00),flush=True)
            del seqs,cls,meta,sums,counts; gc.collect(); torch.cuda.empty_cache()
    lf.close(); del model; gc.collect(); torch.cuda.empty_cache()
    print('ZEROSHOT113 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
