"""exp89 Step3.2: OOD generalization on allenai/c4 en validation (streaming), 20x1024 disjoint windows.
Models: BF16 teacher (SRC), welq v89 (model_v89), stock EXL3 (model_exl3_hf). Paired vs teacher logits, vocab crop = eval meta."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results')
def build_windows():
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ds=load_dataset('allenai/c4','en',split='validation',streaming=True)
    texts=[]
    for ex in ds:
        texts.append(ex['text'])
        if len(texts)>=500: break
        if len(texts)%20==0 and len(tok.encode("\n\n".join(texts),add_special_tokens=False))>=20480: break
    ids=tok.encode("\n\n".join(texts),add_special_tokens=False)
    wins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(20)]
    assert len(ids)>=20*1024
    return wins,len(ids)
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    wins,total_tok=build_windows()
    print('OOD c4 windows built, corpus tokens',total_tok,'%.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'ood89.jsonl','a')
    done={json.loads(l)['model'] for l in open(RES/'ood89.jsonl')} if (RES/'ood89.jsonl').exists() else set()
    # teacher pass: store fp16 cropped logits + nll_t
    teacher_logits=[]; nll_t_sum=0.0; ntok=0
    if 'teacher_bf16' not in done:
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device
        for i,w in enumerate(wins):
            ids=w.to(dev)
            with torch.inference_mode(): lg=model(input_ids=ids,use_cache=False).logits[0,:-1,:vocab].float().cpu()
            teacher_logits.append(lg.half())
            lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long()
            nll_t_sum+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); ntok+=tgt.numel()
            del lg,lp; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
        tppl=math.exp(nll_t_sum/ntok)
        lf.write(json.dumps(dict(model='teacher_bf16',ood_ppl=tppl,ood_kld=0.0,teacher_ppl=tppl,n_tokens=ntok,
                                  dataset='allenai/c4 en validation (streaming, first docs until >=20480 tokens (streaming order))',windows='20x1024 disjoint first tokens',
                                  corpus_tokens=total_tok))+'\n'); lf.flush()
        print('teacher OOD PPL',round(tppl,3),'%.0fs'%(time.time()-t00),flush=True)
    else:
        # recompute teacher logits anyway (needed for students) without logging
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; ntok=0
        for w in wins:
            with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
            teacher_logits.append(lg.half()); ntok+=w.shape[1]-1; del lg; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
    for name,path in [('welq_v89',WORK/'model_v89'),('stock_exl3',WORK/'model_exl3_hf')]:
        if name in done: continue
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; ks=0.0; ns=0.0; nt=0
        for i,w in enumerate(wins):
            ids=w.to(dev)
            with torch.inference_mode(): sl=model(input_ids=ids,use_cache=False).logits[0,:-1,:vocab].float().cpu()
            tl=teacher_logits[i].float()
            lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(tl,-1)
            tgt=w[0,1:].long()
            ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
            del sl,tl,lp_s,lp_t; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
        rec=dict(model=name,ood_ppl=math.exp(ns/nt),ood_kld=ks/nt,n_tokens=nt)
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(name,'OOD PPL',round(rec['ood_ppl'],3),'KLD',round(rec['ood_kld'],4),'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('OOD89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
