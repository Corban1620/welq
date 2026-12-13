"""exp92 Stage2 benchmarks: C4-val + LAMBADA OOD3 paired evals for teacher/v92/v89/exl3hf (WT2 via eval_hf_student separately)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results')
def eval_on(path,wins,teacher_logits,vocab):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; ks=0.0; ns=0.0; nt=0
    for i,w in enumerate(wins):
        with torch.inference_mode(): sl=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        tl=teacher_logits[i].float()
        lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(tl,-1)
        tgt=w[0,1:].long()
        ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
        del sl,tl,lp_s,lp_t; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    return math.exp(ns/nt),ks/nt,nt
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    benches={'C4':torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False),
             'OOD3':torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)}
    models=[('welq_v92',WORK/'model_v92'),('welq_v89','../exp_opt89/work/model_v89'),('stock_exl3','../exp_opt89/work/model_exl3_hf')]
    lf=open(RES/'bench92.jsonl','a')
    done={(json.loads(l)['bench'],json.loads(l)['model']) for l in open(RES/'bench92.jsonl')} if (RES/'bench92.jsonl').exists() else set()
    for bname,wins in benches.items():
        # teacher
        tl=[]; nts=0.0; nt=0
        if (bname,'teacher_bf16') not in done:
            model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            dev=model.device
            for w in wins:
                with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
                tl.append(lg.half())
                lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long(); nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
                del lg,lp; gc.collect()
            del model; gc.collect(); torch.cuda.empty_cache()
            lf.write(json.dumps(dict(bench=bname,model='teacher_bf16',ppl=math.exp(nts/nt),kld=0.0,n_tokens=nt))+'\n'); lf.flush()
            print(bname,'teacher',round(math.exp(nts/nt),3),'%.0fs'%(time.time()-t00),flush=True)
        else:
            model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            dev=model.device
            for w in wins:
                with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
                tl.append(lg.half()); del lg; gc.collect()
            del model; gc.collect(); torch.cuda.empty_cache()
        for name,path in models:
            if (bname,name) in done: continue
            ppl,kld,nt2=eval_on(path,wins,tl,vocab)
            lf.write(json.dumps(dict(bench=bname,model=name,ppl=ppl,kld=kld,n_tokens=nt2))+'\n'); lf.flush()
            print(bname,name,round(ppl,3),round(kld,4),'%.0fs'%(time.time()-t00),flush=True)
        del tl; gc.collect()
    lf.close(); print('BENCH92 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
