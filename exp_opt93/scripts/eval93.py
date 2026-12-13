"""exp93: evaluate built patch dirs on WT2 (subprocess) + C4/Lambada (in-process), write patch93.jsonl rows."""
import sys,os,json,math,time,gc,torch,subprocess
sys.path[:0]=['../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt93/work'); RES=Path('../exp_opt93/results')
def eval_bench(path,wins,teacher_logits,vocab):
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
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    benches={'C4':torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False),
             'OOD3':torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)}
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    lf=open(RES/'patch93.jsonl','a')
    done={json.loads(l)['job'] for l in open(RES/'patch93.jsonl') if 'wt2_ppl' in json.loads(l)} if (RES/'patch93.jsonl').exists() else set()
    tels={}
    for bname,wins in benches.items():
        cachef=WORK/f'teacher_{bname}.pt'
        if cachef.exists(): tels[bname]=torch.load(str(cachef),weights_only=False)
        else:
            from transformers import AutoModelForCausalLM
            model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            dev=model.device; tl=[]
            for w in wins:
                with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
                tl.append(lg.half()); del lg; gc.collect()
            del model; gc.collect(); torch.cuda.empty_cache()
            torch.save(tl,str(cachef)); tels[bname]=tl
    for job in ['P3','P4']:
        if job in done: continue
        path=WORK/f'patch_{job}_dir'
        assert path.exists(), path
        outj=RES/f'patch_{job}_wt2.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(path),'--out',str(outj)],capture_output=True,text=True,env=env)
        assert r.returncode==0, r.stderr[-400:]
        dwt=json.load(open(outj))
        res=dict(job=job,wt2_ppl=dwt['wt2_student_ppl'],wt2_kld=dwt['wt2_kld_nats'])
        for bname,wins in benches.items():
            ppl,kld,nt2=eval_bench(path,wins,tels[bname],vocab)
            res[f'{bname}_ppl']=ppl; res[f'{bname}_kld']=kld
        # n_patched from quant rows
        qrows=[json.loads(l) for l in open(RES/'patch93_quant.jsonl') if json.loads(l)['job']==job]
        res['n_patched']=len(qrows)
        lf.write(json.dumps(res)+chr(10)); lf.flush()
        print(job,res,'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('EVAL93 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
