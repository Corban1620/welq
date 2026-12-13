"""exp94 eval v2: per-job per-benchmark teacher-logit load/free (RAM-safe); WT2 from exp_opt1 cache converted to fp16 cache file."""
import sys,os,json,math,time,gc,torch,argparse
sys.path[:0]=['../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from fastcore.evalbench import paired_eval
from pathlib import Path
WORK=Path('../exp_opt94/work'); RES=Path('../exp_opt94/results')
def get_tl(bname,wins,vocab):
    cf=WORK/f'tl_{bname}.pt'
    if cf.exists(): return torch.load(str(cf),weights_only=False)
    if bname=='WT2':
        cache=Path('../exp_opt1/work/eval/2.0')
        tl=[]
        for i in range(20):
            d=torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)
            tl.append(d['logits'].half()); del d; gc.collect()
        torch.save(tl,str(cf)); return tl
    # C4/OOD3: compute from SRC
    from transformers import AutoModelForCausalLM
    from diag73 import SRC
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; tl=[]
    for w in wins:
        with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        tl.append(lg.half()); del lg; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    torch.save(tl,str(cf)); return tl
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--jobs',required=True); ap.add_argument('--dirs',default='')
    args=ap.parse_args()
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    cache=Path('../exp_opt1/work/eval/2.0')
    wt2win=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    benches={'WT2':wt2win,
             'C4':torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False),
             'OOD3':torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)}
    lf=open(RES/'patch94.jsonl','a')
    done={json.loads(l)['job'] for l in open(RES/'patch94.jsonl') if 'wt2_ppl' in json.loads(l)} if (RES/'patch94.jsonl').exists() else set()
    for job in args.jobs.split(','):
        if job in done: continue
        path=WORK/f'patch_{job}_dir'
        assert path.exists(), path
        res=dict(job=job)
        for bname,wins in benches.items():
            tl=get_tl(bname,wins,vocab)
            ppl,kld,nt=paired_eval(path,wins,tl,vocab)
            res[f'{bname}_ppl']=ppl; res[f'{bname}_kld']=kld
            del tl; gc.collect(); torch.cuda.empty_cache()
            print(job,bname,round(ppl,3),round(kld,4),'%.0fs'%(time.time()-t00),flush=True)
        qrows=[json.loads(l) for l in open(RES/'patch94_quant.jsonl') if json.loads(l)['job']==job]
        res['n_patched']=len(qrows)
        lf.write(json.dumps(res)+chr(10)); lf.flush()
        print(job,res,'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('EVAL94 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
