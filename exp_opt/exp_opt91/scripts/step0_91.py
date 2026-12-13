"""exp91 Step0: C0 per-module table (copied source-labeled from exp90 bakeoff90.jsonl), EXL3 metadata note, OOD3 baseline eval (teacher/v89/exl3hf)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt91/work'); RES=Path('../exp_opt91/results')
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    # C0 copy (source-labeled)
    rows=[json.loads(l) for l in open('../exp_opt90/results/bakeoff90.jsonl') if json.loads(l)['run']=='C0']
    with open(RES/'c0_ref91.jsonl','w') as f:
        for r in rows: f.write(json.dumps(dict(key=r['key'],delta_WT2=r['delta_WT2'],delta_WT2_bulk=r['delta_WT2_bulk'],delta_C4=r['delta_C4'],delta_C4_bulk=r['delta_C4_bulk'],rms=r['rms'],source='exp_opt90/results/bakeoff90.jsonl run=C0'))+'\n')
    # EXL3 metadata
    qc=json.load(open('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/quantization_config.json'))
    meta_rec=dict(exl3_calibration=qc.get('calibration'),dataset_recorded=('dataset' in str(qc).lower() and 'wikitext' in str(qc).lower()),
                  note='quantization_config.json records calibration rows=250 cols=2048 (512k tokens); dataset name NOT recorded in checkpoint')
    with open(RES/'exl3meta91.jsonl','w') as f: f.write(json.dumps(meta_rec)+'\n')
    print('EXL3META',meta_rec,flush=True)
    # OOD3 baseline
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    wins=torch.load(str(WORK/'ood3_windows.pt'),weights_only=False)
    lf=open(RES/'ood3_base91.jsonl','a')
    done={json.loads(l)['model'] for l in open(RES/'ood3_base91.jsonl')} if (RES/'ood3_base91.jsonl').exists() else set()
    teacher_logits=[]
    if 'teacher_bf16' not in done:
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; nts=0.0; nt=0
        for w in wins:
            with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
            teacher_logits.append(lg.half())
            lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long(); nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
            del lg,lp; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
        lf.write(json.dumps(dict(model='teacher_bf16',ood3_ppl=math.exp(nts/nt),ood3_kld=0.0,n_tokens=nt,
                                  dataset='EleutherAI/lambada_openai test (streaming concat)',windows='20x1024'))+'\n'); lf.flush()
        print('teacher OOD3',round(math.exp(nts/nt),3),'%.0fs'%(time.time()-t00),flush=True)
    else:
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device
        for w in wins:
            with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
            teacher_logits.append(lg.half()); del lg; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
    for name,path in [('welq_v89','../exp_opt89/work/model_v89'),('stock_exl3','../exp_opt89/work/model_exl3_hf')]:
        if name in done: continue
        model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; ks=0.0; ns=0.0; nt=0
        for i,w in enumerate(wins):
            with torch.inference_mode(): sl=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
            tl=teacher_logits[i].float()
            lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(tl,-1)
            tgt=w[0,1:].long()
            ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
            del sl,tl,lp_s,lp_t; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
        lf.write(json.dumps(dict(model=name,ood3_ppl=math.exp(ns/nt),ood3_kld=ks/nt,n_tokens=nt))+'\n'); lf.flush()
        print(name,'OOD3',round(math.exp(ns/nt),3),round(ks/nt,4),'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('STEP0 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
