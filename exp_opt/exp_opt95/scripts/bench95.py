"""exp95 Step2: 3-benchmark PPL/KLD on model_v95 (from-disk) + teacher/exl3 refs recomputed in-process; v89/v92 rows source-copied."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from fastcore.evalbench import paired_eval, teacher_logits
from diag73 import SRC
from pathlib import Path
WORK=Path('../exp_opt95/work'); RES=Path('../exp_opt95/results')
WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
def main():
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    cache=Path('../exp_opt1/work/eval/2.0')
    benches={'WT2':([torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)],'../exp_opt94/work/tl_WT2.pt'),
             'C4':(torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False),'../exp_opt94/work/tl_C4.pt'),
             'OOD3':(torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False),'../exp_opt94/work/tl_OOD3.pt')}
    lf=open(RES/'bench95.jsonl','a')
    done={(json.loads(l)['bench'],json.loads(l)['model']) for l in open(RES/'bench95.jsonl')} if (RES/'bench95.jsonl').exists() else set()
    for bname,(wins,tlf) in benches.items():
        tl=teacher_logits(wins,vocab,SRC,tlf)
        # teacher self PPL from tl
        nts=0.0; nt=0
        for i,w in enumerate(wins):
            lp=torch.log_softmax(tl[i].float(),-1); tgt=w[0,1:].long()
            nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel(); del lp; gc.collect()
        if (bname,'teacher_bf16') not in done:
            lf.write(json.dumps(dict(bench=bname,model='teacher_bf16',ppl=math.exp(nts/nt),kld=0.0,n_tokens=nt))+chr(10)); lf.flush()
        for name,path in [('welq_v95',WORK/'model_v95'),('stock_exl3','../exp_opt89/work/model_exl3_hf')]:
            if (bname,name) in done: continue
            ppl,kld,n2=paired_eval(path,wins,tl,vocab)
            lf.write(json.dumps(dict(bench=bname,model=name,ppl=ppl,kld=kld,n_tokens=n2))+chr(10)); lf.flush()
            print(bname,name,round(ppl,3),round(kld,4),'%.0fs'%(time.time()-t00),flush=True)
        del tl; gc.collect()
    # source-copied refs: v89/v92 bench rows (exp92 bench92.jsonl) + WT2 handles (exp89)
    b92=[json.loads(l) for l in open('../exp_opt92/results/bench92.jsonl')]
    with open(RES/'bench95_refs.jsonl','w') as f:
        for r in b92:
            f.write(json.dumps(dict(bench=r['bench'],model=r['model'],ppl=r['ppl'],kld=r['kld'],source='exp_opt92/results/bench92.jsonl'))+chr(10))
        for name,src in [('welq_v89','../exp_opt89/results/model_v89.json'),('welq_v92','../exp_opt92/results/model_v92.json')]:
            d=json.load(open(src)); f.write(json.dumps(dict(bench='WT2',model=name,ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],source=src))+chr(10))
    lf.close(); print('BENCH95 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
