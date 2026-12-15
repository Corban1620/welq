"""exp113 Step2: 3-benchmark paired 20x1024 PPL/KLD (WT2, C4, LAMBADA-OOD3) for a given model."""
import sys,os,json,math,time,gc,torch,argparse
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from diag73 import SRC, DEV
RES=Path('../exp_opt113/results'); WORK=Path('../exp_opt113/work')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--benches',default='WT2,C4,OOD3')
    args=ap.parse_args(); mname=args.model
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    cache=Path('../exp_opt1/work/eval/2.0')
    wpath={'WT2':('list',[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)],'../exp_opt94/work/tl_WT2.pt'),
           'C4':('file','../exp_opt90/work/c4val_windows.pt','../exp_opt94/work/tl_C4.pt'),
           'OOD3':('file','../exp_opt91/work/ood3_windows.pt','../exp_opt94/work/tl_OOD3.pt')}
    lf=open(RES/'bench113.jsonl','a')
    model=None
    if mname!='teacher_bf16':
        path={'welq_v113':WORK/'model_v113','welq_v112':Path('../exp_opt112/work/model_v112'),'welq_v111':Path('../exp_opt111/work/model_v111'),'welq_v95':Path('../exp_opt95/work/model_v95'),'stock_exl3':Path('../exp_opt89/work/model_exl3_hf')}[mname]
        from transformers import AutoModelForCausalLM
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device
    for bname in args.benches.split(','):
        kind,src,tlf=wpath[bname]
        wins=src if kind=='list' else torch.load(src,weights_only=False)
        tl=torch.load(tlf,weights_only=False,map_location='cpu')
        assert len(tl)==len(wins)
        if mname=='teacher_bf16':
            ns=0.0; nt=0
            for i,w in enumerate(wins):
                lp=torch.log_softmax(tl[i].float(),-1); tgt=w[0,1:].long()
                ns+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel(); del lp
            rec=dict(bench=bname,model=mname,ppl=math.exp(ns/nt),kld=0.0,n_tokens=nt,eval_t0=round(time.time()-t00,1))
        else:
            ns=0.0; ks=0.0; nt=0
            for i,w in enumerate(wins):
                with torch.inference_mode():
                    sl=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
                t=tl[i].float()
                lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(t,-1); tgt=w[0,1:].long()
                ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
                del sl,t,lp_s,lp_t; gc.collect()
            rec=dict(bench=bname,model=mname,ppl=math.exp(ns/nt),kld=ks/nt,n_tokens=nt,eval_t0=round(time.time()-t00,1))
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(bname,mname,round(rec['ppl'],4),round(rec['kld'],5),nt,'%.0fs'%(time.time()-t00),flush=True)
        del tl; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    if model is not None: del model; gc.collect(); torch.cuda.empty_cache()
    print('BENCH113 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
