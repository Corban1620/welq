"""exp96 analysis: per-model short-prompt KLD (first500), leapfrog/drop decomposition, multi-token split, error examples."""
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
    t00=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    pad_id=tok.eos_token_id
    texts=torch.load(str(WORK/'lambada_texts.pt'),weights_only=False)[:500]
    items=[(c,l,tok.encode(c,add_special_tokens=False),tok.encode(' '+l,add_special_tokens=False)) for c,l in texts]
    tdist=torch.load(str(WORK/'teacher_dist500.pt'),weights_only=False)
    lf=open(RES/'kld96.jsonl','a')
    done={json.loads(l)['model'] for l in open(RES/'kld96.jsonl')} if (RES/'kld96.jsonl').exists() else set()
    for mname,path in MODELS:
        if mname in done: continue
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; klds=[]
        B=16
        for s0 in range(0,len(items),B):
            chunk=items[s0:s0+B]
            seqs=[c+o for _,_,c,o in chunk]; maxlen=max(len(s) for s in seqs)
            input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long)
            attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
            for r,ids in enumerate(seqs): input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
            with torch.inference_mode(): lg=model(input_ids=input_ids.to(dev),attention_mask=attn.to(dev),use_cache=False).logits
            for r,(ctx,last,cids,oids) in enumerate(chunk):
                pl=lg[r,len(cids)-1].float()
                lp_s=torch.log_softmax(pl,-1)
                lp_t=torch.log_softmax(tdist[s0+r].float().to(dev),-1)
                klds.append(float((lp_t.exp()*(lp_t-lp_s)).sum()))
            del lg,input_ids,attn; gc.collect(); torch.cuda.empty_cache()
        del model; gc.collect(); torch.cuda.empty_cache()
        rec=dict(model=mname,mean_targetpos_kld=round(sum(klds)/len(klds),4),n=len(klds))
        lf.write(json.dumps(rec)+chr(10)); lf.flush()
        print(mname,rec,'%.0fs'%(time.time()-t00),flush=True)
    lf.close()
    # decomposition + examples
    lam=[json.loads(l) for l in open(RES/'lambada96.jsonl')]
    by={(r['model'],r['subset']):r for r in lam}
    first=json.load(open(str(WORK/'lambada96_first500.json')))
    top2=json.load(open(str(WORK/'lambada96_top2.json')))
    lf=open(RES/'decomp96.jsonl','a')
    for subset in ['first500','full']:
        t=by[('teacher_bf16',subset)]
        for mname in ['welq_v95','welq_v92','welq_v89','stock_exl3']:
            r=by[(mname,subset)]
            tc=t['correct']; qc=r['correct']
            l=sum(1 for a,b in zip(qc,tc) if a==1 and b==0); d=sum(1 for a,b in zip(qc,tc) if a==0 and b==1)
            vol=l+d; agree=sum(1 for a,b in zip(r['top1'],t['top1']) if a==b)/len(tc)
            rec=dict(model=mname,subset=subset,n=len(tc),acc=r['acc'],teacher_acc=t['acc'],
                     leapfrogs=l,drops=d,vol=vol,f=round(l/vol,4) if vol else 0.0,top1_agree=round(agree,4))
            lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
            # multi-token split (first500 only, from first500 single flags)
            if subset=='first500':
                sg=first[mname]['single']
                for lab,sel in [('single',1),('multi',0)]:
                    idx=[i for i in range(500) if sg[i]==sel]
                    acc_s=sum(qc[i] for i in idx)/max(len(idx),1)
                    lf.write(json.dumps(dict(model=mname,subset=f'first500_{lab}',n=len(idx),acc=acc_s))+chr(10))
    lf.close()
    # examples
    tc=first['teacher_bf16']['correct']; xc=first['stock_exl3']['correct']; vc=first['welq_v95']['correct']
    def fmt_top2(mname,i):
        t2=top2[mname][str(i)]
        return ', '.join(f"{tok.decode([tid])!r}:{p:.2f}" for tid,p in t2)
    ex=[]
    for i in range(500):
        if tc[i]==1 and xc[i]==1 and vc[i]==0 and len(ex)<10:
            ctx,last=texts[i]
            ex.append(dict(cat='a_drop',i=i,ctx_tail=ctx[-90:],target=last,
                           teacher_top2=fmt_top2('teacher_bf16',i),v95_top2=fmt_top2('welq_v95',i),exl3_top2=fmt_top2('stock_exl3',i)))
    exb=[]
    for i in range(500):
        if tc[i]==0 and xc[i]==1 and vc[i]==0 and len(exb)<5:
            ctx,last=texts[i]
            exb.append(dict(cat='b_leapfrog',i=i,ctx_tail=ctx[-90:],target=last,
                            teacher_top2=fmt_top2('teacher_bf16',i),v95_top2=fmt_top2('welq_v95',i),exl3_top2=fmt_top2('stock_exl3',i)))
    with open(RES/'examples96.jsonl','w') as f:
        for e in ex+exb: f.write(json.dumps(e)+chr(10))
    print('examples a',len(ex),'b',len(exb),'DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
