"""exp96 Part3: 7-family + 4-band swaps (model_v95 -> EXL3) on Lambada first-500: greedy acc, agreement, target-pos KLD, margin."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt96/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt96/work'); RES=Path('../exp_opt96/results')
V95=Path('../exp_opt95/work/model_v95'); EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
FAMS={'q':'self_attn.q_proj','k':'self_attn.k_proj','v':'self_attn.v_proj','o':'self_attn.o_proj','gate':'mlp.gate_proj','up':'mlp.up_proj','down':'mlp.down_proj'}
def build_swap(keys):
    SCRATCH=WORK/'swap_tmp'
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(V95,SCRATCH,copy_function=os.link)
    wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
    wm_x=json.load(open(EXL3HF/'model.safetensors.index.json'))['weight_map']
    by={}
    for key in keys: by.setdefault(wm[key+'.weight'],[]).append(key)
    for shard,ks_ in by.items():
        sp=SCRATCH/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, r0.stderr[-300:]
        os.replace(dst,sp)
        xshards={}
        for key in ks_: xshards.setdefault(wm_x[key+'.weight'],[]).append(key)
        xdata={}
        for xs,xks in xshards.items():
            with safe_open(str(EXL3HF/xs),framework='pt') as sf:
                for key in xks: xdata[key]=sf.get_tensor(key+'.weight')
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base_off=8+hlen
        with open(sp,'r+b') as fh:
            for key in ks_:
                Wt=xdata[key]
                fh.seek(base_off+hdr[key+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        del xdata; gc.collect()
    return SCRATCH
def eval_swap(path,items,tdist,teacher_top1,pad_id):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; correct=[]; agree=[]; klds=[]; margins=[]
    B=16
    for s0 in range(0,len(items),B):
        chunk=items[s0:s0+B]
        seqs=[c+o for _,_,c,o in chunk]; maxlen=max(len(s) for s in seqs)
        input_ids=torch.full((len(chunk),maxlen),pad_id,dtype=torch.long)
        attn=torch.zeros((len(chunk),maxlen),dtype=torch.long)
        for r,ids in enumerate(seqs): input_ids[r,:len(ids)]=torch.tensor(ids); attn[r,:len(ids)]=1
        with torch.inference_mode(): lg=model(input_ids=input_ids.to(dev),attention_mask=attn.to(dev),use_cache=False).logits
        for r,(ctx,last,cids,oids) in enumerate(chunk):
            cl=len(cids); pl=lg[r,cl-1].float()
            topv,topi=torch.topk(pl,2)
            pred=int(topi[0])
            correct.append(1 if pred==oids[0] else 0)
            agree.append(1 if pred==teacher_top1[s0+r] else 0)
            margins.append(float(topv[0]-topv[1]))
            lp_t=torch.log_softmax(tdist[s0+r].float().to(dev),-1)
            lp_s=torch.log_softmax(pl,-1)
            klds.append(float((lp_t.exp()*(lp_t-lp_s)).sum()))
        del lg,input_ids,attn; gc.collect(); torch.cuda.empty_cache()
    del model; gc.collect(); torch.cuda.empty_cache()
    return correct,agree,klds,margins
def main():
    from transformers import AutoTokenizer
    t00=time.time()
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    pad_id=tok.eos_token_id
    texts=torch.load(str(WORK/'lambada_texts.pt'),weights_only=False)[:500]
    items=[]
    for ctx,last in texts:
        items.append((ctx,last,tok.encode(ctx,add_special_tokens=False),tok.encode(' '+last,add_special_tokens=False)))
    tdist=torch.load(str(WORK/'teacher_dist500.pt'),weights_only=False)
    lam=[json.loads(l) for l in open(RES/'lambada96.jsonl')]
    trow=[r for r in lam if r['model']=='teacher_bf16' and r['subset']=='first500'][0]
    teacher_top1=trow['top1']; teacher_correct=trow['correct']
    v95row=[r for r in lam if r['model']=='welq_v95' and r['subset']=='first500'][0]
    lf=open(RES/'swaps96.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'swaps96.jsonl')} if (RES/'swaps96.jsonl').exists() else set()
    swaps=[]
    for fam,sub in FAMS.items(): swaps.append((f'swap_{fam}',[f'model.layers.{L}.{sub}' for L in range(36)]))
    for band,lo,hi in [('L0_5',0,5),('L6_11',6,11),('L12_23',12,23),('L24_35',24,35)]:
        swaps.append((f'swap_{band}',[f'model.layers.{L}.{sub}' for L in range(lo,hi+1) for sub in FAMS.values()]))
    for run,keys in swaps:
        if run in done: continue
        SCRATCH=build_swap(keys)
        correct,agree,klds,margins=eval_swap(SCRATCH,items,tdist,teacher_top1,pad_id)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        drops=sum(1 for a,b in zip(correct,teacher_correct) if a==0 and b==1)
        leaps=sum(1 for a,b in zip(correct,teacher_correct) if a==1 and b==0)
        rec=dict(run=run,n_swapped=len(keys),acc=sum(correct)/len(correct),agree=sum(agree)/len(agree),
                 drops=drops,leaps=leaps,mean_kld=round(sum(klds)/len(klds),4),mean_margin=round(sum(margins)/len(margins),4),
                 correct=correct)
        lf.write(json.dumps(rec)+chr(10)); lf.flush()
        print(run,'acc %.1f'%(rec['acc']*100),'agree %.1f'%(rec['agree']*100),'kld %.4f'%rec['mean_kld'],'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('SWAPS96 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
