"""exp92 Step0: exp91 tail table (source-labeled copy) + BOS/context check + cosines on L0q/L35down."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import DEV
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results')
def cosH(A,B):
    a=A.float().to(DEV).double(); b=B.float().to(DEV).double()
    v=float((a*b).sum()/(a.norm()*b.norm())); del a,b; gc.collect(); torch.cuda.empty_cache()
    return v
def bos_stats(name,ids,bos_id):
    n=len(ids); c=int((ids==bos_id).sum())
    return dict(stream=name,ntok=n,bos_count=c,bos_freq=c/max(n,1))
def main():
    t00=time.time()
    # 1) tail table copy
    rows=[json.loads(l) for l in open('../exp_opt91/results/bakeoff91.jsonl')]
    with open(RES/'tail91_ref.jsonl','w') as f:
        for r in rows:
            if r['run'] in ('M_C4','M_StrictOOD','M_p65'):
                f.write(json.dumps(dict(key=r['key'],run=r['run'],delta_WT2=r['delta_WT2'],delta_C4=r['delta_C4'],delta_OOD3=r['delta_OOD3'],delta_OOD3_bulk=r['delta_OOD3_bulk'],rms=r['rms'],source='exp_opt91/results/bakeoff91.jsonl'))+'\n')
    # 2) BOS stats
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/Qwen3-8B-BF16',use_fast=False)
    bos=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    print('bos_id (fallback=eos)',bos,'tokenizer_bos',tok.bos_token_id,flush=True)
    streams={}
    streams['cal256_C4train']=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:262144]
    c4val=torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False)
    streams['eval_C4']=torch.cat([w[0] for w in c4val])
    cache=Path('../exp_opt1/work/eval/2.0')
    streams['eval_WT2']=torch.cat([torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'] for i in range(20)])
    ood=torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)
    streams['eval_OOD3_lambada']=torch.cat([w[0] for w in ood])
    # WT2 train first 262144 (reconstruct ids from cached? tokenize head docs quickly via datasets train text first 4000 rows)
    from datasets import load_dataset
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:4000])
    streams['cal256_WT2train']=torch.tensor(tok.encode(text,add_special_tokens=False)[:262144],dtype=torch.long)
    lf=open(RES/'bos92.jsonl','a')
    for name,ids in streams.items():
        rec=bos_stats(name,ids,bos); lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    lf.close()
    # doc-length proxies: tokens per 1024-window BOS count already; lambada passages ~ tokens/300 docs from exp91 (300 docs -> 23253 tok)
    # 3) cosines L0q (attn0) and L35down (down35)
    calC4=torch.load('../exp_opt90/work/grams90/calC4_256.pt',weights_only=False)
    evC4=torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False)
    allv=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    od35=torch.load('../exp_opt89/work/grams89_od/L35.pt',weights_only=False)['model.layers.35.mlp.down_proj']
    lf=open(RES/'bos92_cos.jsonl','a')
    for gk,HcalWT2 in [('attn0',allv['model.layers.0.self_attn.v_proj']),('down35',od35)]:
        c1=cosH(calC4[gk],evC4[gk]); c2=cosH(HcalWT2,evC4[gk])
        rec=dict(gram=gk,cos_calC4train_evalC4=round(c1,4),cos_calWT2train_evalC4=round(c2,4))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    lf.close(); print('STEP0_92 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
