"""exp112 Step A.2: score base_v111 + S1_Dbest24 + S2_flagged24 + S3_combo48 on WT2/C4/LAMBADA 20x1024 paired PPL/KLD."""
import sys,os,json,math,time,gc,torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
sys.path[:0]=['../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
WORK=Path('../exp_opt112/work'); RES=Path('../exp_opt112/results'); QD=WORK/'patches112'/'quant'; M111=Path('../exp_opt111/work/model_v111')
S1=[(f'model.layers.{L}.self_attn.v_proj',0.75) for L in range(6,12)]+[(f'model.layers.{L}.mlp.up_proj',0.75) for L in range(6,24)]
S2=[(f'model.layers.{L}.mlp.gate_proj',0.75) for L in range(12,36)]
PATCHES={'S1_Dbest24':S1,'S2_flagged24':S2,'S3_combo48':S1+S2}
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    cache=Path('../exp_opt1/work/eval/2.0')
    benches={'WT2':('list',[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)],'../exp_opt94/work/tl_WT2.pt'),
             'C4':('file','../exp_opt90/work/c4val_windows.pt','../exp_opt94/work/tl_C4.pt'),
             'OOD3':('file','../exp_opt91/work/ood3_windows.pt','../exp_opt94/work/tl_OOD3.pt')}
    model=AutoModelForCausalLM.from_pretrained(str(M111),dtype=torch.bfloat16,device_map='cuda:0',low_cpu_mem_usage=True); model.eval()
    emb_cpu=model.model.embed_tokens.weight.detach().cpu()
    model.model.embed_tokens.to('cpu'); torch.cuda.empty_cache()
    dev=torch.device('cuda:0')
    params=dict(model.named_parameters()); lmw=model.lm_head.weight
    wm=json.load(open(M111/'model.safetensors.index.json'))['weight_map']
    union={}
    for spec in PATCHES.values():
        for k,p in spec: union[k]=p
    # cache base CPU weights for union keys
    def fetch(k):
        name=k+'.weight'
        with safe_open(str(M111/wm[name]),framework='pt') as f: t=f.get_tensor(name)
        return k,t
    t1=time.time()
    base_w={}
    with ThreadPoolExecutor(8) as ex:
        for k,t in ex.map(fetch,list(union.keys())): base_w[k]=t
    print('loaded base union',len(base_w),'%.0fs'%(time.time()-t1),flush=True)
    # cache patch W cpu tensors per patch (S1 and S2 files; S3 reuses)
    def load_patch_w(pn):
        out={}
        for k,p in PATCHES[pn]:
            d=torch.load(str(QD/f'{tag_of(k)}_p{p}.pt'),weights_only=False,map_location='cpu')
            out[k]=d['W'].contiguous()
            del d
        return out
    pw={}
    for pn in ['S1_Dbest24','S2_flagged24']:
        t1=time.time(); pw[pn]=load_patch_w(pn); print('loaded patch W',pn,'%.0fs'%(time.time()-t1),flush=True)
    def set_patch(pn):
        keys={}
        if pn=='S3_combo48':
            keys={**pw['S1_Dbest24'],**pw['S2_flagged24']}
        else: keys=pw[pn]
        with torch.no_grad():
            for k,w in keys.items(): params[k+'.weight'].copy_(w.to(dev,dtype=torch.bfloat16))
    def restore_base(keys):
        with torch.no_grad():
            for k in keys: params[k+'.weight'].copy_(base_w[k].to(dev,dtype=torch.bfloat16))
    def eval_bench(wins,tl):
        ns=0.0; ks=0.0; nt=0
        with torch.inference_mode():
            for i,w in enumerate(wins):
                ie=torch.nn.functional.embedding(w.view(1,-1)[0],emb_cpu).unsqueeze(0).to(dev)
                hs=model.model(inputs_embeds=ie,use_cache=False).last_hidden_state[0,:-1,:]
                del ie
                T=hs.shape[0]
                for j in range(0,T,128):
                    je=min(T,j+128)
                    sl=torch.nn.functional.linear(hs[j:je].to(torch.bfloat16),lmw).float()[:,:vocab].cpu()
                    t=tl[i][j:je].float()
                    lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(t,-1); tgt=w[0,1+j:1+je].long()
                    ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
                    del sl,t,lp_s,lp_t
                del hs; gc.collect()
                if (i+1)%5==0: torch.cuda.empty_cache()
        return math.exp(ns/nt),ks/nt,nt
    lf=open(RES/'patch_eval112.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    allkeys=list(union.keys())
    for bname in ['WT2','C4','OOD3']:
        kind,src,tlf=benches[bname]
        wins=src if kind=='list' else torch.load(src,weights_only=False)
        tl=torch.load(tlf,weights_only=False,map_location='cpu')
        for pn in ['base_v111','S1_Dbest24','S2_flagged24','S3_combo48']:
            restore_base(allkeys)
            if pn!='base_v111': set_patch(pn)
            t1=time.time()
            ppl,kld,nt=eval_bench(wins,tl)
            log(dict(kind='patch_eval',patch=pn,bench=bname,ppl=ppl,kld=kld,n_tokens=nt,eval_s=round(time.time()-t1,1)))
            del ppl,kld
        del tl; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('PATCH_EVAL112 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
