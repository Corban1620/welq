"""exp112 Step A.1: LAMBADA OOD3 24k-token swap audit model_v111 -> model_v95 (7 family swaps + 4 band swaps)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
from diag73 import SRC
WORK=Path('../exp_opt112/work'); RES=Path('../exp_opt112/results')
M111=Path('../exp_opt111/work/model_v111'); M95=Path('../exp_opt95/work/model_v95')
def open_shards(d):
    wm=json.load(open(d/'model.safetensors.index.json'))['weight_map']
    fhs={sh:safe_open(str(d/sh),framework='pt') for sh in sorted(set(wm.values()))}
    return wm,fhs
def get_w(fhs,wm,key): return fhs[wm[key+'.weight']].get_tensor(key+'.weight')
def main():
    t00=time.time()
    wins=torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)
    tl=torch.load('../exp_opt94/work/tl_OOD3.pt',weights_only=False,map_location='cpu')
    vocab=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))['vocab_size']
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(M111),dtype=torch.bfloat16,device_map='cuda:0',low_cpu_mem_usage=True); model.eval()
    emb_cpu=model.model.embed_tokens.weight.detach().cpu()
    model.model.embed_tokens.to('cpu')
    torch.cuda.empty_cache()
    print('model on cuda load %.0fs vram %.2fGB (embed moved CPU)'%(time.time()-t00,torch.cuda.memory_allocated()/1e9),flush=True)
    wm111,f111=open_shards(M111); wm95,f95=open_shards(M95)
    params=dict(model.named_parameters())
    def eval_ood3():
        ns=0.0; ks=0.0; nt=0; dev=torch.device('cuda:0')
        lmw=model.lm_head.weight
        CH=128
        for i,w in enumerate(wins):
            past=None
            with torch.inference_mode():
                for c0 in range(0,1024,CH):
                    ids=w[:,c0:c0+CH]
                    ie=torch.nn.functional.embedding(ids[0],emb_cpu).unsqueeze(0).to(dev)
                    out=model.model(inputs_embeds=ie,past_key_values=past,use_cache=True)
                    hs=out.last_hidden_state[0]
                    past=out.past_key_values
                    T=hs.shape[0]
                    for j in range(0,T,64):
                        g0=c0+j
                        if g0>=1023: break
                        cnt=min(64,1023-g0,T-j)
                        sl=torch.nn.functional.linear(hs[j:j+cnt].to(torch.bfloat16),lmw).float()[:,:vocab].cpu()
                        t=tl[i][g0:g0+cnt].float()
                        lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(t,-1); tgt=w[0,1+g0:1+g0+cnt].long()
                        ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
                        del sl,t,lp_s,lp_t
                    del hs,out,ie
                    gc.collect()
            del past; torch.cuda.empty_cache()
        return math.exp(ns/nt),ks/nt,nt
    def keys_family(f):
        if f in ('q','k','v','o'):
            return [f'model.layers.{L}.self_attn.{f}_proj' for L in range(36)]
        return [f'model.layers.{L}.mlp.{f}_proj' for L in range(36)]
    def keys_band(b):
        return [f'model.layers.{L}.{m}' for L in range(b[0],b[1]+1) for m in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj')]
    def swap(keys,src_fhs,src_wm,dst_fhs,dst_wm):
        dev=torch.device('cuda:0')
        src_dir=M95 if src_fhs is f95 else M111
        def fetch(k):
            name=k+'.weight'
            with safe_open(str(src_dir/src_wm[name]),framework='pt') as f:
                t=f.get_tensor(name)
            return k,t
        with torch.no_grad():
            with ThreadPoolExecutor(8) as ex:
                for k,t in ex.map(fetch,keys):
                    params[k+'.weight'].copy_(t.to(dev,dtype=torch.bfloat16))
    lf=open(RES/'swap_audit112.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    lf.close()
    done={}
    if (RES/'swap_audit112.jsonl').exists():
        for l in open(RES/'swap_audit112.jsonl'):
            if l.strip():
                r=json.loads(l)
                if r.get('kind')=='swap': done[(r['subset_type'],r['subset'])]=r
    lf=open(RES/'swap_audit112.jsonl','a')
    if ('base','model_v111') in done:
        ppl0=done[('base','model_v111')]['ppl']; kld0=done[('base','model_v111')]['kld']
    else:
        ppl0,kld0,nt=eval_ood3()
        log(dict(kind='swap',subset_type='base',subset='model_v111',donor='model_v111',n_matrices=0,ppl=ppl0,kld=kld0,delta_ppl_vs_v111=0.0,delta_kld_vs_v111=0.0,n_tokens=nt,eval_s=round(time.time()-t00,1)))
    for fam in ['q','k','v','o','gate','up','down']:
        if ('family',fam) in done: continue
        keys=keys_family(fam); t1=time.time()
        swap(keys,f95,wm95,f111,wm111)
        ppl,kld,nt=eval_ood3()
        swap(keys,f111,wm111,f111,wm111)
        log(dict(kind='swap',subset_type='family',subset=fam,donor='model_v95',n_matrices=len(keys),ppl=ppl,kld=kld,delta_ppl_vs_v111=round(ppl-ppl0,4),delta_kld_vs_v111=round(kld-kld0,5),n_tokens=nt,eval_s=round(time.time()-t1,1)))
    for b in [(0,5),(6,11),(12,23),(24,35)]:
        lab=f'L{b[0]}-{b[1]}'
        if ('band',lab) in done: continue
        keys=keys_band(b); t1=time.time()
        swap(keys,f95,wm95,f111,wm111)
        ppl,kld,nt=eval_ood3()
        swap(keys,f111,wm111,f111,wm111)
        log(dict(kind='swap',subset_type='band',subset=lab,donor='model_v95',n_matrices=len(keys),ppl=ppl,kld=kld,delta_ppl_vs_v111=round(ppl-ppl0,4),delta_kld_vs_v111=round(kld-kld0,5),n_tokens=nt,eval_s=round(time.time()-t1,1)))
    lf.close()
    lf.close()
    print('SWAP_AUDIT112 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
