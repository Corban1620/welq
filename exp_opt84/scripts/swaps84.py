"""exp84 Part A2: in-memory family/band swaps model_v83<->EXL3 + per-window audit (exact paired protocol)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; CACHE=Path('../exp_opt1/work/eval/2.0'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
RES=Path('../exp_opt84/results')
def eval_model(model,vocab):
    res=[]; t0=time.time()
    for i in range(20):
        cached=torch.load(str(CACHE/f'teacher_{i:05d}.pt'),map_location='cpu',weights_only=True)
        ids=cached['input_ids'].unsqueeze(0).to(DEV); tlog=cached['logits'].float()
        with torch.inference_mode():
            slog=model(input_ids=ids,use_cache=False).logits[0,:-1,:vocab].float().cpu()
        assert slog.shape==tlog.shape
        lp_s=torch.log_softmax(slog,-1); lp_t=torch.log_softmax(tlog,-1)
        tgt=cached['input_ids'][1:].long()
        kl=(lp_t.exp()*(lp_t-lp_s)).sum(-1)
        nll_t=-lp_t.gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
        nll_s=-lp_s.gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
        res.append(dict(window=i,tokens=int(kl.numel()),kld_sum=float(kl.sum()),nll_t_sum=float(nll_t.sum()),nll_s_sum=float(nll_s.sum())))
    nt=sum(r['tokens'] for r in res)
    return dict(ppl=math.exp(sum(r['nll_s_sum'] for r in res)/nt),kld=sum(r['kld_sum'] for r in res)/nt,per_window=res,sec=round(time.time()-t0,1))
def main():
    t00=time.time(); RES.mkdir(parents=True,exist_ok=True)
    meta=json.load(open(CACHE/'meta.json')); vocab=meta['vocab_size']
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained('../exp_opt83/work/model_v83',dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    params=dict(model.named_parameters())
    lf=open(RES/'swaps84.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'swaps84.jsonl')} if (RES/'swaps84.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],round(rec['student_ppl'],3),round(rec['kld'],4),'%.0fs'%(time.time()-t00),flush=True)
    def run_eval(run):
        if run in done: return
        r=eval_model(model,vocab)
        log(dict(run=run,student_ppl=r['ppl'],kld=r['kld'],per_window=r['per_window'],sec=r['sec']))
    run_eval('base_model_v83')
    # full EXL3 swap (sanity + per-window audit source)
    all_keys=[k[:-7] for k in params if k.endswith('.weight') and ('q_proj' in k or 'k_proj' in k or 'v_proj' in k or 'o_proj' in k or 'gate_proj' in k or 'up_proj' in k or 'down_proj' in k)]
    with safe_open(str(EXL3),framework='pt') as fx:
        def swap(keys):
            snaps={}
            for key in keys:
                p=params[key+'.weight']
                snaps[key]=p.data.clone()
                p.data.copy_(P41.dequant(fx,key).T.contiguous().to(torch.bfloat16).to(p.device))
            return snaps
        def restore(snaps):
            for key,t in snaps.items(): params[key+'.weight'].data.copy_(t)
        if 'full_EXL3' not in done:
            sn=swap(all_keys); run_eval('full_EXL3'); restore(sn)
        fams={'q':['q_proj'],'k':['k_proj'],'v':['v_proj'],'o':['o_proj'],'gate':['gate_proj'],'up':['up_proj'],'down':['down_proj']}
        for fname,kinds in fams.items():
            run=f'swap_{fname}'
            if run in done: continue
            keys=[k for k in all_keys if any(k.endswith(sfx) for sfx in kinds)]
            sn=swap(keys); run_eval(run); restore(sn)
        bands={'L0_3':range(0,4),'L4_11':range(4,12),'L12_23':range(12,24),'L24_35':range(24,36)}
        for bname,layers in bands.items():
            run=f'swap_{bname}'
            if run in done: continue
            keys=[k for k in all_keys if int(k.split('.')[2]) in layers]
            sn=swap(keys); run_eval(run); restore(sn)
        if 'swap_L6q' not in done:
            sn=swap(['model.layers.6.self_attn.q_proj']); run_eval('swap_L6q'); restore(sn)
    lf.close(); print('SWAPS84 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
