"""fastcore.evalbench: paired PPL/KLD eval with disk-cached teacher logits (in-process, model loaded once)."""
import sys,os,json,math,gc,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
DEV='cuda:0'
def teacher_logits(windows,vocab,src,cache_path=None):
    if cache_path and os.path.exists(cache_path):
        return torch.load(cache_path,weights_only=False)
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(src),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; tl=[]; nts=0.0; nt=0
    for w in windows:
        with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        tl.append(lg.half())
        lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long(); nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
        del lg,lp; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    if cache_path: torch.save(tl,cache_path)
    return tl
def paired_eval(path,windows,tl,vocab):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; ks=0.0; ns=0.0; nt=0
    for i,w in enumerate(windows):
        with torch.inference_mode(): sl=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        t=tl[i].float()
        lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(t,-1)
        tgt=w[0,1:].long()
        ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
        del sl,t,lp_s,lp_t; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    return math.exp(ns/nt),ks/nt,nt
