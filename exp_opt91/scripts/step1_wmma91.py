"""exp91 Step1: bf16-WMMA fp32-accum down-gram accuracy vs fp32 reference on L1/L35 down (cal256_C4train tokens)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core90 import sq_full_bulk, top8_of
from pathlib import Path
WORK=Path('../exp_opt91/work'); RES=Path('../exp_opt91/results')
V89=Path('../exp_opt89/work/model_v89'); EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    toks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)
    wins=[toks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(256)]
    batches=[torch.cat(wins[i:i+4],dim=0) for i in range(0,256,4)]
    keys={'down1':'model.layers.1.mlp.down_proj','down35':'model.layers.35.mlp.down_proj'}
    Href={k:None for k in keys}; Hfast={k:None for k in keys}
    t_ref=0.0; t_fast=0.0
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    mods=dict(model.named_modules())
    def mk(gk):
        def hook(mod,inp,out):
            nonlocal t_ref,t_fast
            x=inp[0].detach().reshape(-1,inp[0].shape[-1])
            ts=time.perf_counter(); gr=(x.float().T@x.float()).cpu(); t_ref+=time.perf_counter()-ts
            Href[gk]=gr if Href[gk] is None else Href[gk]+gr
            xb=x.to(torch.bfloat16)
            ts=time.perf_counter(); gf=(xb.T@xb).float().cpu(); t_fast+=time.perf_counter()-ts
            Hfast[gk]=gf if Hfast[gk] is None else Hfast[gk]+gf
        return hook
    hs=[mods[v].register_forward_hook(mk(k)) for k,v in keys.items()]
    for b in batches:
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del model,mods; gc.collect(); torch.cuda.empty_cache()
    lf=open(RES/'wmma91.jsonl','a')
    for gk,key in keys.items():
        Hr=(Href[gk]/262144).float(); Hf=(Hfast[gk]/262144).float()
        rel=float((Hf-Hr).norm()/Hr.norm())
        finite=bool(torch.isfinite(Hf).all())
        Whf=get_w(SRC,key).float(); Wv=get_w(V89,key).float(); Wx=get_w(EXL3HF,key).float()
        top=top8_of(Hr)
        sr_f,_=sq_full_bulk(Whf,Wv,Hr,top); sf_f,_=sq_full_bulk(Whf,Wv,Hf,top)
        xr_f,_=sq_full_bulk(Whf,Wx,Hr,top); xf_f,_=sq_full_bulk(Whf,Wx,Hf,top)
        rec=dict(key=key,finite_Hfast=finite,rel_Frob=rel,
                 dSQNR_v89=abs(sf_f-sr_f),dSQNR_exl3=abs(xf_f-xr_f),
                 t_ref_s=round(t_ref,1),t_fast_s=round(t_fast,1),ntok=262144,microbatch_tokens=4096)
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(key,'relFrob %.2e'%rel,'finite',finite,'dSQNR v89 %.4f exl3 %.4f'%(rec['dSQNR_v89'],rec['dSQNR_exl3']),'%.0fs'%(time.time()-t00),flush=True)
        del Hr,Hf,Whf,Wv,Wx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    # projection: fast down per layer (92s measured equiv: t_fast covers 2 layers) + PassA 260s measured exp90
    per_layer_fast=(t_fast/2) if False else None
    print('STEP1 DONE t_ref %.0fs t_fast %.0fs total %.0fs'%(t_ref,t_fast,time.time()-t00),flush=True)
if __name__=='__main__': main()
