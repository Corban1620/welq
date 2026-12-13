"""exp92: 252-matrix d_WT2/d_C4/d_OOD3 streaming summary for model_v92 vs EXL3 (hybrid top8)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from quant_core92 import top8_of, sq_full_bulk
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results'); M92=WORK/'model_v92'
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    cache=Path('../exp_opt1/work/eval/2.0')
    benches={'WT2':[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)],
             'C4':torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False),
             'OOD3':torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)}
    lf=open(RES/'eval252_92.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['bench']) for l in open(RES/'eval252_92.jsonl')} if (RES/'eval252_92.jsonl').exists() else set()
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    mods=dict(model.named_modules())
    with safe_open(str(EXL3),framework='pt') as fx:
        for bname,wins in benches.items():
            for L in range(36):
                keys=[f'model.layers.{L}.self_attn.q_proj',f'model.layers.{L}.self_attn.k_proj',f'model.layers.{L}.self_attn.v_proj',
                      f'model.layers.{L}.self_attn.o_proj',f'model.layers.{L}.mlp.gate_proj',f'model.layers.{L}.mlp.up_proj',f'model.layers.{L}.mlp.down_proj']
                if all((k,bname) in done for k in keys): continue
                grams={}
                def mk(k):
                    def hook(mod,inp,out):
                        x=inp[0].detach()
                        if x.ndim==3: x=x[0]
                        g=(x.float().T@x.float()).cpu()
                        grams[k]=g if k not in grams else grams[k]+g
                    return hook
                hs=[mods[k].register_forward_hook(mk(k)) for k in keys]
                for w in wins:
                    with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
                for h in hs: h.remove()
                for key in keys:
                    if (key,bname) in done: continue
                    H=(grams[key]/20480).float(); H=((H+H.T)/2).contiguous()
                    Whf=get_w(SRC,key).float(); W92=get_w(M92,key).float(); Wx=P41.dequant(fx,key).T.contiguous().float()
                    top=top8_of(H)
                    sf,sb=sq_full_bulk(Whf,W92,H,top); xf,xb=sq_full_bulk(Whf,Wx,H,top)
                    rec=dict(key=key,kind=key.split('.')[-1].replace('_proj',''),layer=L,bench=bname,
                             welq_evl=round(sf,3),welq_bulk=round(sb,3),exl3_evl=round(xf,3),exl3_bulk=round(xb,3),
                             delta_evl=round(sf-xf,3),delta_bulk=round(sb-xb,3),
                             rms=round(float(((W92-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),
                             maxd=round(float((W92-Whf).abs().max()),4))
                    assert all(math.isfinite(rec[k]) for k in ('welq_evl','exl3_evl','delta_evl')), rec
                    lf.write(json.dumps(rec)+'\n'); lf.flush()
                    del H,top,W92,Wx; gc.collect(); torch.cuda.empty_cache()
                del grams; gc.collect()
                print(bname,'L',L,'%.0fs'%(time.time()-t00),flush=True)
    del model,mods; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('EVAL252_92 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
