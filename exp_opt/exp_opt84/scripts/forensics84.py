"""exp84 Part A1/A3: H_eval capture (20 WT2 windows, per-layer fp32) + 252 welq-vs-EXL3 eval audit."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, sq_metrics, SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt84/work'); RES=Path('../exp_opt84/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
V83=Path('../exp_opt83/work/model_v83')
KEYS_BY_LAYER={}
for L in range(36):
    KEYS_BY_LAYER[L]=[f'model.layers.{L}.self_attn.q_proj',f'model.layers.{L}.self_attn.k_proj',f'model.layers.{L}.self_attn.v_proj',f'model.layers.{L}.self_attn.o_proj',f'model.layers.{L}.mlp.gate_proj',f'model.layers.{L}.mlp.up_proj',f'model.layers.{L}.mlp.down_proj']
def capture_layer(model,keys,windows):
    grams={}; ntok=0
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=x.float().T@x.float()
            grams[k]=g if k not in grams else grams[k]+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==len(keys),(len(hs),keys)
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
    for h in hs: h.remove()
    out={}
    for k,v in grams.items():
        H=(v/ntok).cpu().float(); out[k]=((H+H.T)/2).contiguous()
    return out,ntok
def rms_rel(W,Whf): return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    from transformers import AutoModelForCausalLM
    cache=Path('../exp_opt1/work/eval/2.0')
    windows=[]
    for i in range(20):
        d=torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)
        windows.append(d['input_ids'].unsqueeze(0))
    print('eval windows',len(windows),'ntok',sum(w.shape[1] for w in windows),flush=True)
    lf=open(RES/'heval84.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'heval84.jsonl')} if (RES/'heval84.jsonl').exists() else set()
    save_keys={'model.layers.1.self_attn.q_proj','model.layers.16.self_attn.o_proj','model.layers.3.mlp.up_proj','model.layers.23.mlp.down_proj'}
    grams_save={}
    if (WORK/'grams_eval84.pt').exists(): grams_save=torch.load(str(WORK/'grams_eval84.pt'),weights_only=False)
    with safe_open(str(EXL3),framework='pt') as fx:
        for L in range(36):
            keys=KEYS_BY_LAYER[L]
            if all(k in done for k in keys): continue
            model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            grams,ntok=capture_layer(model,keys,windows)
            del model; gc.collect(); torch.cuda.empty_cache()
            assert ntok==20480 and all(torch.isfinite(g).all() for g in grams.values())
            for key in keys:
                if key in save_keys: grams_save[key]=grams[key]
                if key in done: continue
                He=grams[key]; Whf=get_w(SRC,key).float()
                Ww=get_w(V83,key).float()
                Wex=P41.dequant(fx,key).T.contiguous().float()
                mw=sq_metrics(Whf,Ww,He); me=sq_metrics(Whf,Wex,He)
                rec=dict(key=key,kind=key.split('.')[-1],layer=L,
                         welq_evl=mw['sqnr'],exl3_evl=me['sqnr'],delta_evl=round(mw['sqnr']-me['sqnr'],3),
                         welq_rms=rms_rel(Ww,Whf),exl3_rms=rms_rel(Wex,Whf),maxd=mw['maxd'])
                lf.write(json.dumps(rec)+'\n'); lf.flush()
                del Ww,Wex
            torch.save(grams_save,str(WORK/'grams_eval84.pt'))
            del grams; gc.collect(); torch.cuda.empty_cache()
            print('layer',L,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('FORENSICS84 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
