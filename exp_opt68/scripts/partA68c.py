import os,sys,json,math,time,shutil,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, incoh as I, profile_exl3 as P41
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
LAYERS=[0,3,7,15,23,31,35]
def build_dequant():
    out=Path('../exp_opt68/work/exl3_dequant'); out.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,out/p.name)
    with safe_open(str(EXL3),framework='pt') as fx:
        for shard in sorted(SRC.glob('model-*.safetensors')):
            with safe_open(str(shard),framework='pt') as sf:
                data={k:sf.get_tensor(k) for k in sf.keys()}
                for k in list(data.keys()):
                    if k.endswith('.weight') and any(s in k for s in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')):
                        data[k]=P41.dequant(fx,k[:-7]).T.contiguous().to(torch.bfloat16)
                save_file(data,str(out/shard.name),metadata={'format':'pt'})
    return out
def drift(model_path):
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(model_path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); m.eval()
    caps={l:[] for l in LAYERS}; hs=[]
    def mk(l):
        def hook(mod,inp,out):
            caps[l].append(out[0].detach().float().cpu())
        return hook
    for l in LAYERS:
        hs.append(m.model.layers[l].register_forward_hook(mk(l)))
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    for w in meta['token_ids']:
        with torch.inference_mode(): m.model(input_ids=torch.tensor([w],dtype=torch.long,device=DEV),use_cache=False)
    for h in hs: h.remove()
    del m
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {l:torch.cat(v,0) for l,v in caps.items()}
def main():
    t0=time.time()
    # A3 saturation: regularized group norms for L1down / L16o (exp55 Dc-scaled, incoh regularize)
    C=S8.prepare_codebook(DEV); cnorms=C.float().norm(dim=1)
    p99=float(torch.quantile(cnorms.float(),0.99)); cmax=float(cnorms.max())
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    sat={}
    for key in ['model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj']:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        xr,_,_,_,_=I.regularize_sign(Wt.to(DEV))
        g=xr.reshape(-1,8); gn=g.norm(dim=1)
        # c_star_norm in BCD: groups normalized by s=RMS/crms -> norm = crms*sqrt8 const; report raw reg norms instead
        sat[key]=dict(p50=round(float(gn.median()),3),p99=round(float(torch.quantile(gn.float(),0.99)),3),max=round(float(gn.max()),3),
                      pct_gt_Cp99=round(float((gn>p99).float().mean()*100),3),pct_gt_Cmax=round(float((gn>cmax).float().mean()*100),4))
        print('SAT',key,sat[key],flush=True)
    # A4 drift
    dq=build_dequant(); print('dequant built',round(time.time()-t0,1),flush=True)
    Xfp=drift(SRC); X66=drift(Path('../exp_opt66/work/model_v66')); Xex=drift(dq)
    drift_out={}
    for l in LAYERS:
        def rel(a,b): return round(float((a-b).norm()/b.norm().clamp_min(1e-12)),4)
        drift_out[str(l)]=dict(exp66=rel(X66[l],Xfp[l]),exl3=rel(Xex[l],Xfp[l]))
        print('DRIFT L',l,drift_out[str(l)],flush=True)
    shutil.rmtree(dq,ignore_errors=True)
    json.dump(dict(saturation=sat,drift=drift_out),open('../exp_opt68/results/partA34.json','w'),indent=2)
    print('DONE',round(time.time()-t0,1),flush=True)
if __name__=='__main__': main()
