import os,sys,json,math,time,shutil,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt65/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, diag63 as D63, diag60 as D60, profile_exl3 as P41
from fastbcd66 import build_balanced_ivf
from fastbcd68 import bcd_v68
from cslq import quantize as CQ
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
MODS=[f'model.layers.{l}.{s}.{k}' for l in range(4) for s,k in [('self_attn','q_proj'),('self_attn','k_proj'),('self_attn','v_proj'),('self_attn','o_proj'),('mlp','gate_proj'),('mlp','up_proj'),('mlp','down_proj')]]

def capture(model,keys,windows):
    cap={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(16,x.shape[0])).long()
            cap.setdefault(k,[]).append(x[idx].float().cpu())
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
    for h in hs: h.remove()
    return {k:torch.cat(v,0) for k,v in cap.items()}

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))

def build_model(outname,patch_fn):
    out=Path(f'../exp_opt68/work/{outname}'); out.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,out/p.name)
    for shard in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shard),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
            patch_fn(data,shard.name)
            save_file(data,str(out/shard.name),metadata={'format':'pt'})
    return out

def evaluate(out,tag):
    import subprocess
    r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(out),'--out',f'../exp_opt68/results/p3_{tag}.json'],capture_output=True,text=True,env={k:v for k,v in os.environ.items() if k!='HSA_OVERRIDE_GFX_VERSION'})
    if r.returncode!=0: print(tag,'EVALFAIL',r.stdout[-800:],r.stderr[-800:],flush=True); return None
    d=json.load(open(f'../exp_opt68/results/p3_{tag}.json')); return dict(ppl=round(d['wt2_student_ppl'],3),kld=round(d['wt2_kld_nats'],4))

def main():
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from transformers import AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    def loadW(key):
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: return f.get_tensor(key+'.weight').float()
    # FP16 captures
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    Xfp=capture(model,MODS,bwins)
    print('fp capture',round(time.time()-t00,1),flush=True)
    model.to('cpu'); torch.cuda.empty_cache()
    # sequential asymmetric quantization layer by layer
    asym={}
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    for layer in range(4):
        lmods=[m for m in MODS if int(m.split('.')[2])==layer]
        model.to(DEV); Xq=capture(model,lmods,bwins); model.to('cpu'); torch.cuda.empty_cache()
        for key in lmods:
            Whf=loadW(key); Wt=Whf.T.contiguous()
            Xf=Xfp[key].float(); Xqq=Xq[key].float()
            Hq=(Xqq.T@Xqq)/Xqq.shape[0]; Hq=(Hq+Hq.T)/2
            Ccross=(Whf.to(DEV)@((Xf.T@Xqq)/Xqq.shape[0]).to(DEV)).cpu()
            W0,rms0=D60.quantize_exp55(Wt,Hq,C,K=None)
            if rms0>1.02*base.get(key,9e9) or rms0>0.36: W0=D60.quantize_incoh_mode(Wt,Hq,C,K=None)
            Wb,_,_=bcd_v68(Whf.to(DEV),W0.T.contiguous().to(DEV),Hq.float().to(DEV),C,ivf,gammas=(0.20,),P=3,mode='3G',nprobe=3,Ccross=Ccross.to(DEV))
            asym[key]=Wb.cpu()
            # load into model for next-layer capture
            mod=model.get_submodule(key)
            with torch.no_grad(): mod.weight.copy_(Wb.contiguous().to(mod.weight.dtype))
        print('asym layer',layer,'done',round(time.time()-t00,1),flush=True)
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    # metrics for asym modules on Hquant (record)
    mets={}
    for key in MODS:
        Xq=None
        mets[key]=dict(rms=round(float(((asym[key]-loadW(key))**2).mean().sqrt()/loadW(key).square().mean().sqrt()),4),
                       maxd=round(float((asym[key]-loadW(key)).abs().max()),4))
    print('ASYM METS sample',{k:mets[k] for k in list(mets)[:3]},flush=True)
    results={}
    # (a) EXL3 L0-3 only
    def patch_exl3(data,shardname):
        with safe_open(str(EXL3),framework='pt') as fx:
            for key in MODS:
                if key+'.weight' in data: data[key+'.weight']=P41.dequant(fx,key).T.contiguous().to(torch.bfloat16)
    m=build_model('model_p3_exl3',patch_exl3); results['exl3_L0-3']=evaluate(m,'exl3'); shutil.rmtree(m,ignore_errors=True)
    # (b) exp66 L0-3 only
    def patch_66(data,shardname):
        with safe_open(str(M66/shardname),framework='pt') as f:
            for key in MODS:
                if key+'.weight' in data: data[key+'.weight']=f.get_tensor(key+'.weight').contiguous()
    m=build_model('model_p3_exp66',patch_66); results['exp66_L0-3']=evaluate(m,'exp66'); shutil.rmtree(m,ignore_errors=True)
    # (c) asym sequential
    def patch_asym(data,shardname):
        for key in MODS:
            if key+'.weight' in data: data[key+'.weight']=asym[key].contiguous().to(torch.bfloat16)
    m=build_model('model_p3_asym',patch_asym); results['asym_L0-3']=evaluate(m,'asym')
    print('P3RESULTS',results,flush=True)
    json.dump(dict(results=results,asym_metrics=mets),open('../exp_opt68/results/proto3.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)

if __name__=='__main__': main()
