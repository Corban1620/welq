"""Prototype 3 (restructured to avoid GPU residency conflict):
X_quant captured from exp66 model (drift activations), asymmetric BCD per module."""
import sys,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, diag60 as D60, profile_exl3 as P41
from proto3_68 import capture, build_model, evaluate, MODS, SRC, EXL3, M66
from fastbcd66 import build_balanced_ivf
from fastbcd68 import bcd_v68
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path
DEV='cuda:0'
def main():
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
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
    # Xfp from FP16 model
    mfp=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); mfp.eval()
    Xfp=capture(mfp,MODS,bwins); del mfp
    import gc; gc.collect(); torch.cuda.empty_cache()
    # Xquant from exp66 model
    m66=AutoModelForCausalLM.from_pretrained(str(M66),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); m66.eval()
    Xq=capture(m66,MODS,bwins); del m66
    gc.collect(); torch.cuda.empty_cache()
    print('captures done',round(time.time()-t00,1),flush=True)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    asym={}
    for key in MODS:
        Whf=loadW(key); Wt=Whf.T.contiguous()
        Xf=Xfp[key].float(); Xqq=Xq[key].float()
        Hq=(Xqq.T@Xqq)/Xqq.shape[0]; Hq=(Hq+Hq.T)/2
        Ccross=(Whf.to(DEV)@((Xf.T@Xqq)/Xqq.shape[0]).to(DEV)).cpu()
        W0,rms0=D60.quantize_exp55(Wt,Hq,C,K=None)
        if rms0>1.02*base.get(key,9e9) or rms0>0.36: W0=D60.quantize_incoh_mode(Wt,Hq,C,K=None)
        Wb,_,_=bcd_v68(Whf.to(DEV),W0.T.contiguous().to(DEV),Hq.float().to(DEV),C,ivf,gammas=(0.20,),P=3,mode='3G',nprobe=3,Ccross=Ccross.to(DEV))
        asym[key]=Wb.cpu()
        print('asym',key,'rms',round(float(((Wb.cpu()-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),round(time.time()-t00,1),flush=True)
    torch.save({k:v.cpu() for k,v in asym.items()},'../exp_opt68/work/asym.pt')
    print('ASYM SAVED',flush=True)
    results={}
    def patch_exl3(data,shardname):
        with safe_open(str(EXL3),framework='pt') as fx:
            for key in MODS:
                if key+'.weight' in data: data[key+'.weight']=P41.dequant(fx,key).T.contiguous().to(torch.bfloat16)
    m=build_model('model_p3_exl3',patch_exl3); results['exl3_L0-3']=evaluate(m,'exl3'); shutil.rmtree(m,ignore_errors=True)
    def patch_66(data,shardname):
        with safe_open(str(M66/shardname),framework='pt') as f:
            for key in MODS:
                if key+'.weight' in data: data[key+'.weight']=f.get_tensor(key+'.weight').contiguous()
    m=build_model('model_p3_exp66',patch_66); results['exp66_L0-3']=evaluate(m,'exp66'); shutil.rmtree(m,ignore_errors=True)
    def patch_asym(data,shardname):
        for key in MODS:
            if key+'.weight' in data: data[key+'.weight']=asym[key].contiguous().to(torch.bfloat16)
    m=build_model('model_p3_asym',patch_asym); results['asym_L0-3']=evaluate(m,'asym')
    print('P3RESULTS',results,flush=True)
    json.dump(dict(results=results),open('../exp_opt68/results/proto3.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)
if __name__=='__main__': main()
