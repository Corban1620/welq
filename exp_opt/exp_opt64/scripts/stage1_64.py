import sys,json,math,time,torch
sys.path[:0]=['../exp_opt64/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag63 as D63, diag60 as D60
from fastbcd import build_ivf1024, bcd_fast2
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum()); tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))
def main():
    C=S8.prepare_codebook(DEV); ivf=build_ivf1024(C); print('IVF1024 Lmax',ivf['Lmax'],flush=True)
    keys=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(keys,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(keys,ewins,per_seq_rows=128)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    out={}
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        W0,rms0=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms0>1.02*base.get(key,9e9) or rms0>0.36:
            W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        W0h=W0.T.contiguous()
        rec={'iter0':{**metrics(Whf.to(DEV),W0h.to(DEV),Hb[key].to(DEV)),'eval':metrics(Whf.to(DEV),W0h.to(DEV),Hev[key].to(DEV))}}
        t=time.time(); Wb=bcd_fast2(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivf,gamma=0.20,P=3,K=32,local_after_first=False)
        rec['bcd']={**metrics(Whf.to(DEV),Wb,Hb[key].to(DEV)),'eval':metrics(Whf.to(DEV),Wb,Hev[key].to(DEV)),'sec':round(time.time()-t,1)}
        out[key]=rec
        print(key,'iter0eval',rec['iter0']['eval']['sqnr'],'bcd eval',rec['bcd']['eval']['sqnr'],'rms',rec['bcd']['rms'],'maxd',rec['bcd']['maxd'],'sec',rec['bcd']['sec'],flush=True)
    json.dump(out,open('../exp_opt64/results/stage1.json','w'),indent=2)
if __name__=='__main__': main()
