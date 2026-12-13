import sys,json,math,time,torch
sys.path[:0]=['../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag63 as D63, diag60 as D60
from fastbcd66 import build_balanced_ivf
from fastbcd71 import bcd_v71
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
KEYS=['model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj']
def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))
def main():
    C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(KEYS,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(KEYS,ewins,per_seq_rows=128)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    cfgs={'A_3G_P322':dict(gammas=(0.38,0.16,0.06),nprobes=(3,2,2),P=3,local_last=False),
          'B_3G1L_P322':dict(gammas=(0.40,0.20,0.10,0.05),nprobes=(3,2,2),P=4,local_last=True)}
    out={}
    for key in KEYS:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        W0,rms0=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms0>1.02*base.get(key,9e9) or rms0>0.36: W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        rec={'iter0':metrics(Whf.to(DEV),W0.T.contiguous().to(DEV),Hev[key].float().to(DEV))}
        for nm,cfg in cfgs.items():
            t=time.time(); Wb,trig=bcd_v71(Whf.to(DEV),W0.T.contiguous().to(DEV),Hb[key].float().to(DEV),C,ivf,rms_limit=0.335,**cfg)
            rec[nm]={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1),'trig':trig}
        out[key]=rec; print(key,rec,flush=True)
    json.dump(out,open('../exp_opt72/results/tiebreak.json','w'),indent=2)
if __name__=='__main__': main()
