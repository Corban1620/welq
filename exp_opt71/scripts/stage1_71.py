import sys,json,math,time,torch
sys.path[:0]=['../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, diag63 as D63, diag60 as D60, profile_exl3 as P41
from fastbcd66 import build_balanced_ivf, bcd_v66
from fastbcd70 import bcd_v70
from fastbcd71 import bcd_v71
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
KEYS=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]+['model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj','model.layers.16.mlp.gate_proj','model.layers.23.mlp.down_proj']
def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum()); tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))
def main():
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(KEYS,bwins,per_seq_rows=None)
    assert sum(w.shape[1] for w in bwins)>=131072
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(KEYS,ewins,per_seq_rows=128)
    print('captures',round(time.time()-t00,1),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    def loadWt(key):
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        return Whf,Whf.T.contiguous()
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    def iter0(key):
        Whf,Wt=loadWt(key)
        W0,rms=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms>1.02*base.get(key,9e9) or rms>0.36: W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        return Whf,W0.T.contiguous()
    # Step0: exp70 vs exp66 1-pass totals + setup components on L1 gate/down
    prof={}
    for key in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
        Whf,W0h=iter0(key); H=Hb[key].float().to(DEV); inn=H.shape[0]
        traces=torch.stack([H[b:b+8,b:b+8].diagonal().sum() for b in range(0,inn,8)])
        border=torch.argsort(traces,descending=True)
        colperm=torch.cat([torch.arange(int(b)*8,int(b)*8+8,device=DEV) for b in border])
        torch.cuda.synchronize(); t=time.perf_counter(); Hr=H[colperm][:,colperm]; torch.cuda.synchronize(); t_perm=round((time.perf_counter()-t)*1000,1)
        t=time.perf_counter(); invs=torch.linalg.inv(torch.stack([Hr[b:b+8,b:b+8] for b in range(0,inn,8)])); torch.cuda.synchronize(); t_inv=round((time.perf_counter()-t)*1000,1)
        t=time.perf_counter(); G=(Whf.to(DEV)[:,colperm]-W0h.to(DEV)[:,colperm])@Hr; torch.cuda.synchronize(); t_g=round((time.perf_counter()-t)*1000,1)
        t=time.time(); bcd_v66(Whf.to(DEV),W0h.to(DEV),H,C,ivf,gamma=0.20,P=1,mode='3G',nprobe=3); t66=round(time.time()-t,2)
        t=time.time(); bcd_v70(Whf.to(DEV),W0h.to(DEV),H,C,ivf,gammas=(0.20,),nprobes=(3,),P=1,local_last=False,rms_limit=0.335); t70=round(time.time()-t,2)
        prof[key]=dict(permute_ms=t_perm,inv_ms=t_inv,G_ms=t_g,v66_1pass_s=t66,v70_1pass_s=t70)
        print('STEP0',key,prof[key],flush=True)
    out={}
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in KEYS:
            Whf,W0h=iter0(key)
            t=time.time(); Wb,trig=bcd_v71(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivf,gammas=(0.40,0.20,0.10,0.05),nprobes=(3,2,2),P=4,rms_limit=0.335)
            sec=round(time.time()-t,1)
            Wex=P41.dequant(fx,key)
            rec=dict(iter0=metrics(Whf.to(DEV),W0h.to(DEV),Hev[key].float().to(DEV)),
                     bcd={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':sec,'trig':trig},
                     exl3=metrics(Whf.to(DEV),Wex.T.contiguous().to(DEV),Hev[key].float().to(DEV)))
            out[key]=rec; print('S1',key,rec,flush=True)
    json.dump(dict(profile=prof,stage1=out),open('../exp_opt71/results/stage1.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)
if __name__=='__main__': main()
