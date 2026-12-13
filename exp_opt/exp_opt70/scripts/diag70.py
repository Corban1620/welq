import sys,json,math,time,torch
sys.path[:0]=['../exp_opt70/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag63 as D63, diag60 as D60
from fastbcd66 import build_balanced_ivf
from fastbcd70 import bcd_v70
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
MODS=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj']
def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))
@torch.no_grad()
def encode8_fp32(rows,C,srch):
    k,n=rows.shape; g=rows.reshape(-1,8); Cf=C.float(); cn=Cf.square().sum(-1)
    idx=torch.empty(g.shape[0],dtype=torch.int64,device=g.device)
    for s in range(0,g.shape[0],4096):
        xb=g[s:s+4096]
        d=torch.addmm(cn[None,:],xb,Cf.T,beta=1.0,alpha=-2.0).add_(xb.square().sum(-1)[:,None])
        idx[s:s+4096]=d.argmin(-1)
    return C[idx].float().reshape(k,n)
def main():
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(MODS,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(MODS,ewins,per_seq_rows=128)
    print('captures',round(time.time()-t00,1),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    def loadWt(key):
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        return Whf,Whf.T.contiguous()
    def iter0_exp55(key):
        Whf,Wt=loadWt(key)
        W0,rms=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms>1.02*base.get(key,9e9) or rms>0.36: W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        return Whf,W0.T.contiguous()
    out={}
    # fp16 vs fp32 iter0 check on L1gate/L1down
    orig_encode=S8.encode8
    fpcheck={}
    for key in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
        Whf,Wt=loadWt(key)
        t=time.time(); W16=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None); t16=time.time()-t
        S8.encode8=encode8_fp32
        try:
            t=time.time(); W32=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None); t32=time.time()-t
        finally: S8.encode8=orig_encode
        fpcheck[key]=dict(fp16=metrics(Whf.to(DEV),W16.T.contiguous().to(DEV),Hb[key].float().to(DEV)),fp32=metrics(Whf.to(DEV),W32.T.contiguous().to(DEV),Hb[key].float().to(DEV)),t16=round(t16,1),t32=round(t32,1))
        print('FPCHECK',key,fpcheck[key],flush=True)
    configs=[('3G_P333',(0.35,0.15,0.06),(3,3,3),False,3),
             ('3G_P332',(0.35,0.15,0.06),(3,3,2),False,3),
             ('3G1L_P322',(0.40,0.20,0.10,0.05),(3,2,2),True,4),
             ('3G1L_P332',(0.40,0.20,0.10,0.05),(3,3,2),True,4)]
    for key in MODS:
        Whf,W0h=iter0_exp55(key); rec={'iter0':metrics(Whf.to(DEV),W0h.to(DEV),Hev[key].float().to(DEV))}
        for name,gammas,nprobes,loc,P in configs:
            t=time.time(); Wb,trig=bcd_v70(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivf,gammas=gammas,nprobes=nprobes,P=P,local_last=loc,rms_limit=0.335)
            rec[name]={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1),'trig':trig}
        out[key]=rec; print('ABL',key,{k:(v['sqnr'],v['rms'],v['maxd'],v.get('sec'),v.get('trig')) for k,v in rec.items()},flush=True)
    json.dump(dict(fpcheck=fpcheck,ablation=out),open('../exp_opt70/results/ablation.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)
if __name__=='__main__': main()
