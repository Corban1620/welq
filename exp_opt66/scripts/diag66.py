import sys,json,math,time,torch
sys.path[:0]=['../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag63 as D63, diag60 as D60, incoh as I
from fastbcd66 import build_balanced_ivf, bcd_v66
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
    t00=time.time(); C=S8.prepare_codebook(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    keys9=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(keys9,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(keys9,ewins,per_seq_rows=128)
    print('captures',round(time.time()-t00,1),flush=True)
    ivfs={}
    for nc,cap in [(1024,72),(2048,40)]:
        t=time.time(); ivfs[nc]=build_balanced_ivf(C,nc,cap); print(f'IVF Nc={nc} cap{cap} built {time.time()-t:.1f}s Lmax={ivfs[nc]["Lmax"]}',flush=True)
    # recall sanity on L1q regularized sample
    with safe_open(str(shard[keys9[1]+'.weight']),framework='pt') as f: Wt1=f.get_tensor(keys9[1]+'.weight').float().T.contiguous()
    xr,_,_,_,_=I.regularize_sign(Wt1.to(DEV))
    sample=xr[:256].reshape(-1,8)[:10000].float()
    exact=S8.nearest8(sample,C,S8.make_search(C))
    recalls={}
    for nc,vi in ivfs.items():
        sc=sample.half()@vi['cent'].T-vi['half_norm2'][None,:]
        for P in ((2,3,4) if nc==1024 else (3,4,5)):
            u=sc.topk(P,dim=1).indices
            cand=vi['Cidx'][u].reshape(sample.shape[0],-1)
            recalls[f'Nc{nc}_P{P}']=round(float((cand==exact[:,None]).any(1).float().mean()),4)
    print('RECALL',recalls,flush=True)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    def iter0(key):
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        W0,rms=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms>1.02*base.get(key,9e9) or rms>0.36: W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        return Whf,W0.T.contiguous()
    abl_keys=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']
    configs=[(1024,3,'3G'),(1024,3,'2G1L'),(1024,3,'2G'),(1024,2,'3G'),(1024,2,'2G1L'),(2048,4,'3G'),(2048,4,'2G1L'),(2048,4,'2G'),(2048,3,'3G'),(2048,3,'2G1L')]
    abl={}
    for key in abl_keys:
        Whf,W0h=iter0(key); rec={}
        for nc,Pp,mode in configs:
            P=2 if mode=='2G' else 3
            t=time.time(); Wb,setup,passes=bcd_v66(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivfs[nc],gamma=0.20,P=P,mode=mode,nprobe=Pp)
            sec=round(time.time()-t,1)
            rec[f'Nc{nc}_P{Pp}_{mode}']={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':sec,'setup_ms':setup,'pass_ms':passes}
        abl[key]=rec; print('ABL',key,{k:(v['sqnr'],v['rms'],v['maxd'],v['sec']) for k,v in rec.items()},flush=True)
    # selection: fastest meeting thresholds else closest (max min-margin)
    thr={'model.layers.1.self_attn.q_proj':27.35,'model.layers.1.mlp.gate_proj':43.45,'model.layers.1.mlp.down_proj':20.45}
    scored=[]
    for name in abl[abl_keys[0]]:
        ok=all(abl[k][name]['sqnr']>=thr[k] and abl[k][name]['rms']<=0.335 and abl[k][name]['sec']<5.0 for k in abl_keys) and abl['model.layers.1.mlp.gate_proj'][name]['maxd']<=0.20
        margin=min(abl[k][name]['sqnr']-thr[k] for k in abl_keys)
        scored.append((0 if ok else 1,-margin,sum(abl[k][name]['sec'] for k in abl_keys),name))
    scored.sort(); sel=scored[0][3]
    print('SELECTED',sel,scored,flush=True)
    import re
    m=re.match(r'Nc(\d+)_P(\d+)_(.+)',sel); nc_sel,Pp_sel,mode_sel=int(m.group(1)),int(m.group(2)),m.group(3)
    Psel=2 if mode_sel=='2G' else 3
    stage1={}
    for key in keys9:
        Whf,W0h=iter0(key)
        t=time.time(); Wb,setup,passes=bcd_v66(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivfs[nc_sel],gamma=0.20,P=Psel,mode=mode_sel,nprobe=Pp_sel)
        sec=round(time.time()-t,1)
        stage1[key]=dict(iter0_eval=metrics(Whf.to(DEV),W0h.to(DEV),Hev[key].float().to(DEV)),
                         bcd={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':sec,'setup_ms':setup,'pass_ms':passes})
        print('S1',key,stage1[key],flush=True)
    json.dump(dict(recall=recalls,ablation=abl,selected=sel,stage1=stage1),open('../exp_opt66/results/diag66.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)

if __name__=='__main__': main()
