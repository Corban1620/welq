import os,sys,json,math,time,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt59/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, incoh as I, profile_exl3 as P41
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M55=Path('../exp_opt55/work/model_cap15')
KEYS=['model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']

def capture_rows(model, windows, keys, per_seq=16):
    cap={}
    handles=[]
    def make(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(per_seq,x.shape[0])).long()
            cap.setdefault(k,[]).append(x[idx].float().cpu())
        return hook
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear):
            handles.append(mod.register_forward_hook(make(name)))
    model.eval()
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
    for h in handles: h.remove()
    return {k:torch.cat(v,0) for k,v in cap.items()}

def decompose(Wt,Wq,H):
    E=(Wq-Wt).float().to(DEV); Hg=H.float().to(DEV)
    tot=CQ.h_weighted_error(E,Hg)
    diag=Hg.diagonal()
    dterm=float(((E**2).sum(1)*diag).sum())
    den=CQ.h_weighted_error(Wt.float().to(DEV),Hg)
    return dict(total=tot,diag=dterm,off=tot-dterm,diag_pct=round(dterm/max(tot,1e-30)*100,2),
                sqnr=round(-10*math.log10(max(tot/max(den,1e-12),1e-30)),3))

def main():
    from transformers import AutoModelForCausalLM
    t0=time.time()
    cap_cal=S8.capture_activations(DEV)   # exp38/55 recipe: 1 seq, 512 rows
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    audit={}
    for key in KEYS:
        X=cap_cal[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        ev=torch.linalg.eigvalsh(H.float().to(DEV)).cpu()
        tot=float(ev.sum()); effrank=float(tot**2/(ev.clamp_min(0)**2).sum())
        audit[key]=dict(cal_sequences=1,cal_seq_len=2048,rows=int(X.shape[0]),
                        rank_1e3=float((ev>1e-3*ev.max()).sum()),rank_1e6=float((ev>1e-6*ev.max()).sum()),
                        eff_rank=round(effrank,1),eig_max=float(ev.max()),eig_min=float(ev.min()),
                        tail_energy_beyond512=round(float(ev[512:].clamp_min(0).sum()/tot*100),4) if len(ev)>512 else 0.0)
    print('AUDIT',audit,flush=True)
    # eval Hessian from WT2 test windows (diagnostic only)
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    wins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    cap_ev=capture_rows(model,wins,KEYS,per_seq=128)
    # broader calibration: WT2 train split, disjoint from eval test windows
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    bkeys=KEYS+[f'model.layers.{l}.mlp.gate_proj' for l in (1,2,3)]
    cap_broad=capture_rows(model,bwins,bkeys,per_seq=16)
    del model; import gc; gc.collect(); torch.cuda.empty_cache()
    print('captured eval+broad',round(time.time()-t0,1),flush=True)
    C=S8.prepare_codebook(DEV)
    out=dict(audit=audit,modules={})
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in KEYS:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
            Wt=Whf.T.contiguous(); W55e=W55.T.contiguous()
            Wex=P41.dequant(fx,key)
            Xc=cap_cal[key]; Hcal=(Xc.T@Xc)/Xc.shape[0]; Hcal=(Hcal+Hcal.T)/2
            Xe=cap_ev[key]; Hev=(Xe.T@Xe)/Xe.shape[0]; Hev=(Hev+Hev.T)/2
            rec=dict(exp55_on_cal=decompose(Wt,W55e,Hcal),exp55_on_eval=decompose(Wt,W55e,Hev),exl3_on_eval=decompose(Wt,Wex,Hev))
            # broader-calibration requantise (exp55 recipe)
            def quant_broad(Huse):
                Hf=Huse.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
                Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
                Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
                Wqs=I.quantize_sign(Ws.cpu(),Hs.cpu(),C)
                Wq=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
                rms=float(((Wq-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
                return Wq,rms
            Wq_b,rms_b=quant_broad((cap_broad[key].T@cap_broad[key])/cap_broad[key].shape[0])
            # guardrail fallback like exp55 (exp38 baseline RMS from summary)
            base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
            if rms_b>1.02*base.get(key,9e9) or rms_b>0.36:
                Wq_b=I.quantize_sign(Wt,(cap_broad[key].T@cap_broad[key])/cap_broad[key].shape[0],C); rec['broad_fallback']=True
            else: rec['broad_fallback']=False
            rec['broad_on_eval']=decompose(Wt,Wq_b,Hev)
            rec['broad_rms']=round(float(((Wq_b-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt()),4)
            rec['broad_maxd']=round(float((Wq_b-Wt).abs().max()),4)
            out['modules'][key]=rec
            print(key,rec,flush=True)
    json.dump(out,open('../exp_opt59/results/diag59.json','w'),indent=2)

if __name__=='__main__': main()
