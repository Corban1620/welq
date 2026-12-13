"""Stage2: exp55 iter0 (broad H) + fast GH-BCD gamma0.2, all 252 modules."""
import sys,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag60 as D60
from fastbcd66 import build_balanced_ivf, bcd_v66
from cslq import quantize as CQ
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); OUT=Path('../exp_opt66/work/model_v66')

def capture_all(windows):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    cap={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            idx=torch.linspace(0,x.shape[0]-1,steps=min(16,x.shape[0])).long()
            cap.setdefault(k,[]).append(x[idx].half().cpu())
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name.endswith(('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')) and isinstance(mod,torch.nn.Linear):
            hs.append(mod.register_forward_hook(mk(name)))
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {k:torch.cat(v,0) for k,v in cap.items()}

def metrics(Wm,What,H,sens):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    m=S8.metrics(Wm.cpu(),What.cpu(),H.cpu(),sens,dev='cpu') if False else None
    # SQNR/KL in engine orientation via S8.metrics expects (Wt,Wq,H,sens) engine
    m=S8.metrics(We.cpu(),E.cpu()+We.cpu(),H.cpu(),sens,dev=DEV)
    m['max_abs_delta']=float((What-Wm).abs().max())
    return m

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,OUT/p.name)
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    print('IVF built',round(time.time()-t00,1),flush=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    cap=capture_all(bwins)
    t_cap=time.time()-t00; print('broad capture (2048 rows/mod)',round(t_cap,1),'s modules',len(cap),flush=True)
    sens_all=torch.load('../exp_opt2/work/sensitivity.pt',map_location='cpu',weights_only=False)['per_key']
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    records=[]; t_iter=0.; t_bcd=0.; fb_count=0
    lf=open('../exp_opt66/results/metrics.jsonl','w')
    for shard in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shard),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
            for key,kind in S8.modules():
                wk=key+'.weight'
                if wk not in data: continue
                Whf=data[wk].float().contiguous(); Wt=Whf.T.contiguous()
                X=cap[key].float(); H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
                t=time.time(); W0,rms0=D60.quantize_exp55(Wt,H,C,K=None)
                if rms0>1.02*base.get(key,9e9) or rms0>0.36: W0=D60.quantize_incoh_mode(Wt,H,C,K=None)
                t_iter+=time.time()-t
                W0h=W0.T.contiguous()
                t=time.time(); Wb,setup,passes=bcd_v66(Whf.to(DEV),W0h.to(DEV),H.float().to(DEV),C,ivf,gamma=0.20,P=3,mode='3G',nprobe=3)
                Wb=Wb.cpu(); sec=time.time()-t; t_bcd+=sec
                rmsb=float(((Wb-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
                fb=False
                if rmsb>0.35 or (rms0>0.335 and rmsb>1.02*rms0):
                    t=time.time(); Wb,_,_=bcd_v66(Whf.to(DEV),W0h.to(DEV),H.float().to(DEV),C,ivf,gamma=0.50,P=3,mode='3G',nprobe=3)
                    Wb=Wb.cpu(); t_bcd+=time.time()-t; fb=True; fb_count+=1
                m=metrics(Whf,Wb,H,sens_all.get(key)); m.update(bcd_sec=round(sec,2),fallback_gamma05=fb,iter0_rms=round(rms0,4))
                data[wk]=Wb.to(torch.bfloat16).contiguous()
                rec=dict(key=key,kind=kind,shape_engine=list(Wt.shape),**m)
                records.append(rec); lf.write(json.dumps(rec)+'\n'); lf.flush()
                if len(records)%18==0 or len(records)<=7:
                    print(f"{len(records):3d} {key} rms={m['raw_rms_rel']:.4f} sqnr={m['h_sqnr_db']:.3f} maxd={m['max_abs_delta']:.3f} fb={fb} {time.time()-t00:.1f}s",flush=True)
                del cap[key]
            save_file(data,str(OUT/shard.name),metadata={'format':'pt'}); del data
    lf.close()
    def agg(sel):
        return dict(n=len(sel),raw_rms_mean=round(sum(r['raw_rms_rel'] for r in sel)/len(sel),6),
                    raw_rms_max=round(max(r['raw_rms_rel'] for r in sel),6),
                    h_sqnr_mean=round(sum(r['h_sqnr_db'] for r in sel)/len(sel),4),
                    h_sqnr_min=round(min(r['h_sqnr_db'] for r in sel),4),
                    kl_proxy_mean=float(sum(r['kl_proxy'] for r in sel)/len(sel)))
    gates={int(r['key'].split('.')[2]):r for r in records if r['key'].endswith('mlp.gate_proj') and int(r['key'].split('.')[2]) in (1,2,3)}
    downs={int(r['key'].split('.')[2]):r for r in records if r['key'].endswith('mlp.down_proj') and int(r['key'].split('.')[2]) in (1,2,3)}
    total_params=sum(r['shape_engine'][0]*r['shape_engine'][1] for r in records)
    eff=2.0+sum(16*(r['shape_engine'][0]+r['shape_engine'][1]) for r in records)/total_params + sum(16*r['shape_engine'][0] for r in records)/total_params
    summary=dict(payload_bpw=2.0,effective_bpw_with_scales=round(eff,6),n_modules=len(records),
                 capture_s=round(t_cap,1),iter0_s=round(t_iter,1),bcd_s=round(t_bcd,1),fallback_gamma05_count=fb_count,
                 elapsed_s=round(time.time()-t00,1),overall=agg(records),
                 by_kind={k:agg([r for r in records if r['kind']==k]) for k in ('attn','gate_proj','up_proj','down_proj')},
                 gate_L123={str(l):dict(rms=gates[l]['raw_rms_rel'],sqnr=gates[l]['h_sqnr_db'],maxd=round(gates[l]['max_abs_delta'],4)) for l in gates},
                 down_L123={str(l):dict(rms=downs[l]['raw_rms_rel'],sqnr=downs[l]['h_sqnr_db'],maxd=round(downs[l]['max_abs_delta'],4)) for l in downs},
                 worst10=[dict(key=r['key'],sqnr=r['h_sqnr_db'],rms=r['raw_rms_rel'],maxd=round(r['max_abs_delta'],4),kl=r['kl_proxy']) for r in sorted(records,key=lambda z:z['h_sqnr_db'])[:10]],
                 records=records)
    json.dump(summary,open('../exp_opt66/results/summary.json','w'),indent=2)
    print('DONE',len(records),round(time.time()-t00,1),'s fb',fb_count,'eff',summary['effective_bpw_with_scales'],flush=True)
    print(json.dumps({k:summary[k] for k in ('overall','gate_L123','down_L123','worst10')},indent=2))

if __name__=='__main__': main()
