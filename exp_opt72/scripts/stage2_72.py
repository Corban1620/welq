"""Stage2: exp55 iter0 (fp16) + fast GH-BCD 3G1L_P322 annealed, full-token H_cal batches."""
import sys,os,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, diag63 as D63, diag60 as D60, profile_exl3 as P41, incoh as I
from fastbcd66 import build_balanced_ivf
from fastbcd71 import bcd_v71
from cslq import quantize as CQ
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); OUT=Path('../exp_opt72/work/model_v72')

def metrics(Wm,What,H,sens):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),kl=round(float(CQ.weighted_proxy(E.cpu(),We.cpu(),H.cpu(),sens.float())),6) if sens is not None and sens.numel()==We.shape[1] else round(float(hp),6))

def capture_batch(model,keys,windows):
    grams={}
    def mk(k):
        def hook(m,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[k]=grams.get(k,0)+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    ntok=0
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
    for h in hs: h.remove()
    assert ntok>=131072, ntok
    return {k:v/ntok for k,v in grams.items()}, ntok

def main():
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    OUT.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,OUT/p.name)
    # disjointness check
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    cal_starts={tuple(w[0,:16].tolist()) for w in bwins}
    assert not (cal_starts & eval_starts), 'calibration/eval overlap!'
    print('disjointness OK; cal windows',len(bwins),'eval windows',len(eval_starts),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    sens_all=torch.load('../exp_opt2/work/sensitivity.pt',map_location='cpu',weights_only=False)['per_key']
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    records=[json.loads(l) for l in open('../exp_opt72/results/metrics.jsonl')] if Path('../exp_opt72/results/metrics.jsonl').exists() else []
    done_keys={r['key'] for r in records}
    t_cap=0.; t_iter=0.; t_bcd=0.; fb50=sum(1 for r in records if r.get('fb05')); trig_pro=sum(r.get('trig',{}).get('proactive',0) for r in records); trig_rev=sum(r.get('trig',{}).get('revert',0) for r in records)
    lf=open('../exp_opt72/results/metrics.jsonl','a')
    with safe_open(str(EXL3),framework='pt') as fx:
        for b0 in range(0,36,3):
            keys=[f'model.layers.{l}.{s}.{k}' for l in range(b0,b0+3) for s,k in [('self_attn','q_proj'),('self_attn','k_proj'),('self_attn','v_proj'),('self_attn','o_proj'),('mlp','gate_proj'),('mlp','up_proj'),('mlp','down_proj')]]
            keys=[k for k in keys if k not in done_keys]
            if not keys: continue
            _m=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); _m.eval()
            tc=time.time(); Hb,ntok=capture_batch(_m,keys,bwins); t_cap+=time.time()-tc
            Hb={k:v.half() for k,v in Hb.items()}
            del _m
            import gc; gc.collect(); torch.cuda.empty_cache()
            assert ntok>=131072
            for key in keys:
                with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
                Wt=Whf.T.contiguous(); H=Hb[key]; H=(H+H.T)/2
                t=time.time()
                try:
                    W0,rms0=D60.quantize_exp55(Wt,H,C,K=None)
                except Exception:
                    Hd=torch.eye(H.shape[0])
                    W0=I.quantize_sign(Wt,Hd,C); rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
                if rms0>1.02*base.get(key,9e9) or rms0>0.36:
                    try: W0=D60.quantize_incoh_mode(Wt,H,C,K=None)
                    except Exception:
                        Hd=torch.eye(H.shape[0]); W0=I.quantize_sign(Wt,Hd,C)
                    rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
                t_iter+=time.time()-t
                rlim=max(0.335,min(0.348,rms0+0.005))
                t=time.time(); Wb,trig=bcd_v71(Whf.to(DEV),W0.T.contiguous().to(DEV),H.float().to(DEV),C,ivf,gammas=(0.40,0.20,0.10,0.05),nprobes=(3,2,2),P=4,rms_limit=rlim)
                t_bcd+=time.time()-t
                rmsb=float(((Wb.cpu()-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
                fb=False
                if rmsb>0.35 or (rms0>0.335 and rmsb>1.02*rms0):
                    t=time.time(); Wb,trig2=bcd_v71(Whf.to(DEV),W0.T.contiguous().to(DEV),H.float().to(DEV),C,ivf,gammas=(0.50,),nprobes=(3,),P=3,rms_limit=1.0)
                    t_bcd+=time.time()-t; fb=True; fb50+=1; trig=trig2
                trig_pro+=trig.get('proactive',0); trig_rev+=trig.get('revert',0)
                m=metrics(Whf.to(DEV),Wb,H.float().to(DEV),sens_all.get(key))
                Wex=P41.dequant(fx,key)
                mex=metrics(Whf.to(DEV),Wex.T.contiguous().to(DEV),H.float().to(DEV),sens_all.get(key))
                rec=dict(key=key,kind=key.split('.')[-1],layer=int(key.split('.')[2]),shape_engine=list(Wt.shape),
                         sqnr=m['sqnr'],rms=m['rms'],maxd=m['maxd'],kl=m['kl'],exl3_sqnr=mex['sqnr'],gap=round(mex['sqnr']-m['sqnr'],3),
                         iter0_rms=round(rms0,4),fb05=fb,trig=trig)
                records.append(rec); lf.write(json.dumps(rec)+'\n'); lf.flush()
                # stash quantized weight bf16 CPU for final assembly
                torch.save(Wb.cpu().to(torch.bfloat16),OUT/f'w_{key.replace("/","_")}.pt')
                if len(records)%18==0: print(f"{len(records)} {key} rms={m['rms']:.4f} sqnr={m['sqnr']:.2f} fb={fb} {time.time()-t00:.0f}s",flush=True)
            del Hb
            import gc; gc.collect()
    lf.close()
    import gc; gc.collect(); torch.cuda.empty_cache()
    # assemble model shards
    for shardp in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shardp),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
            for key in list(data.keys()):
                if key.endswith('.weight'):
                    pth=OUT/f"w_{key[:-7].replace('/','_')}.pt"
                    if pth.exists(): data[key]=torch.load(str(pth),weights_only=True).T.contiguous()
            save_file(data,str(OUT/shardp.name),metadata={'format':'pt'})
    for pth in OUT.glob('w_*.pt'): pth.unlink()
    def agg(sel):
        return dict(n=len(sel),sqnr_mean=round(sum(r['sqnr'] for r in sel)/len(sel),3),sqnr_min=round(min(r['sqnr'] for r in sel),3),
                    rms_mean=round(sum(r['rms'] for r in sel)/len(sel),4),rms_max=round(max(r['rms'] for r in sel),4),
                    d_exl3=round(sum(r['gap'] for r in sel)/len(sel),3))
    total_params=sum(r['shape_engine'][0]*r['shape_engine'][1] for r in records)
    eff=2.0+sum(16*(r['shape_engine'][0]+r['shape_engine'][1]) for r in records)/total_params + sum(16*r['shape_engine'][0] for r in records)/total_params
    summary=dict(effective_bpw=round(eff,6),capture_s=round(t_cap,1),iter0_s=round(t_iter,1),bcd_s=round(t_bcd,1),
                 elapsed_s=round(time.time()-t00,1),fb50_count=fb50,proactive=trig_pro,revert=trig_rev,
                 rms_gt35=int(sum(r['rms']>0.35 for r in records)),
                 overall=agg(records),
                 by_proj={k:agg([r for r in records if r['kind']==k]) for k in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')},
                 worst10=[dict(key=r['key'],gap=r['gap'],sqnr=r['sqnr'],exl3=r['exl3_sqnr'],rms=r['rms'],maxd=r['maxd']) for r in sorted(records,key=lambda z:-z['gap'])[:10]],
                 maxd_outliers=[dict(key=r['key'],maxd=r['maxd']) for r in sorted(records,key=lambda z:-z['maxd'])[:10] if r['maxd']>0.5])
    json.dump(summary,open('../exp_opt72/results/summary.json','w'),indent=2)
    print('DONE',summary['elapsed_s'],'eff',summary['effective_bpw'],'fb50',fb50,flush=True)
    print(json.dumps({k:summary[k] for k in ('overall','by_proj','worst10')},indent=2))

if __name__=='__main__': main()
