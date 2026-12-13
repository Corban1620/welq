"""exp73 Part 2: strict-fp32 streaming gram capture (1 layer at a time) + gated diagnosis
on affected modules only: L0 k_proj, L34 down_proj, L35 down_proj.
H_cal: train windows 0..127 (131072 tok). H_eval: held-out train windows 128..191 (65536 tok).
Checkpointed: work/grams73.pt (fp32 grams+stats), results/diag73.jsonl (per variant), work/cand_*.pt (bf16 BCD outputs, HF orient)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt73/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, diag60 as D60, profile_exl3 as P41
from fastbcd66 import build_balanced_ivf
from fastbcd71 import bcd_v71
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); V72=Path('../exp_opt72/work/model_v72')
WORK=Path('../exp_opt73/work'); RES=Path('../exp_opt73/results')
AFFECTED=['model.layers.0.self_attn.k_proj','model.layers.34.mlp.down_proj','model.layers.35.mlp.down_proj']

def shard_map(base):
    idx=json.load(open(base/'model.safetensors.index.json')); return idx['weight_map']
def get_w(base,key):
    wm=shard_map(base)
    with safe_open(str(base/wm[key+'.weight']),framework='pt') as f: return f.get_tensor(key+'.weight')

def sq_metrics(Whf,What,H):
    E=(What-Whf).T.contiguous().float(); We=Whf.T.contiguous().float()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),
                rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4))

def build_windows():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    wins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(192)]
    starts={tuple(w[0,:16].tolist()) for w in wins}
    assert not (starts & eval_starts), 'cal/eval-H vs WT2-test overlap!'
    return wins[:128], wins[128:]

def capture_layer(key,cal,evl):
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); m.eval()
    grams={'cal':None,'evl':None}; phase=['cal']
    def hook(mod,inp,out):
        x=inp[0].detach()
        if x.ndim==3: x=x[0]
        g=(x.float().T@x.float()).cpu()
        grams[phase[0]]=g if grams[phase[0]] is None else grams[phase[0]]+g
    hs=[]
    for name,mod in m.named_modules():
        if name==key and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(hook))
    assert hs, key
    for w in cal:
        with torch.inference_mode(): m.model(input_ids=w.to(DEV),use_cache=False)
    phase[0]='evl'
    for w in evl:
        with torch.inference_mode(): m.model(input_ids=w.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del m; gc.collect(); torch.cuda.empty_cache()
    Hc=grams['cal']/(len(cal)*1024); He=grams['evl']/(len(evl)*1024)
    Hc=(Hc+Hc.T)/2; He=(He+He.T)/2
    return Hc.float(),He.float()

def gram_stats(H):
    d=H.diagonal(); med=float(d.median())
    return dict(finite=bool(torch.isfinite(H).all()),max_abs=float(H.abs().max()),
                diag_max=float(d.max()),diag_med=med,diag_max_med_ratio=float(d.max()/med) if med>0 else float('inf'),
                diag_min=float(d.min()))

def quantize_cap(Wt,H,C,cap):
    if cap is None:
        Wq=D60.quantize_incoh_mode(Wt,H,C,K=None)
        return Wq,float(((Wq-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt()),None
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=float(cap))
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=D60.quantize_incoh_mode(Ws.cpu(),Hs.cpu(),C,K=None)
    Wq=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
    return Wq,float(((Wq-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt()),Dc.cpu()

def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    gfile=WORK/'grams73.pt'
    grams=torch.load(str(gfile),weights_only=False) if gfile.exists() else {}
    if any(k not in grams for k in AFFECTED):
        cal,evl=build_windows(); print('windows cal',len(cal),'evl',len(evl),flush=True)
        for key in AFFECTED:
            if key in grams: continue
            t=time.time(); Hc,He=capture_layer(key,cal,evl)
            grams[key]=dict(Hcal=Hc,Heval=He,stats_cal=gram_stats(Hc),stats_evl=gram_stats(He))
            torch.save(grams,str(gfile))
            print('captured',key,grams[key]['stats_cal'],'%.0fs'%(time.time()-t),flush=True)
    lf=open(RES/'diag73.jsonl','a')
    done=set()
    if (RES/'diag73.jsonl').exists():
        done={(json.loads(l)['key'],json.loads(l)['variant']) for l in open(RES/'diag73.jsonl')}
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'],rec['variant'],'done %.0fs'%(time.time()-t00),flush=True)
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in AFFECTED:
            Hc=grams[key]['Hcal']; He=grams[key]['Heval']; st=grams[key]['stats_cal']
            Whf=get_w(SRC,key).float(); Wt=Whf.T.contiguous()
            Wimp=get_w(V72,key).float()
            Wex=P41.dequant(fx,key).T.contiguous().float()  # engine->HF
            bl=dict(key=key,variant='baselines_fp32H',gram_stats_cal=st,
                    imprint72=dict(cal=sq_metrics(Whf,Wimp,Hc),evl=sq_metrics(Whf,Wimp,He)),
                    exl3=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He)))
            if (key,'baselines_fp32H') not in done: log(bl)
            # iter0 variants
            iter0={}
            caps=[('cap15',15.0),('cap8',8.0),('cap4',4.0),('off',None)] if 'k_proj' in key else [('cap15',15.0)]
            Dc_info={}
            for cname,cap in caps:
                t=time.time()
                try:
                    W0,rms0,Dc=quantize_cap(Wt,Hc,C,cap)
                except Exception as e:
                    log(dict(key=key,variant=f'iter0_{cname}',error=repr(e))); continue
                guard=False
                if cname=='cap15':
                    if rms0>1.02*base.get(key,9e9) or rms0>0.36:
                        W0=D60.quantize_incoh_mode(Wt,Hc,C,K=None); rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt()); guard=True
                m=dict(cal=sq_metrics(Whf,W0.T.contiguous(),Hc),evl=sq_metrics(Whf,W0.T.contiguous(),He))
                rec=dict(key=key,variant=f'iter0_{cname}',cap=cap,guardrail_fallback_noDc=guard,iter0_rms_raw=round(rms0,4),
                         sec=round(time.time()-t,1),metrics=m)
                if Dc is not None:
                    rec['Dc']=dict(max=float(Dc.max()),frac_at_cap=float((Dc>=float(cap)-1e-6).float().mean()),frac_eq_1=float((Dc<=1.000001).float().mean()))
                if (key,f'iter0_{cname}') not in done: log(rec)
                iter0[cname]=(W0,rms0)
            # BCD variants on cap15 iter0 (+ best-iter0 for k_proj under std/low)
            def run_bcd(vname,W0,rms0,gammas,P,nprobes,rlim_mode):
                if (key,vname) in done: return
                rlim=max(0.335,min(0.348,rms0+0.005)) if rlim_mode=='formula' else 1.0
                t=time.time()
                Wb,trig=bcd_v71(Whf.to(DEV),W0.T.contiguous().to(DEV),Hc.float().to(DEV),C,ivf,gammas=gammas,nprobes=nprobes,P=P,rms_limit=rlim)
                Wb=Wb.cpu().float()
                tag=f"{key.split('.')[2]}_{key.split('.')[-1].replace('_proj','')}_{vname}"
                tpath=WORK/f'cand_{tag}.pt'; torch.save(Wb.to(torch.bfloat16),str(tpath))
                Wbb=Wb.to(torch.bfloat16).float()
                rec=dict(key=key,variant=vname,gammas=list(gammas),P=P,nprobes=list(nprobes),rlim=rlim,trig=trig,sec=round(time.time()-t,1),
                         cand=str(tpath),
                         fp32=dict(cal=sq_metrics(Whf,Wb,Hc),evl=sq_metrics(Whf,Wb,He)),
                         bf16=dict(cal=sq_metrics(Whf,Wbb,Hc),evl=sq_metrics(Whf,Wbb,He)))
                if 'down' in key and rec['bf16']['evl']['maxd']>0.5:
                    E=(Wbb-Whf); idx=int(E.abs().argmax()); r,c=divmod(idx,E.shape[1])
                    rec['maxd_loc']=dict(row=r,col=c,val=float(E[r,c]),w_hf=float(Wbb[r,c]),w_src=float(Whf[r,c]))
                log(rec)
            if 'cap15' in iter0:
                W0,rms0=iter0['cap15']
                run_bcd('bcd_std_cap15',W0,rms0,(0.40,0.20,0.10,0.05),4,(3,2,2),'formula')
                if 'k_proj' in key:
                    run_bcd('bcd_gentle_user_cap15',W0,rms0,(0.40,0.25,0.15,0.10),4,(3,2,2),'formula')
                    run_bcd('bcd_low_cap15',W0,rms0,(0.15,0.08,0.04),3,(3,2,2),'formula')
                    run_bcd('bcd_diag_g40_nolimit',W0,rms0,(0.40,),1,(3,),'nolimit')
                    run_bcd('bcd_diag_g20_nolimit',W0,rms0,(0.20,),1,(3,),'nolimit')
                    run_bcd('bcd_diag_g10_nolimit',W0,rms0,(0.10,),1,(3,),'nolimit')
            if 'down' in key and 'cap15' in iter0:
                W0,rms0=iter0['cap15']
                run_bcd('bcd_low_cap15',W0,rms0,(0.15,0.08,0.04),3,(3,2,2),'formula')
    lf.close()
    print('DIAG73 DONE %.0fs'%(time.time()-t00),flush=True)

if __name__=='__main__': main()
