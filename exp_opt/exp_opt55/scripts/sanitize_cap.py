"""Stage 2: alpha=0.25 pre-Hadamard diagonal-Hessian scaling, full model."""
import sys,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt53/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from cslq import quantize as CQ
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); OUT=Path('../exp_opt55/work/model_cap15')
ALPHA=0.25

def quantize_scaled(Wt,H,C):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0)
    med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**ALPHA).clamp(max=15.0)
    Ws=Wt.float().to(DEV)*Dc[:,None]
    Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=I.quantize_sign(Ws.cpu(),Hs.cpu(),C)
    return (Wqs.float().to(DEV)/Dc[:,None]).cpu()

def metrics(Wt,Wq,H,sens):
    m=S8.metrics(Wt,Wq,H,sens,dev=DEV)
    E=(Wq-Wt).float()
    m['max_abs_delta']=float(E.abs().max())
    return m

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,OUT/p.name)
    t0=time.time(); cap=S8.capture_activations(DEV); C=S8.prepare_codebook(DEV)
    sens_all=torch.load('../exp_opt2/work/sensitivity.pt',map_location='cpu',weights_only=False)['per_key']
    BASE38RMS={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    mods=S8.modules(); records=[]; total_bits=0.0; total_params=0
    lf=open('../exp_opt55/results/metrics.jsonl','w')
    for shard in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shard),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
            for key,kind in mods:
                wk=key+'.weight'
                if wk not in data: continue
                Whf=data[wk].float().contiguous(); Wt=Whf.T.contiguous()
                X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
                Wq=quantize_scaled(Wt,H,C)
                _rms=float((Wq-Wt).square().mean().sqrt()/Wt.square().mean().sqrt())
                _base=BASE38RMS.get(key, 9e9)
                kept_dc=True
                if _rms>1.02*_base or _rms>0.36:
                    Wq=I.quantize_sign(Wt,H,C); kept_dc=False
                m=metrics(Wt,Wq,H,sens_all.get(key)); m['kept_dc']=kept_dc
                data[wk]=Wq.T.to(torch.bfloat16).contiguous()
                inp,out=Wt.shape
                total_bits+=2.0*inp*out + 16*(inp+out) + (16*inp if kept_dc else 0)
                total_params+=inp*out
                rec=dict(key=key,kind=kind,alpha=ALPHA,shape_engine=list(Wt.shape),**m)
                records.append(rec); lf.write(json.dumps(rec)+'\n'); lf.flush()
                if len(records)%18==0 or len(records)<=7:
                    print(f"{len(records):3d} {key} rms={m['raw_rms_rel']:.4f} sqnr={m['h_sqnr_db']:.3f} maxd={m['max_abs_delta']:.3f} {time.time()-t0:.1f}s",flush=True)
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
    summary=dict(alpha=ALPHA,payload_bpw=2.0,effective_bpw_with_scales=round(total_bits/total_params,6),
                 n_modules=len(records),elapsed_s=round(time.time()-t0,1),overall=agg(records),
                 by_kind={k:agg([r for r in records if r['kind']==k]) for k in ('attn','gate_proj','up_proj','down_proj')},
                 gate_L123={str(l):dict(rms=gates[l]['raw_rms_rel'],sqnr=gates[l]['h_sqnr_db'],maxd=round(gates[l]['max_abs_delta'],4)) for l in gates},
                 records=records)
    summary['kept_dc_count']=sum(1 for r in records if r.get('kept_dc'))
    summary['fallback_count']=sum(1 for r in records if not r.get('kept_dc'))
    json.dump(summary,open('../exp_opt55/results/summary.json','w'),indent=2)
    print('DONE',len(records),round(time.time()-t0,1),'s effbpw',summary['effective_bpw_with_scales'],flush=True)
    print(json.dumps({k:summary[k] for k in ('overall','gate_L123')},indent=2))

if __name__=='__main__': main()
