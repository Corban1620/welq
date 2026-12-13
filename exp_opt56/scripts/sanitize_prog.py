"""Progressive cap fallback (15->4->2->1) + exp46 beam (L0-3)."""
import sys,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt56/scripts','../exp_opt51/scripts','../exp_opt46/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from sanitize_beam import encode8_beam
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); OUT=Path('../exp_opt56/work/model_prog56')
CAPS=[15.0,4.0,2.0,1.0]

def dcaps(H,M):
    diag=H.float().to(DEV).diagonal().clamp_min(0)
    med=diag.median().clamp_min(1e-12)
    return ((diag/med).clamp_min(1.0)**0.25).clamp(max=M)

@torch.no_grad()
def quantize_beam_scaled(Wt,H,C,M):
    Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    Dc=dcaps(Hf,M)
    Ws=Wt.float().to(DEV)*Dc[:,None]
    Hs0=Hf/Dc[:,None]/Dc[None,:]
    x,su,sv,din,dout=I.regularize_sign(Ws)
    Hs=CQ.rotate_hessian(Hs0,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1)
    Hs=(A+A.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None
    for mult in (0.025,0.1,0.5,2.0):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); break
        except Exception: pass
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,nn=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        q[i0*16:(i0+1)*16]=encode8_beam(rows,C,srch,L,i0,kk)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    y=y/Dc[:,None]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    # refit in original domain: scaled-back su/sv adjusted by Dc on input axis handled by refit on (Wt,y)
    y,_,_=refit_gpu(Wt.float().to(DEV),y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def quantize_attempt(Wt,H,C,M,beam):
    if M==1.0 and not beam:
        return I.quantize_sign(Wt,H,C)
    if beam:
        return quantize_beam_scaled(Wt,H,C,M)
    Hf=H.float().to(DEV); Dc=dcaps(Hf,M)
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=I.quantize_sign(Ws.cpu(),Hs.cpu(),C)
    return (Wqs.float().to(DEV)/Dc[:,None]).cpu()

def metrics(Wt,Wq,H,sens):
    m=S8.metrics(Wt,Wq,H,sens,dev=DEV)
    E=(Wq-Wt).float(); m['max_abs_delta']=float(E.abs().max())
    return m

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,OUT/p.name)
    t0=time.time(); cap=S8.capture_activations(DEV); C=S8.prepare_codebook(DEV)
    sens_all=torch.load('../exp_opt2/work/sensitivity.pt',map_location='cpu',weights_only=False)['per_key']
    BASE={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    records=[]; total_bits=0.0; total_params=0; tier_counts={str(m):0 for m in CAPS}
    lf=open('../exp_opt56/results/metrics.jsonl','w')
    for shard in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shard),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
            for key,kind in S8.modules():
                wk=key+'.weight'
                if wk not in data: continue
                Whf=data[wk].float().contiguous(); Wt=Whf.T.contiguous()
                X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
                beam=int(key.split('.')[2])<=3
                Wq=None; chosen=None
                for M in CAPS:
                    cand=quantize_attempt(Wt,H,C,M,beam)
                    rms=float((cand-Wt).square().mean().sqrt()/Wt.square().mean().sqrt())
                    if rms<=1.02*BASE.get(key,9e9) and rms<=0.36:
                        Wq=cand; chosen=M; break
                if Wq is None:
                    Wq=quantize_attempt(Wt,H,C,1.0,beam); chosen=1.0
                tier_counts[str(chosen)]+=1
                m=metrics(Wt,Wq,H,sens_all.get(key)); m['cap_tier']=chosen; m['beam']=beam
                data[wk]=Wq.T.to(torch.bfloat16).contiguous()
                inp,out=Wt.shape
                total_bits+=2.0*inp*out+16*(inp+out)+(16*inp if chosen>1.0 else 0)
                total_params+=inp*out
                rec=dict(key=key,kind=kind,shape_engine=list(Wt.shape),**m)
                records.append(rec); lf.write(json.dumps(rec)+'\n'); lf.flush()
                if len(records)%18==0 or len(records)<=7:
                    print(f"{len(records):3d} {key} cap={chosen} beam={beam} rms={m['raw_rms_rel']:.4f} sqnr={m['h_sqnr_db']:.3f} maxd={m['max_abs_delta']:.3f} {time.time()-t0:.1f}s",flush=True)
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
    summary=dict(caps=CAPS,tier_counts=tier_counts,payload_bpw=2.0,
                 effective_bpw_with_scales=round(total_bits/total_params,6),n_modules=len(records),
                 elapsed_s=round(time.time()-t0,1),overall=agg(records),
                 by_kind={k:agg([r for r in records if r['kind']==k]) for k in ('attn','gate_proj','up_proj','down_proj')},
                 gate_L123={str(l):dict(rms=gates[l]['raw_rms_rel'],sqnr=gates[l]['h_sqnr_db'],maxd=round(gates[l]['max_abs_delta'],4),cap=gates[l]['cap_tier']) for l in gates},
                 down_L123={str(l):dict(rms=downs[l]['raw_rms_rel'],sqnr=downs[l]['h_sqnr_db'],maxd=round(downs[l]['max_abs_delta'],4),cap=downs[l]['cap_tier']) for l in downs},
                 records=records)
    json.dump(summary,open('../exp_opt56/results/summary.json','w'),indent=2)
    print('DONE',len(records),round(time.time()-t0,1),'s tiers',tier_counts,'eff',summary['effective_bpw_with_scales'],flush=True)
    print(json.dumps({k:summary[k] for k in ('overall','gate_L123','down_L123')},indent=2))

if __name__=='__main__': main()
