"""exp57: exp55 capped-Dc pipeline + surgical L0-3 q/k/v 2.5bpw shield,
2 donor matrices at 1.5bpw from late gate/up (lowest exp55 KL-proxy)."""
import sys,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt57/scripts','../exp_opt51/scripts','../exp_opt46/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from cslq import quantize as CQ
from welq4_engine import refit_gpu
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); OUT=Path('../exp_opt57/work/model_shield57')

def dcaps(H,M=15.0):
    diag=H.float().to(DEV).diagonal().clamp_min(0)
    med=diag.median().clamp_min(1e-12)
    return ((diag/med).clamp_min(1.0)**0.25).clamp(max=M)

@torch.no_grad()
def nearest_small(x,C,chunk=16384):
    idx=torch.empty(x.shape[0],dtype=torch.int64,device=x.device); Cf=C.float(); cn=Cf.square().sum(-1)[None,:]
    for s0 in range(0,x.shape[0],chunk):
        xb=x[s0:s0+chunk]
        d=torch.addmm(cn,xb,Cf.T,beta=1.0,alpha=-2.0).add_(xb.square().sum(-1)[:,None])
        idx[s0:s0+chunk]=d.argmin(-1)
    return idx

@torch.no_grad()
def encode_mode(rows,C,Cr,C4,mode,srch):
    k,n=rows.shape
    if mode=='4d':
        g=rows.reshape(k,n//16,4,4).reshape(-1,4,4); q=torch.empty_like(g)
        for sp in range(4):
            ii=nearest_small(g[:,sp],C4[sp]); q[:,sp]=C4[sp][ii].float()
        return q.reshape(k,n)
    g=rows.reshape(k,n//8,8).reshape(-1,8)
    ii=S8.nearest8(g,C,srch); q=C[ii].float()
    if mode=='res':
        jj=nearest_small(g-q,Cr); q=q+Cr[jj].float()
    return q.reshape(k,n)

@torch.no_grad()
def quantize_mode(Wt,H,bundle,mode,scaled=True):
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    if scaled:
        Dc=dcaps(Hf,15.0); Ws=Wf*Dc[:,None]; Hs0=Hf/Dc[:,None]/Dc[None,:]
    else:
        Dc=torch.ones(Wf.shape[0],device=DEV); Ws=Wf; Hs0=Hf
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
    srch=S8.make_search(bundle['C8']); q=torch.zeros_like(x); kk,nn=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        q[i0*16:(i0+1)*16]=encode_mode(rows,bundle['C8'],bundle['Cr'],bundle['C4'],mode,srch)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    y=y/Dc[:,None]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def rms_rel(Wt,Wq):
    return float((Wq-Wt).square().mean().sqrt()/Wt.square().mean().sqrt())

def metrics(Wt,Wq,H,sens):
    m=S8.metrics(Wt,Wq,H,sens,dev=DEV)
    E=(Wq-Wt).float(); m['max_abs_delta']=float(E.abs().max())
    return m

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,OUT/p.name)
    t0=time.time(); cap=S8.capture_activations(DEV)
    bundle={k:v.to(DEV) for k,v in torch.load('../exp_opt39/work/codebooks_adaptive2.pt',map_location='cpu',weights_only=False).items()}
    sens_all=torch.load('../exp_opt2/work/sensitivity.pt',map_location='cpu',weights_only=False)['per_key']
    BASE={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    r55=[json.loads(l) for l in open('../exp_opt55/results/metrics.jsonl')]
    cand=sorted([r for r in r55 if int(r['key'].split('.')[2])>=33 and r['key'].split('.')[-1] in ('gate_proj','up_proj')],key=lambda r:r['kl_proxy'])
    donors={cand[0]['key'],cand[1]['key']}
    print('DONORS',[(d,round(float([r for r in cand if r['key']==d][0]['kl_proxy']),6)) for d in donors],flush=True)
    records=[]; total_bits=0.0; total_params=0
    lf=open('../exp_opt57/results/metrics.jsonl','w')
    for shard in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shard),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
            for key,kind in S8.modules():
                wk=key+'.weight'
                if wk not in data: continue
                lay=int(key.split('.')[2]); suf=key.split('.')[-1]
                mode='res' if (lay<=3 and suf in ('q_proj','k_proj','v_proj')) else ('4d' if key in donors else 'base')
                Whf=data[wk].float().contiguous(); Wt=Whf.T.contiguous()
                X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
                Wq=quantize_mode(Wt,H,bundle,mode,scaled=True); kept=True
                r_=rms_rel(Wt,Wq)
                lim = 0.48 if mode=='4d' else 0.36
                if r_>1.02*BASE.get(key,9e9) or r_>lim:
                    Wq=quantize_mode(Wt,H,bundle,mode,scaled=False); kept=False
                m=metrics(Wt,Wq,H,sens_all.get(key)); m.update(mode=mode,kept_dc=kept)
                data[wk]=Wq.T.to(torch.bfloat16).contiguous()
                inp,out=Wt.shape
                bpw={'res':2.5,'4d':1.5,'base':2.0}[mode]
                total_bits+=bpw*inp*out+16*(inp+out)+(16*inp if kept else 0); total_params+=inp*out
                rec=dict(key=key,kind=kind,shape_engine=list(Wt.shape),**m)
                records.append(rec); lf.write(json.dumps(rec)+'\n'); lf.flush()
                if len(records)%18==0 or len(records)<=7:
                    print(f"{len(records):3d} {key} mode={mode} kept={kept} rms={m['raw_rms_rel']:.4f} sqnr={m['h_sqnr_db']:.3f} maxd={m['max_abs_delta']:.3f} {time.time()-t0:.1f}s",flush=True)
                del cap[key]
            save_file(data,str(OUT/shard.name),metadata={'format':'pt'}); del data
    lf.close()
    def agg(sel):
        return dict(n=len(sel),raw_rms_mean=round(sum(r['raw_rms_rel'] for r in sel)/len(sel),6),
                    raw_rms_max=round(max(r['raw_rms_rel'] for r in sel),6),
                    h_sqnr_mean=round(sum(r['h_sqnr_db'] for r in sel)/len(sel),4),
                    h_sqnr_min=round(min(r['h_sqnr_db'] for r in sel),4),
                    kl_proxy_mean=float(sum(r['kl_proxy'] for r in sel)/len(sel)))
    payload=sum({'res':2.5,'4d':1.5,'base':2.0}[r['mode']]*r['shape_engine'][0]*r['shape_engine'][1] for r in records)/total_params
    summary=dict(donors=sorted(donors),payload_bpw=round(payload,6),effective_bpw_with_scales=round(total_bits/total_params,6),
                 n_modules=len(records),elapsed_s=round(time.time()-t0,1),overall=agg(records),
                 shield=[dict(key=r['key'],rms=r['raw_rms_rel'],sqnr=r['h_sqnr_db'],maxd=round(r['max_abs_delta'],4),kept_dc=r['kept_dc']) for r in records if r['mode']=='res'],
                 donor=[dict(key=r['key'],rms=r['raw_rms_rel'],sqnr=r['h_sqnr_db'],maxd=round(r['max_abs_delta'],4),kept_dc=r['kept_dc']) for r in records if r['mode']=='4d'],
                 records=records)
    json.dump(summary,open('../exp_opt57/results/summary.json','w'),indent=2)
    print('DONE',len(records),round(time.time()-t0,1),'s payload',summary['payload_bpw'],'eff',summary['effective_bpw_with_scales'],flush=True)
    print('SHIELD',summary['shield']); print('DONOR',summary['donor'])

if __name__=='__main__': main()
