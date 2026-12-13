"""Two-sided random-signed Hadamard incoherence (exp51 Stage 1).

Forward: sign flips on both axes -> per-axis RMS scales -> Hadamard both axes.
Hessian conjugated by Qsign = Had_in diag(din) Had_in (input axis) so the
LDLQ loop sees the consistently rotated covariance.  Everything else
(exp38 8-D codebook, fb=1, alpha=0, refit) unchanged.
"""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
from cslq import quantize as CQ
from cslq import e8p
from convert_welq_adaptive import block_rms
from welq4_engine import refit_gpu
from safetensors import safe_open
DEV='cuda:0'

def signs(n,seed=42):
    g=torch.Generator(device='cpu').manual_seed(seed)
    return (torch.randint(0,2,(n,),generator=g)*2-1).float().to(DEV)

@torch.no_grad()
def regularize_sign(Wf):
    x=Wf.float(); k,n=x.shape
    din=signs(k); dout=signs(n)
    x=x*dout[None,:]
    sv=(block_rms(x,0)/block_rms(x,0).mean()).clamp_min(1e-6)
    x=x/sv
    x=CQ.preapply_had(x,1)
    x=x*din[:,None]
    su=block_rms(x,1).clamp_min(1e-6)
    x=x/su
    x=CQ.preapply_had(x,0)
    g=e8p.e8p_g_scale(x,1.018)
    return (x/g).contiguous(), su, sv, din, dout

@torch.no_grad()
def quantize_sign(Wt,H,C):
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv,din,dout=regularize_sign(Wf)
    Hs=CQ.rotate_hessian(Hf,su)
    # conjugate input axis by Qsign = Had0 diag(din) Had0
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
        qq=S8.encode8(rows,C,srch)
        q[i0*16:(i0+1)*16]=qq
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),
                rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4))

def main():
    from methods import harness as B3
    C=S8.prepare_codebook(DEV); cap=S8.capture_activations(DEV)
    SRC=S8.Base if hasattr(S8,'Base') else None
    from pathlib import Path
    SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    jobs=[('L0_q','model.layers.0.self_attn.q_proj',B3.load_case('L0').H),
          ('L10_q','model.layers.10.self_attn.q_proj',B3.load_case('L10').H)]
    for l in (1,2,3):
        k=f'model.layers.{l}.mlp.gate_proj'; X=cap[k]; H=(X.T@X)/X.shape[0]; jobs.append((f'L{l}_gate',k,(H+H.T)/2))
    out={}
    for tag,key,H in jobs:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Wt=f.get_tensor(key+'.weight').float().T.contiguous()
        res={}
        for name,fn in [('control',lambda: S8.quantize_engine(Wt,H,C,dev=DEV)),
                        ('incoh',lambda: quantize_sign(Wt,H,C))]:
            t=time.time(); Wq=fn(); res[name]={**metrics(Wt,Wq,H),'sec':round(time.time()-t,1)}
            print(tag,name,res[name],flush=True)
        out[tag]=res
    json.dump(out,open('../exp_opt51/results/stage1.json','w'),indent=2)

if __name__=='__main__': main()
