"""Bounded Error Diffusion diagnostic: clip LDLQ carry, measure spikes."""
import sys,json,math,torch
sys.path[:0]=['../exp_opt44/scripts','../exp_opt43/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
import isolate_refit as IR
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu
from safetensors import safe_open
DEV='cuda:0'; SRC=IR.SRC

def quantize(Wt,H,C,clip=None,fb=1.0):
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv=regularize_gpu(Wf)
    Hs=CQ.rotate_hessian(Hf,su); Hs=(Hs+Hs.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None
    for mult in (0.025,0.1,0.5,2.0):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); break
        except Exception: pass
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,n=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            carry=fb*(L[(i0+1)*16:,i0*16:(i0+1)*16].T@err)
            if clip is not None: carry=torch.clamp(carry,min=-clip,max=clip)
            rows=rows+carry
        q[i0*16:(i0+1)*16]=S8.encode8(rows,C,srch)
    xq=CQ.preapply_had(CQ.preapply_had(q,0),1)*su*sv.to(DEV)
    Hd=Hf+eye*0.025*Hf.diag().mean()
    xq,_,_=refit_gpu(Wf,xq,Hd,su.view(kk,1),sv.view(1,n).to(DEV),damping=0.025)
    return xq.cpu()

def main():
    cap=S8.capture_activations(DEV); C=S8.prepare_codebook(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    out=[]
    for key in [f'model.layers.{l}.mlp.gate_proj' for l in (1,2,3)]+['model.layers.0.self_attn.q_proj','model.layers.1.mlp.down_proj']:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Wt=f.get_tensor(key+'.weight').float().T.contiguous()
        X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        rec=dict(key=key)
        for clip in [None,0.30,0.20,0.15,0.10]:
            Wq=quantize(Wt,H,C,clip=clip)
            rec[str(clip)]=IR.score(Wt,Wq,H)
        out.append(rec)
        print(key,{k:(v['rms'],v['sqnr'],v['maxd']) for k,v in rec.items() if isinstance(v,dict)},flush=True)
    import pathlib
    pathlib.Path('../exp_opt44/results/bed_diag.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__': main()
