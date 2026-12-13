import sys,json,math,time,torch
sys.path[:0]=['../exp_opt54/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))

def quantize_floored(Wt,H,C,alpha=0.25):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0)
    med=diag.median().clamp_min(1e-12)
    Dc=(diag/med).clamp_min(1.0)**alpha
    Ws=Wt.float().to(DEV)*Dc[:,None]
    Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=I.quantize_sign(Ws.cpu(),Hs.cpu(),C)
    return (Wqs.float().to(DEV)/Dc[:,None]).cpu(), float(Dc.min()), float(Dc.max())

def main():
    C=S8.prepare_codebook(DEV); cap=S8.capture_activations(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    out={}
    for layer in (1,2,3):
        for kind in ('gate_proj','down_proj'):
            key=f'model.layers.{layer}.mlp.{kind}'
            with safe_open(str(shard[key+'.weight']),framework='pt') as f:
                Wt=f.get_tensor(key+'.weight').float().T.contiguous()
            X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
            Wq,dmin,dmax=quantize_floored(Wt,H,C)
            m=metrics(Wt,Wq,H); m.update(Dmin=dmin,Dmax=round(dmax,3))
            out[key]=m; print(key,m,flush=True)
    json.dump(out,open('../exp_opt54/results/sanity.json','w'),indent=2)

if __name__=='__main__': main()
