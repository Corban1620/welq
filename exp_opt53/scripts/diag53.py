import sys,json,math,time,torch
sys.path[:0]=['../exp_opt53/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from methods import harness as B3
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),
                rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4))

def quantize_scaled(Wt,H,C,alpha):
    Hf=H.float().to(DEV)
    diag=Hf.diagonal().clamp_min(0)
    eps=1e-3*float(diag.mean())
    Dc=(diag+eps)**alpha                       # (in,)
    Ws=Wt.float().to(DEV)*Dc[:,None]
    Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=I.quantize_sign(Ws.cpu(),Hs.cpu(),C)
    return (Wqs.float().to(DEV)/Dc[:,None]).cpu()

def main():
    C=S8.prepare_codebook(DEV); cap=S8.capture_activations(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    jobs=[('L0_q','model.layers.0.self_attn.q_proj',B3.load_case('L0').H),
          ('L10_q','model.layers.10.self_attn.q_proj',B3.load_case('L10').H)]
    for l in (1,2,3):
        k=f'model.layers.{l}.mlp.gate_proj'; X=cap[k]; H=(X.T@X)/X.shape[0]; jobs.append((f'L{l}_gate',k,(H+H.T)/2))
    ctrl=json.load(open('../exp_opt51/results/stage1.json'))
    out={}
    for tag,key,H in jobs:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Wt=f.get_tensor(key+'.weight').float().T.contiguous()
        res={'control_exp51':ctrl[tag]['incoh']}
        for alpha in (0.5,0.35,0.25):
            t=time.time(); Wq=quantize_scaled(Wt,H,C,alpha); res[f'a{alpha}']={**metrics(Wt,Wq,H),'sec':round(time.time()-t,1)}
        out[tag]=res
        print(tag,{k:(v['sqnr'],v['rms'],v['maxd']) for k,v in res.items()},flush=True)
    json.dump(out,open('../exp_opt53/results/stage1.json','w'),indent=2)

if __name__=='__main__': main()
