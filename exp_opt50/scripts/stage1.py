import sys,json,math,time,torch
sys.path[:0]=['../exp_opt50/scripts','../exp_opt49/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import ghbcd as G, sanitize8 as S8, jtbq as J
from methods import harness as B3
from cslq import quantize as CQ
from safetensors import safe_open
DEV='cuda:0'; SRC=S8.SRC if hasattr(S8,'SRC') else None
from pathlib import Path
SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
C=S8.prepare_codebook(DEV)
cap=S8.capture_activations(DEV)
shard={}
for p in sorted(SRC.glob('model-*.safetensors')):
    with safe_open(str(p),framework='pt') as f:
        for k in f.keys(): shard[k]=p

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),
                rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4))

jobs=[('L0_q','model.layers.0.self_attn.q_proj',B3.load_case('L0').H),
      ('L10_q','model.layers.10.self_attn.q_proj',B3.load_case('L10').H)]
for l in (1,2,3):
    k=f'model.layers.{l}.mlp.gate_proj'; X=cap[k]; H=(X.T@X)/X.shape[0]; jobs.append((f'L{l}_gate',k,(H+H.T)/2))
out={}
for tag,key,H in jobs:
    with safe_open(str(shard[key+'.weight']),framework='pt') as f:
        Wt=f.get_tensor(key+'.weight').float().T.contiguous()
    res={}
    for name,fn in [('jtbq',lambda: J.quantize_jtbq(Wt,H,C,sweeps=4)),
                    ('ldlq',lambda: S8.quantize_engine(Wt,H,C,dev=DEV)),
                    ('ghbcd4',lambda: G.quantize_ghbcd(Wt,H,C,sweeps=4,order='alt',log=[])),
                    ('ghbcd8',lambda: G.quantize_ghbcd(Wt,H,C,sweeps=8,order='alt',log=[]))]:
        t=time.time(); Wq=fn(); res[name]={**metrics(Wt,Wq,H),'sec':round(time.time()-t,1)}
        print(tag,name,res[name],flush=True)
    out[tag]=res
json.dump(out,open('../exp_opt50/results/stage1.json','w'),indent=2)
