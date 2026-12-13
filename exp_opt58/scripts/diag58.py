import sys,json,math,time,torch
sys.path[:0]=['../exp_opt58/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')

def metrics(Wt,Wq,H):
    E=(Wq-Wt).float()
    hp=CQ.h_weighted_error(E,H)/max(CQ.h_weighted_error(Wt.float(),H),1e-12)
    diag=H.float().diagonal()
    colc=(E**2).sum(1)*diag.to(E.device)
    srt,_=torch.sort(colc,descending=True)
    share=float(srt[:max(1,len(colc)//100)].sum()/colc.sum()*100)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/Wt.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),top1pct_col_pct=round(share,2))

def quantize_cap(Wt,H,C,alpha,M):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0)
    med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**alpha).clamp(max=M)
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
    keys=['model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    out={}
    for key in keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Wt=f.get_tensor(key+'.weight').float().T.contiguous()
        X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        rec={}
        for alpha in (0.35,0.45,0.50):
            for M in (8.0,15.0,25.0):
                Wq=quantize_cap(Wt,H,C,alpha,M); rec[f'a{alpha}_M{M}']=metrics(Wt,Wq,H)
        out[key]=rec
        print(key,{k:(v['sqnr'],v['rms'],v['maxd'],v['top1pct_col_pct']) for k,v in rec.items()},flush=True)
    json.dump(out,open('../exp_opt58/results/diag58.json','w'),indent=2)

if __name__=='__main__': main()
