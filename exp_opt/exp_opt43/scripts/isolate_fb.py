import sys,json,math,torch
sys.path[:0]=['../exp_opt43/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import isolate_refit as IR
import sanitize8 as S8
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from safetensors import safe_open
DEV='cuda:0'
cap=S8.capture_activations(DEV); C=S8.prepare_codebook(DEV)
shard={}
for p in sorted(IR.SRC.glob('model-*.safetensors')):
    with safe_open(str(p),framework='pt') as f:
        for k in f.keys(): shard[k]=p

def quant_pre(Wt,H,fb,useH=True):
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV) if useH else torch.eye(Wt.shape[0],device=DEV)
    Hf=(Hf+Hf.T)/2
    x,su,sv=regularize_gpu(Wf)
    Hs=CQ.rotate_hessian(Hf,su); Hs=(Hs+Hs.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None
    for mult in (0.025,0.1,0.5):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); break
        except Exception: pass
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,n=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if fb and i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+fb*(L[(i0+1)*16:,i0*16:(i0+1)*16].T@err)
        q[i0*16:(i0+1)*16]=S8.encode8(rows,C,srch)
    xq=CQ.preapply_had(CQ.preapply_had(q,0),1)*su*sv.to(DEV)
    return xq.cpu()

for key in [f'model.layers.{l}.mlp.gate_proj' for l in (1,2,3)]:
    with safe_open(str(shard[key+'.weight']),framework='pt') as f:
        Wt=f.get_tensor(key+'.weight').float().T.contiguous()
    X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
    for name,fb,useH in [('fb1_H',1.0,True),('fb0_H',0.0,True),('fb0_I',0.0,False),('fb1_I',1.0,False)]:
        Wq=quant_pre(Wt,H,fb,useH)
        print(key.split('.')[2],name,IR.score(Wt,Wq,H),flush=True)
