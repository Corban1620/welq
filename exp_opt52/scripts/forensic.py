import os,sys,json,math,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt52/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, incoh as I, profile_exl3 as P41
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
C=S8.prepare_codebook(DEV)
print('codebook max norm',round(float(C.float().norm(dim=1).max()),3),'max abs coord',round(float(C.float().abs().max()),3),flush=True)
cap=S8.capture_activations(DEV)
shard={}
for p in sorted(SRC.glob('model-*.safetensors')):
    with safe_open(str(p),framework='pt') as f:
        for k in f.keys(): shard[k]=p
out={}
with safe_open(str(EXL3),framework='pt') as fx:
    for layer in (1,2,3):
        key=f'model.layers.{layer}.mlp.gate_proj'
        with safe_open(str(shard[key+'.weight']),framework='pt') as f:
            Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        # exp51 reconstruction (engine orientation -> HF)
        W51e=I.quantize_sign(Wt,H,C); W51=W51e.T.contiguous()
        Wex=P41.dequant(fx,key).T.contiguous().float()   # (out,in) HF
        E=(W51-Whf); Eex=(Wex-Whf)
        # regularized-domain vectors for worst coords (exp51 forward)
        Wf=Wt.float().to(DEV)
        Xr,su,sv,din,dout=I.regularize_sign(Wf)
        diag=H.diagonal().float()
        order=torch.argsort(diag)
        rank=torch.empty_like(order); rank[order]=torch.arange(len(diag))
        flat=E.reshape(-1); topv,topi=torch.topk(flat.abs(),10)
        rows=[]
        for v,idx in zip(topv.tolist(),topi.tolist()):
            r,c=divmod(int(idx),E.shape[1])
            g=r//8; vec=Xr[c,g*8:(g+1)*8].float()
            rows.append(dict(r=r,c=c,W_orig=float(Whf[r,c]),W_exp51=float(W51[r,c]),abs_delta=round(float(E[r,c].abs()),4),
                             W_exl3=float(Wex[r,c]),abs_delta_exl3=round(float(Eex[r,c].abs()),4),
                             Hdiag=float(diag[c]),Hdiag_pct=round(float(rank[c])/len(diag)*100,1),
                             reg_vec_norm=round(float(vec.norm()),3),reg_vec_maxabs=round(float(vec.abs().max()),3),
                             reg_val=float(Xr[c,r]),su_c=float(su[c]),sv_r=float(sv[0,r]) if sv.dim()>1 else float(sv[r]),
                             su_x_sv=round(float(su[c])*(float(sv[0,r]) if sv.dim()>1 else float(sv[r])),4)))
        # concentration (diagonal attribution)
        contrib=(E.float()**2)*diag[None,:]
        tot=float(contrib.sum()); srt,_=torch.sort(contrib.reshape(-1),descending=True)
        n=E.numel()
        conc=dict(top01=round(float(srt[:n//1000].sum()/tot*100),2),top1=round(float(srt[:n//100].sum()/tot*100),2))
        # exact per-row weighted energy share of worst rows
        Eeng=(W51e-Wt).float().to(DEV); Hg=H.float().to(DEV)
        rowe=(Eeng*(Hg@Eeng)).sum(0)
        tot_exact=float(rowe.sum()); srt_r,_=torch.sort(rowe,descending=True)
        conc['rows_top10_exact_pct']=round(float(srt_r[:10].sum()/tot_exact*100),2)
        out[key]=dict(top10=rows,concentration=conc,
                      rms_exp51=round(float(E.square().mean().sqrt()/Whf.square().mean().sqrt()),4),
                      rms_exl3=round(float(Eex.square().mean().sqrt()/Whf.square().mean().sqrt()),4))
        print(f"\n== L{layer} gate == conc {conc}")
        for r_ in rows: print(r_)
json.dump(out,open('../exp_opt52/results/forensic.json','w'),indent=2)
