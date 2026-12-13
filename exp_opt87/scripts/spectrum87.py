"""exp87 Part A1: eff_rank/top1_share spectrum map for attn_in (cal256 allv) + mlp_in (fresh capture)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import DEV
from pathlib import Path
RES=Path('../exp_opt87/results')
def main():
    t00=time.time(); RES.mkdir(parents=True,exist_ok=True)
    attn=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    mlp=torch.load('../exp_opt87/work/grams87_cal256_mlp.pt',weights_only=False)
    lf=open(RES/'spectrum87.jsonl','a')
    done={(json.loads(l)['kind'],json.loads(l)['layer']) for l in open(RES/'spectrum87.jsonl')} if (RES/'spectrum87.jsonl').exists() else set()
    for kind,src,keyfn in [('attn_in',attn,lambda L:f'model.layers.{L}.self_attn.v_proj'),
                           ('mlp_in',mlp,lambda L:f'model.layers.{L}.mlp.gate_proj')]:
        for L in range(36):
            if (kind,L) in done: continue
            H=src[keyfn(L)].float().to(DEV)
            tr=float(H.diagonal().sum()); tr2=float((H@H).diagonal().sum())
            lam=torch.linalg.eigvalsh(H); lammax=float(lam[-1])
            d=H.diagonal()
            rec=dict(kind=kind,layer=L,eff_rank=round(tr*tr/max(tr2,1e-30),4),top1_share=round(lammax/max(tr,1e-30),6),
                     diag_max=float(d.max()),diag_median=float(d.median()),trace=tr,lam_max=lammax)
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            del H,lam; gc.collect(); torch.cuda.empty_cache()
        print(kind,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('SPECTRUM87 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
