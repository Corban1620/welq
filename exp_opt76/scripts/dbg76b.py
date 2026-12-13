import sys,os,json,torch
sys.path[:0]=['../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from packed76 import build_ctx76, decode_idx76
from packed75 import iter0_ldlq
KEY='model.layers.1.self_attn.q_proj'
grams=torch.load('../exp_opt74/work/grams74.pt',weights_only=False); Hc=grams[KEY]['Hcal']; He=grams[KEY]['Heval']
C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C)
Whf=get_w(SRC,KEY).float()
for blk,sink,dc in [(128,False,'off'),(128,True,'off'),(128,False,('a25',15.0)),(4096,False,'off')]:
    ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode=dc)
    U=ctx['U_star']
    rr=U.square().mean(1).sqrt()
    print(f'blk{blk} sink{sink} dc{dc}: Urms {float(U.square().mean().sqrt()):.4f} rowrms[min/med/max] {float(rr.min()):.3f}/{float(rr.median()):.3f}/{float(rr.max()):.3f} su[min/med/max] {float(ctx["su"].min()):.4f}/{float(ctx["su"].median()):.4f}/{float(ctx["su"].max()):.4f} sv[min/max] {float(ctx["sv"].min()):.3f}/{float(ctx["sv"].max()):.3f}',flush=True)
    H_it=ctx['H_rot']+0.25*ctx['dmean']*ctx['M_rms']
    idx,Q=iter0_ldlq(U,H_it,C,srch)
    rel=float(((Q-U)**2).mean().sqrt()/U.square().mean().sqrt())
    Wd=decode_idx76(idx,Cf,ctx['su'],ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
    print(f'   Qerr rel {rel:.4f} evl {sq_metrics(Whf,Wd,He)}',flush=True)
