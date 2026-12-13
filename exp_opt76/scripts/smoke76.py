import sys,os,json,torch,time
sys.path[:0]=['../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from packed76 import had_in_apply, had4096, build_ctx76, decode_U76, decode_idx76, bcd_v76
from packed75 import iter0_ldlq
from fastbcd66 import build_balanced_ivf
# butterfly check
v=torch.randn(4,4096,device=DEV)
a=had_in_apply(v,1,4096); b=v@had4096()
print('butterfly dim1 maxd',float((a-b).abs().max()))
x=torch.randn(4096,8,device=DEV)
a=had_in_apply(x,0,4096); b=had4096()@x
print('butterfly dim0 maxd',float((a-b).abs().max()))
KEY='model.layers.1.self_attn.q_proj'
grams=torch.load('../exp_opt74/work/grams74.pt',weights_only=False); Hc=grams[KEY]['Hcal']; He=grams[KEY]['Heval']
C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
Whf=get_w(SRC,KEY).float()
for blk,sink,dc in [(4096,True,('a25',15.0)),(128,True,('a15',8.0))]:
    ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode=dc)
    chk=decode_U76(ctx['W_rot'],torch.ones_like(ctx['su']),ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],blk)
    print(f'blk{blk} sink{sink} dc{dc}: roundtrip(su=1) maxd',float((chk-Whf.to(DEV)).abs().max()),'build_s',ctx['build_sec'],'sv range',float(ctx['sv'].min()),float(ctx['sv'].max()),flush=True)
    H_it=ctx['H_rot']+0.25*ctx['dmean']*ctx['M_rms']
    t0=time.time(); idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch)
    Wd=decode_idx76(idx,Cf,ctx['su'],ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
    print(' iter0 damp.25 evl',sq_metrics(Whf,Wd,He),'sec',round(time.time()-t0,1),flush=True)
    idx1,hist,trig,sec=bcd_v76(ctx['U_star'],ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],C,ivf,idx,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk,gammas=(0.60,0.30,0.15,0.08),P=4)
    Wd=decode_idx76(idx1,Cf,ctx['su'],ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
    print(' BCD-S1 evl',sq_metrics(Whf,Wd,He),'sec',sec,'trig',trig)
    for h in hist: print('  ',h)
