import sys,os,json,torch,time
sys.path[:0]=['../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed78 import iter0_cs_ldlq, bcd_v78
KEY='model.layers.1.self_attn.q_proj'
Hc,He=load_grams(KEY)
C=S8.prepare_codebook(DEV); Cf=C.float()
Whf=get_w(SRC,KEY).float(); M,N=Whf.shape
ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
print('ctx build',ctx['build_sec'],'su med',float(ctx['su'].median()))
for G,Kmax,prod in [(4,16,1.0134),(8,32,0.9959)]:
    su_eff=(ctx['su']*float(Cf.square().mean().sqrt())*prod).half().float()
    U=ctx['W_rot']/su_eff[:,None]
    H_it=ctx['H_rot']+0.25*ctx['dmean']*ctx['M_rms']
    V,kc,ovf,sec=iter0_cs_ldlq(U,H_it,G,Kmax)
    Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
    print(f'G{G} iter0 evl',sq_metrics(Whf,Wd,He),'overflow',round(ovf,4),'sec',sec,'kmax check',int(kc.reshape(M,-1,G).sum(-1).max()),'kmax1',int(kc.max()),flush=True)
    V2,kc2,hist,trig,bsec=bcd_v78(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],None,None,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,G,Kmax,gammas=(0.60,0.30,0.15,0.08),P=4)
    Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
    print(f' G{G} BCD evl',sq_metrics(Whf,Wd,He),'sec',bsec,'trig',trig)
    for h in hist: print('  ',{k:h[k] for k in ('pass_','gamma','acc_frac','mono_ok','rms_after','accepted') if k in h})
