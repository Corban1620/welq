import sys,os,json,torch,time
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed79 import q_e8_fast, iter0_initA, iter0_initB, bcd_v79
from e8lib77 import q_e8 as q_ref
x=torch.randn(100000,8,device=DEV)*2
print('q_fast vs ref maxd',float((q_e8_fast(x)-q_ref(x)).abs().max()))
KEY='model.layers.1.self_attn.q_proj'
Hc,He=load_grams(KEY); Whf=get_w(SRC,KEY).float(); M,N=Whf.shape
C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
su_eff=(ctx['su']*crms*0.98506).half().float()
U=ctx['W_rot']/su_eff[:,None]
H_it=ctx['H_rot']+0.5*ctx['dmean']*ctx['M_rms']
for name,fn in [('A1',lambda: iter0_initA(U,H_it,4,17,1)),('A2',lambda: iter0_initA(U,H_it,4,17,2)),('B',lambda: iter0_initB(U,H_it,4,17))]:
    V,kc,ovf,sec=fn()
    Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
    print(name,'iter0 evl',sq_metrics(Whf,Wd,He),'overflow',round(ovf,3),'sec',sec,'kmax',int(kc.reshape(M,-1,4).sum(-1).max()),flush=True)
    if name=='A1': V0,kc0=V,kc
V2,kc2,hist,trig,bsec=bcd_v79(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],V0,kc0,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,17,gammas=(0.50,0.20,0.08),P=3,local_last=False)
Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('BCD P3 evl',sq_metrics(Whf,Wd,He),'sec',bsec,'trig',trig)
for h in hist: print(' ',{k:h[k] for k in ('pass_','gamma','acc_frac','mono_ok','rms_after','accepted') if k in h})
V3,kc3,hist3,trig3,bsec3=bcd_v79(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],V0,kc0,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,17,gammas=(0.60,0.30,0.15,0.08),P=4,local_last=True)
Wd=decode_U76(V3,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('BCD P4 evl',sq_metrics(Whf,Wd,He),'sec',bsec3,'trig',trig3)
for h in hist3: print(' ',{k:h[k] for k in ('pass_','gamma','acc_frac','mono_ok','rms_after','accepted') if k in h})
