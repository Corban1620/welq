import sys,os,json,torch,time
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed79 import iter0_initB, bcd_v79, q_e8_fast
from sphere79 import LeaderCoder, dp_tables79, sigma3, _po_qo
KEY='model.layers.1.mlp.gate_proj'
Hc,He=load_grams(KEY); Whf=get_w(SRC,KEY).float(); M,N=Whf.shape; nb=N//8
C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
su_eff=(ctx['su']*crms*0.98506*1.05).half().float()
U=ctx['W_rot']/su_eff[:,None]
H_it=ctx['H_rot']+0.05*ctx['dmean']*ctx['M_rms']
V,kc,ovf,sec=iter0_initB(U,H_it,4,16)
Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('iter0',sq_metrics(Whf,Wd,He),flush=True)
V2,kc2,hist,trig,bsec=bcd_v79(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,16,gammas=(0.60,0.30,0.15,0.08),P=4,local_last=True)
Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('BCD pre-repair evl',sq_metrics(Whf,Wd,He),'sec',bsec,flush=True)
H_reg=ctx['H_rot']+0.08*ctx['dmean']*ctx['M_rms']
print('K16 BCD done')
