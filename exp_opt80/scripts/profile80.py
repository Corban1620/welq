import sys,os,json,torch,time
sys.path[:0]=['../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed80 import iter0_initB80, bcd_v80
from sphere80 import build_k17sub
sub=build_k17sub()
C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
out={}
for KEY in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
    Hc,He=load_grams(KEY); Whf=get_w(SRC,KEY).float(); M,N=Whf.shape
    ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
    h_scale=float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
    su_eff=(ctx['su']*crms*0.9984*0.9906).half().float()
    U=ctx['W_rot']/su_eff[:,None]
    H_it=ctx['H_rot']+0.25*h_scale*ctx['M_rms']
    V,kc,ovf,esec=iter0_initB80(U,H_it,4,sub['ALLOWED_GPU'])
    Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
    print(KEY,'iter0 evl',sq_metrics(Whf,Wd,He),'sec',esec,'ovf',round(ovf,3),'h_scale',h_scale,flush=True)
    V2,kc2,hist,trig,bsec,prof=bcd_v80(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],h_scale,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,sub['ALLOWED_GPU'],gammas=(0.60,0.30,0.15,0.08),P=4,local_last=True,profile=True)
    Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
    print(KEY,'BCD evl',sq_metrics(Whf,Wd,He),'sec',bsec,'prof_ms', {k:round(v,1) for k,v in prof.items()},'trig',trig,flush=True)
    out[KEY]=dict(prof_ms=prof,bcd_sec=bsec,evl=sq_metrics(Whf,Wd,He))
json.dump(out,open('../exp_opt80/results/profile80.json','w'),indent=2)
print('PROFILE80 DONE')
