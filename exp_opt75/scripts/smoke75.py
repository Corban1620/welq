import sys,os,json,torch,time
sys.path[:0]=['../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from packed75 import signs, to_rot, decode_U, decode_idx, rot_hessian, mrms_matrix, iter0_ldlq, bcd_v75
from fastbcd66 import build_balanced_ivf
KEY='model.layers.1.self_attn.q_proj'
grams=torch.load('../exp_opt74/work/grams74.pt',weights_only=False); Hc=grams[KEY]['Hcal']; He=grams[KEY]['Heval']
C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
Whf=get_w(SRC,KEY).float(); M,N=Whf.shape; din=signs(N); dout=signs(M)
Hf=Hc.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
W_rot=to_rot(Whf,Dc,din,dout)
chk=decode_U(W_rot,torch.ones(M,device=DEV),Dc,din,dout)
print('roundtrip maxd',float((chk-Whf.to(DEV)).abs().max()),flush=True)
crms=float(Cf.square().mean().sqrt())
su=(W_rot.square().mean(1).sqrt()/crms).half().float()
U_star=W_rot/su[:,None]
H_rot=rot_hessian(Hc,Dc,din); M_rms=mrms_matrix(Dc); dmean=float(Hc.float().diagonal().mean())
print('su stats',su.min().item(),su.mean().item(),su.max().item(),'Dcmax',float(Dc.max()),'dmean',dmean,flush=True)
for damp in [0.005,0.02,0.05,0.10]:
    t0=time.time()
    H_it=H_rot+damp*dmean*M_rms
    idx,Q=iter0_ldlq(U_star,H_it,C,srch)
    Wd=decode_idx(idx,Cf,su,Dc,din,dout).cpu()
    print(f'damp {damp}: evl {sq_metrics(Whf,Wd,He)} cal {sq_metrics(Whf,Wd,Hc)} sec {time.time()-t0:.1f}',flush=True)
    if damp==0.02: idx_keep=idx; Q_keep=Q
t0=time.time()
idx1,su1,hist,trig,sec=bcd_v75(U_star,W_rot,H_rot,M_rms,dmean,C,ivf,idx_keep,su,Dc,din,dout,Whf,gammas=(0.40,0.20,0.10,0.05),P=4)
Wd=decode_idx(idx1,Cf,su1,Dc,din,dout).cpu()
print('BCD-A evl',sq_metrics(Whf,Wd,He),'cal',sq_metrics(Whf,Wd,Hc),'sec',sec,'trig',trig,flush=True)
for h in hist: print(h)
