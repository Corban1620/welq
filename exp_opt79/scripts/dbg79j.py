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
V,kc,ovf,sec=iter0_initB(U,H_it,4,17)
Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('iter0',sq_metrics(Whf,Wd,He),flush=True)
V2,kc2,hist,trig,bsec=bcd_v79(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,17,gammas=(0.60,0.30,0.15,0.08),P=4,local_last=True)
Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('BCD pre-repair evl',sq_metrics(Whf,Wd,He),'sec',bsec,flush=True)
H_reg=ctx['H_rot']+0.08*ctx['dmean']*ctx['M_rms']
# repair (copied from diag79)
coder=LeaderCoder(17)
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts); po,qo=_po_qo(tab); C2=tab['C2']; cum4=tab['cum4']
Vp=V2.clone()
ks_np,rw_np=coder.encode(Vp.reshape(-1,8).cpu().numpy())
ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
def exact_rank(kk,rr):
    s01=int(kk[0]+kk[1]); s23=int(kk[2]+kk[3]); K=int(kk.sum())
    if K>17: return 1<<64
    i01=int(po[kk[0],s01])+int(rr[0])*int(tab['C1'][kk[1]])+int(rr[1])
    i23=int(po[kk[2],s23])+int(rr[2])*int(tab['C1'][kk[3]])+int(rr[3])
    return cum4[K]+int(qo[s01,K])+i01*int(C2[s23])+i23
Ksum=ks.reshape(M,-1,4).sum(-1)
idx17=np.argwhere(Ksum==17)
over=[(int(mi),int(gi)) for (mi,gi) in idx17 if exact_rank(ks[mi,gi*4:(gi+1)*4],rw[mi,gi*4:(gi+1)*4])>=(1<<64)]
print('K17 groups',len(idx17),'over',len(over),'frac of all',len(over)/(M*(nb//4)),flush=True)
alphas=[0.99,0.97,0.94,0.90,0.85,0.80,0.70]; O=len(over)
Vb=torch.stack([Vp[int(mi),int(gi)*32:int(gi)*32+32] for mi,gi in over]).reshape(O,4,8)
candV=torch.stack([q_e8_fast(Vb*a) for a in alphas])
cand_k=[]; cand_r=[]
for ai in range(len(alphas)):
    kk_c,rr_c=coder.encode(candV[ai].reshape(-1,8).cpu().numpy())
    cand_k.append(kk_c.reshape(O,4)); cand_r.append(rr_c.reshape(O,4))
cand_k=np.stack(cand_k); cand_r=np.stack(cand_r)
Hbb_all=torch.stack([H_reg[(gi*4+b)*8:(gi*4+b+1)*8,(gi*4+b)*8:(gi*4+b+1)*8] for (mi,gi) in over for b in range(4)]).reshape(O,4,8,8)
diff=(candV-Vb.unsqueeze(0))  # [A,O,4,8]
A_ = diff.shape[0]
df=diff.permute(1,2,0,3).reshape(-1,8)
Hb=Hbb_all.reshape(-1,8,8).repeat_interleave(A_,dim=0)
dist=((df*torch.bmm(df.unsqueeze(1),Hb).squeeze(1)).sum(1)).reshape(O,4,A_).permute(2,0,1).cpu().numpy()
Vp_blocks=Vp.reshape(-1,8).clone()
nfit=0; nfb=0; tot_d=0.0
for oi,(mi,gi) in enumerate(over):
    kk0=ks[mi,gi*4:(gi+1)*4].copy(); rr0=rw[mi,gi*4:(gi+1)*4].copy()
    best=None
    for b in range(4):
        for ai in range(len(alphas)):
            kk1=kk0.copy(); rr1=rr0.copy()
            kk1[b]=cand_k[ai,oi,b]; rr1[b]=cand_r[ai,oi,b]
            if exact_rank(kk1,rr1)<(1<<64):
                d=float(dist[ai,oi,b])
                if best is None or d<best[0]: best=(d,ai,b)
    if best is None:
        nfb+=1
        for b in range(4): Vp_blocks[(mi*(nb//4)+gi)*4+b]=candV[len(alphas)-1,oi,b]
    else:
        nfit+=1; tot_d+=best[0]; _d,ai,b=best
        Vp_blocks[(mi*(nb//4)+gi)*4+b]=candV[ai,oi,b]
print('fit',nfit,'fallback',nfb,'mean chosen dist',tot_d/max(nfit,1))
Vp2=Vp_blocks.reshape(M,N)
Wd=decode_U76(Vp2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
print('post-repair evl',sq_metrics(Whf,Wd,He))
