import sys,os,json,torch,time
sys.path[:0]=['../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, SRC, DEV
from packed74 import iter0_packed, _derived, HB
from cslq import quantize as CQ
from fastbcd66 import build_balanced_ivf
import packed74 as P74
KEY='model.layers.1.self_attn.k_proj'
def main():
    grams=torch.load('../exp_opt74/work/grams74.pt',weights_only=False); Hc=grams[KEY]['Hcal']
    C=S8.prepare_codebook(DEV); Cf=C.float(); ivf=build_balanced_ivf(C,1024,72)
    cent,hn2,Cidx,Cvecs,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Nbr']
    Whf=get_w(SRC,KEY).float(); Wt=Whf.T.contiguous()
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    W0,pk0,info=iter0_packed(Wt,Hc,C,base.get(KEY,9e9))
    k,n=Wt.shape; nb=n//8
    HG=Hc.float().to(DEV)
    A_r,s_c,C_tgt,hdiag,Mc=P74._derived(Wt,Hc,pk0['su2'],pk0['sv2'],pk0['Dc'],pk0['din'],pk0['dout'])
    Ht=(A_r[:,None]*HG)*A_r[None,:]
    nrB=k//128
    HencB=torch.stack([HB@Ht[b*128:(b+1)*128,b*128:(b+1)*128]@HB for b in range(nrB)])  # [nrB,128,128]
    del Ht
    def phi(D):
        y=CQ.preapply_had(D,0); y=CQ.preapply_had(y,1); return A_r[:,None]*y*s_c[None,:]
    def phi_adj(Y):
        y=Y*(A_r[:,None]*s_c[None,:]); y=CQ.preapply_had(y,1); return CQ.preapply_had(y,0)
    idx0=pk0['idx'].to(DEV).long()
    Wnorm=float(Wt.square().mean().sqrt()); crms=float(Cf.square().mean().sqrt())
    def rmsJ(idx):
        D=Cf[idx.reshape(-1)].reshape(k,n)-C_tgt; E=phi(D)
        return float(((E)**2).mean().sqrt()/Wnorm), float((E*(HG@E)).sum())
    r0,J0=rmsJ(idx0); print('start rms',round(r0,4),'J',J0)
    for mode in ['ivf_pen','local_pen','local_nopen']:
        idx=idx0.clone(); C_work=Cf[idx.reshape(-1)].reshape(k,n).clone()
        E=phi(C_work-C_tgt); G=2.0*phi_adj(HG@E); del E
        lam=0.8*float(hdiag.mean()); hrr_d=hdiag+lam
        tot=0; t0=time.time()
        for jj in range(nb):
            sl=slice(jj*8,jj*8+8); g_b=G[:,sl].clone(); cur=C_work[:,sl].clone()
            Mj=Mc[jj]; mdiag=Mj.diagonal(dim1=-2,dim2=-1).clamp_min(1e-30)
            q_all=((Cf@Mj)*Cf).sum(-1); Mcur=cur@Mj.T
            a_vec=g_b-2.0*hrr_d[:,None]*Mcur
            if mode.startswith('local'):
                cand_idx=Nbr[idx[:,jj]][:,:32]; cand_vecs=Cf[cand_idx]
            else:
                tgt=cur-g_b/(2.0*hrr_d[:,None]*mdiag[None,:])
                tn=(tgt.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                sc=torch.mm((tgt/tn[:,None]).half(),cent.T)-hn2[None,:]
                u=sc.topk(3,dim=1).indices; cand_idx=Cidx[u].reshape(k,-1); cand_vecs=Cf[cand_idx]
            dot=torch.bmm(cand_vecs,a_vec.unsqueeze(-1)).squeeze(-1)
            scores=hrr_d[:,None]*q_all[cand_idx]+dot
            kb=scores.argmin(1); best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1); best_vec=Cf[best_idx]
            dvec=best_vec-cur; quad=((dvec@Mj)*dvec).sum(-1)
            dJ=hdiag*quad+(dvec*g_b).sum(-1)
            if mode.endswith('pen'):
                sq=quad.clamp_min(0).sqrt().view(nrB,128)
                pen=(HencB.abs()@sq.unsqueeze(-1)).squeeze(-1).view(k)-hdiag*sq.reshape(k)
                # pen_r = sum_{r' != r} |Henc[r,r']| sqrt(quad_r')  (cross bound / sqrt(quad_r) factor below)
                dJ=dJ+sq.reshape(k)*pen
            acc=dJ<0; tot+=int(acc.sum())
            if acc.any():
                idx[:,jj]=torch.where(acc,best_idx,idx[:,jj]); C_work[:,sl]=torch.where(acc.view(-1,1),best_vec,cur)
                dacc=torch.where(acc.view(-1,1),dvec,torch.zeros_like(dvec))
                D0=CQ.preapply_had(dacc,0); rel=(jj%16)*8; b0=jj*8-rel
                U=D0@HB[:,rel:rel+8].T.contiguous(); U=U*(A_r[:,None]*s_c[b0:b0+128][None,:])
                HU=HG@U; del U
                Yc=HU*(A_r[:,None]*s_c[b0:b0+128][None,:]); del HU
                Yh=Yc@HB.T.contiguous(); del Yc
                G[:,b0:b0+128]+=2.0*CQ.preapply_had(Yh,0)
        r1,J1=rmsJ(idx)
        print(f'{mode}: acc {tot} rms {r0:.4f}->{r1:.4f} J {J0:.4e}->{J1:.4e} sec {time.time()-t0:.1f}',flush=True)
if __name__=='__main__': main()
