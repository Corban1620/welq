"""exp90 fast Sphere8 pack/unpack/encode: vectorized, bit-identical to sphere79 reference loops."""
import sys,os
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import dp_tables79, sigma3, _multinomial
_POW16=np.array([16**j for j in range(8)],dtype=np.int64)
def _perm_rank_fast(absvals,vals,cnt0):
    N=absvals.shape[0]
    cnt=np.tile(cnt0,(N,1)).astype(np.int64)
    rank=np.zeros(N,dtype=np.int64)
    for pos in range(8):
        x=absvals[:,pos]
        for vi,u in enumerate(vals):
            sel=(x>u)&(cnt[:,vi]>0)
            if sel.any():
                c=cnt[sel].copy(); c[:,vi]-=1
                rank[sel]+=_multinomial(c)
        xi=np.searchsorted(vals,x)
        cnt[np.arange(N),xi]-=1
    return rank
def encode_fast(coder,V):
    b=np.round(np.abs(V)*2).astype(np.int64)
    n2=(V.astype(np.float64)**2).sum(1)
    ks=np.round(n2/2).astype(np.int64)
    leader_desc=np.sort(b,axis=1)[:,::-1]
    ranks_w=np.zeros(len(V),dtype=np.int64)
    void=leader_desc.astype(np.int8).view(np.void(8))
    uniq,inv=np.unique(void,return_inverse=True)
    for ui in range(len(uniq)):
        idxs=np.where(inv==ui)[0]
        k,li=coder.leader_index[uniq[ui].tobytes()]
        leader=coder.leaders[k][li]
        vals=np.unique(leader)
        cnt0=np.array([(leader==v).sum() for v in vals],dtype=np.int64)
        _codes=b[idxs]@_POW16
        _uc,_ufirst,_uinv=np.unique(_codes,return_index=True,return_inverse=True)
        perm=_perm_rank_fast(b[idxs][_ufirst],vals,cnt0)[_uinv]
        if (leader%2==0).all():
            nz=int((leader>0).sum()); sc=1<<nz
            sgn=(V[idxs]<0); sign_rank=np.zeros(len(idxs),dtype=np.int64)
            posmask=b[idxs]>0
            for j in range(8):
                sel=posmask[:,j]
                sign_rank=np.where(sel,sign_rank*2+sgn[:,j].astype(np.int64),sign_rank)
        else:
            sc=128
            mask=np.zeros(len(idxs),dtype=np.int64)
            for j in range(8):
                mask|=((V[idxs,j]<0).astype(np.int64)<<j)
            valid=coder._half_valid(leader)
            ranktab=np.full(256,-1,dtype=np.int64)
            for r_,m_ in enumerate(valid): ranktab[m_]=r_
            sign_rank=ranktab[mask]
            assert (sign_rank>=0).all(), 'half sign pattern invalid for leader'
        ranks_w[idxs]=coder.orbit_cum[k][li]+perm*sc+sign_rank
    return ks,ranks_w
class Tab90:
    def __init__(self):
        counts=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
        tab=dp_tables79(counts)
        self.C1=[int(x) for x in tab['C1']]; self.C2=[int(x) for x in tab['C2']]; self.C4=[int(x) for x in tab['C4']]
        self.cum8=[int(x) for x in tab['cum8']]
        C1=self.C1; C2=self.C2; C4=self.C4
        # PO[k0,s] = sum_{kk<k0} C1[kk]C1[s-kk]
        PO=[[0]*65 for _ in range(33)]
        for s in range(65):
            acc=0
            for k0 in range(33):
                PO[k0][s]=acc
                k1=s-k0
                if 0<=k1<len(C1): acc+=C1[k0]*C1[k1]
        self.PO=np.array(PO,dtype=object)
        def qtab(C,Lmax_s,Lmax_K):
            Q=[[0]*(Lmax_K+1) for _ in range(Lmax_s+2)]
            for K in range(Lmax_K+1):
                acc=0
                for s in range(Lmax_s+1):
                    Q[s][K]=acc
                    s2=K-s
                    if 0<=s2<len(C): acc+=C[s]*C[s2] if s<len(C) else 0
                Q[Lmax_s+1][K]=acc
            return np.array(Q,dtype=object)
        self.Q2=qtab(C2,64,128)
        self.Q4=qtab(C4,64,128)
        self.C1o=np.array(self.C1,dtype=object); self.C2o=np.array(self.C2,dtype=object); self.C4o=np.array(self.C4,dtype=object)
        self.cum8o=np.array(self.cum8,dtype=object)
        # bounds tables for unpack: B2[s,K]=Q2[s,K] (s=0..64), B4[s,K]=Q4[s,K]; pair bounds PB[kk,s]=PO[kk,s] with PB[33,s]=total
        PB=[[0]*65 for _ in range(34)]
        for s in range(65):
            acc=0
            for kk in range(33):
                PB[kk][s]=acc
                k1=s-kk
                if 0<=k1<len(C1): acc+=C1[kk]*C1[k1]
            PB[33][s]=acc
        self.PB=np.array(PB,dtype=object)
_TAB=None
def tab90():
    global _TAB
    if _TAB is None: _TAB=Tab90()
    return _TAB
def _pair_fast(T,k0,r0,k1,r1):
    s=k0+k1
    return s, T.PO[k0,s]+r0*T.C1o[k1]+r1
def _quad_fast(T,k4,r4):
    s01,i01=_pair_fast(T,k4[:,0],r4[:,0],k4[:,1],r4[:,1])
    s23,i23=_pair_fast(T,k4[:,2],r4[:,2],k4[:,3],r4[:,3])
    K=s01+s23
    return K, T.Q2[s01,K]+i01*T.C2o[s23]+i23
def pack8_fast(ranks_w,ks):
    T=tab90()
    ko=ks.astype(np.int64); ro=ranks_w.astype(object)
    KL,rL=_quad_fast(T,ko[:,:4],ro[:,:4])
    KR,rR=_quad_fast(T,ko[:,4:],ro[:,4:])
    K=KL+KR
    rank=T.cum8o[K]+T.Q4[KL,K]+rL*T.C4o[KR]+rR
    hi=((rank>>64)&((1<<64)-1)).astype(np.uint64)
    lo=(rank&((1<<64)-1)).astype(np.uint64)
    return hi,lo
def _group_searchsorted(bounds_col,vals):
    # bounds_col: sorted object array [L+1] (starts), vals object array; returns largest i with bounds[i]<=vals (clip 0..len-2)
    return np.clip(np.searchsorted(bounds_col,vals,side='right')-1,0,len(bounds_col)-2)
def _pair_unpack_fast(T,s,idx):
    k0=np.zeros(len(idx),dtype=np.int64)
    for sv in np.unique(s):
        m=np.where(s==sv)[0]
        k0[m]=_group_searchsorted(T.PB[:,int(sv)],idx[m])
    k1=s-k0
    rem=idx-T.PB[k0,s]
    return k0,rem//T.C1o[k1],k1,rem%T.C1o[k1]
def _quad_unpack_fast(T,K,rankw):
    s01=np.zeros(len(rankw),dtype=np.int64)
    for Kv in np.unique(K):
        m=np.where(K==Kv)[0]
        s01[m]=_group_searchsorted(T.Q2[:,int(Kv)],rankw[m])
    s23=K-s01
    rem=rankw-T.Q2[s01,K]
    i01=rem//T.C2o[s23]; i23=rem%T.C2o[s23]
    k0,r0,k1,r1=_pair_unpack_fast(T,s01,i01)
    k2,r2,k3,r3=_pair_unpack_fast(T,s23,i23)
    return np.stack([k0,k1,k2,k3],axis=1),np.stack([r0,r1,r2,r3],axis=1)
def unpack8_fast(hi,lo):
    T=tab90()
    rank=(hi.astype(object)<<64)|lo.astype(object)
    K=np.searchsorted(T.cum8o,rank,side='right')-1
    K=np.clip(K,0,len(T.cum8o)-2)
    rem=rank-T.cum8o[K]
    KL=np.zeros(len(rank),dtype=np.int64)
    for Kv in np.unique(K):
        m=np.where(K==Kv)[0]
        KL[m]=_group_searchsorted(T.Q4[:,int(Kv)],rem[m])
    KR=K-KL
    rem2=rem-T.Q4[KL,K]
    rL=rem2//T.C4o[KR]; rR=rem2%T.C4o[KR]
    kL,rLw=_quad_unpack_fast(T,KL,rL)
    kR,rRw=_quad_unpack_fast(T,KR,rR)
    return np.concatenate([rLw,rRw],axis=1).astype(np.int64),np.concatenate([kL,kR],axis=1).astype(np.int64)  # (ranks, ks) like unpack8_79
