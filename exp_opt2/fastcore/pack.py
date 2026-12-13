"""fastcore.pack: vectorized Sphere8 encode (GPU) / decode (GPU) / pack / unpack — bit-identical to sphere79 reference."""
import sys,os
from pathlib import Path
EXP=Path(__file__).resolve().parents[2]
for _d in ['exp_opt79/scripts','exp_opt80/scripts','exp_opt84/scripts','exp_opt73/scripts','exp_opt66/scripts','exp_opt60/scripts','exp_opt51/scripts','exp_opt41/scripts','exp_opt38/scripts','exp_opt35/scripts','exp_opt2','exp_opt3']:
    _p=str(EXP/_d)
    if _p not in sys.path: sys.path.insert(0,_p)
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import torch, numpy as np, math
from sphere79 import LeaderCoder, dp_tables79, sigma3, _multinomial
DEV='cuda:0'
_FACT=None
def _fact():
    global _FACT
    if _FACT is None: _FACT=torch.tensor([math.factorial(i) for i in range(9)],dtype=torch.int64,device=DEV)
    return _FACT
def _multinomial_gpu(cnt):
    FACT=_fact()
    out=FACT[cnt.sum(-1).clamp(0,8)].clone()
    for j in range(cnt.shape[-1]):
        out=out//FACT[cnt[...,j].clamp(0,8)]
    return out
def _perm_rank_gpu(absvals,vals_t,cnt0_t):
    N=absvals.shape[0]; V=len(vals_t)
    cnt=cnt0_t.unsqueeze(0).expand(N,V).clone()
    rank=torch.zeros(N,dtype=torch.int64,device=DEV)
    ar=torch.arange(N,device=DEV)
    for pos in range(8):
        x=absvals[:,pos]
        for vi in range(V):
            sel=(x>vals_t[vi])&(cnt[:,vi]>0)
            if bool(sel.any()):
                c=cnt[sel].clone(); c[:,vi]-=1
                rank[sel]+=_multinomial_gpu(c)
        xi=torch.searchsorted(vals_t,x)
        cnt[ar,xi]-=1
    return rank
def _perm_unrank_gpu(vals_t,cnt0_t,perm):
    N=len(perm); V=len(vals_t)
    cnt=cnt0_t.unsqueeze(0).expand(N,V).clone()
    out=torch.zeros((N,8),dtype=torch.int64,device=DEV)
    r=perm.clone()
    for pos in range(8):
        done=torch.zeros(N,dtype=torch.bool,device=DEV)
        for vi in range(V):
            have=(cnt[:,vi]>0)&(~done)
            if not bool(have.any()): continue
            c=cnt.clone(); c[:,vi]-=1
            block=torch.where(cnt[:,vi]>0,_multinomial_gpu(c.clamp(min=0)),torch.zeros_like(r))
            take=have&(r<block)
            out[take,pos]=vals_t[vi]; cnt[take,vi]-=1; done=done|take
            r=torch.where(have&~take,r-block,r)
    return out
class CodecGPU:
    def __init__(self,coder=None):
        self.coder=coder or LeaderCoder(32)
        coder=self.coder
        codes=[]; ks=[]; lis=[]
        for k in range(coder.Kmax+1):
            for li,row in enumerate(coder.leaders[k]):
                code=0
                for j,v in enumerate(row.tolist()): code+=int(v)*(16**j)
                codes.append(code); ks.append(k); lis.append(li)
        order=np.argsort(np.array(codes,dtype=np.int64))
        self.codes_t=torch.tensor(np.array(codes,dtype=np.int64)[order],device=DEV)
        self.k_t=torch.tensor(np.array(ks,dtype=np.int64)[order],device=DEV)
        self.li_t=torch.tensor(np.array(lis,dtype=np.int64)[order],device=DEV)
        self.pow16=torch.tensor([16**j for j in range(8)],dtype=torch.int64,device=DEV)
        self._half_cache={}
        self._cum={k:torch.tensor(coder.orbit_cum[k],device=DEV) for k in range(coder.Kmax+1)}
    def _leader_info(self,k,li):
        leader=self.coder.leaders[k][li]
        vals_np=np.unique(leader)
        return leader,vals_np
    def encode(self,V):
        b=torch.round(torch.abs(V)*2).to(torch.int64)
        ks=torch.round((V.double()**2).sum(1)/2).to(torch.int64)
        desc,_=torch.sort(b,dim=1,descending=True)
        codes=(desc*self.pow16).sum(1)
        pos=torch.searchsorted(self.codes_t,codes)
        assert bool((self.codes_t[pos.clamp(max=len(self.codes_t)-1)]==codes).all()), 'leader code miss'
        ranks_w=torch.zeros(len(V),dtype=torch.int64,device=DEV)
        uniq,inv=torch.unique(codes,return_inverse=True)
        coder=self.coder
        for ui in range(len(uniq)):
            idxs=torch.where(inv==ui)[0]
            p0=int(pos[idxs[0]]); k=int(self.k_t[p0]); li=int(self.li_t[p0])
            leader,vals_np=self._leader_info(k,li)
            vals_t=torch.tensor(vals_np,dtype=torch.int64,device=DEV)
            cnt0_t=torch.tensor([int((leader==v).sum()) for v in vals_np],dtype=torch.int64,device=DEV)
            bsub=b[idxs]
            acodes=(bsub*self.pow16).sum(1)
            ucode,uinv=torch.unique(acodes,return_inverse=True)
            order=torch.argsort(acodes,stable=True); scodes=acodes[order]
            starts=torch.ones(len(order),dtype=torch.bool,device=DEV); starts[1:]=scodes[1:]!=scodes[:-1]
            first_pos=order[starts]
            perm=_perm_rank_gpu(bsub[first_pos],vals_t,cnt0_t)[uinv]
            Vsub=V[idxs]
            if (leader%2==0).all():
                nz=int((leader>0).sum()); sc=1<<nz
                sgn=(Vsub<0); sign_rank=torch.zeros(len(idxs),dtype=torch.int64,device=DEV)
                posmask=bsub>0
                for j in range(8):
                    sel=posmask[:,j]
                    sign_rank=torch.where(sel,sign_rank*2+sgn[:,j].to(torch.int64),sign_rank)
            else:
                sc=128
                mask=torch.zeros(len(idxs),dtype=torch.int64,device=DEV)
                for j in range(8): mask|=((Vsub[:,j]<0).to(torch.int64)<<j)
                hkey=(k,li)
                if hkey not in self._half_cache:
                    valid=coder._half_valid(leader)
                    ranktab=np.full(256,-1,dtype=np.int64)
                    for r_,m_ in enumerate(valid): ranktab[m_]=r_
                    self._half_cache[hkey]=torch.tensor(ranktab,device=DEV)
                sign_rank=self._half_cache[hkey][mask]
                assert bool((sign_rank>=0).all()), 'half sign invalid'
            ranks_w[idxs]=int(coder.orbit_cum[k][li])+perm*sc+sign_rank
        return ks,ranks_w
    def decode(self,ks,ranks_w):
        N=len(ks); V=torch.zeros((N,8),dtype=torch.float32,device=DEV)
        coder=self.coder
        for k in range(coder.Kmax+1):
            sel=torch.where(ks==k)[0]
            if len(sel)==0: continue
            cum=self._cum[k]
            li=torch.searchsorted(cum,ranks_w[sel],right=True)-1
            rem=ranks_w[sel]-cum[li]
            for l in torch.unique(li).tolist():
                rows=sel[li==l]
                leader,vals_np=self._leader_info(k,int(l))
                vals_t=torch.tensor(vals_np,dtype=torch.int64,device=DEV)
                cnt0_t=torch.tensor([int((leader==v).sum()) for v in vals_np],dtype=torch.int64,device=DEV)
                if (leader%2==0).all():
                    nz=int((leader>0).sum()); sc=1<<nz
                else:
                    sc=128
                perm=rem[li==l]//sc; srank=rem[li==l]%sc
                # arrangement cache on perm values
                uperm,uinv=torch.unique(perm,return_inverse=True)
                absvals=_perm_unrank_gpu(vals_t,cnt0_t,uperm)[uinv]
                if (leader%2==0).all():
                    nzpos=absvals>0
                    cnt_after=torch.cumsum(nzpos.flip(1).to(torch.int64),dim=1).flip(1)
                    e=torch.where(nzpos,cnt_after-1,torch.full_like(cnt_after,-1))
                    neg=nzpos&(((srank.unsqueeze(1)>>e.clamp(0,62))&1)==1)
                    signs=torch.where(neg,torch.tensor(-1.0,device=DEV),torch.tensor(1.0,device=DEV))
                else:
                    hkey=(k,int(l))
                    if hkey not in self._half_cache:
                        valid=coder._half_valid(leader)
                        ranktab=np.full(256,-1,dtype=np.int64)
                        for r_,m_ in enumerate(valid): ranktab[m_]=r_
                        self._half_cache[hkey]=torch.tensor(ranktab,device=DEV)
                    valid_t=torch.tensor(coder._half_valid(leader),dtype=torch.int64,device=DEV)
                    mask=valid_t[srank]
                    signs=torch.where(((mask.unsqueeze(1)>>torch.arange(8,device=DEV).unsqueeze(0))&1)==1,
                                       torch.tensor(-1.0,device=DEV),torch.tensor(1.0,device=DEV))
                V[rows]=(absvals.to(torch.float32)/2.0)*signs
        return V
class Tab90:
    def __init__(self):
        counts=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
        tab=dp_tables79(counts)
        self.C1=[int(x) for x in tab['C1']]; self.C2=[int(x) for x in tab['C2']]; self.C4=[int(x) for x in tab['C4']]
        self.cum8=[int(x) for x in tab['cum8']]
        C1=self.C1; C2=self.C2; C4=self.C4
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
        self.Q2=qtab(C2,64,128); self.Q4=qtab(C4,64,128)
        self.C1o=np.array(self.C1,dtype=object); self.C2o=np.array(self.C2,dtype=object); self.C4o=np.array(self.C4,dtype=object)
        self.cum8o=np.array(self.cum8,dtype=object)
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
    ko=np.asarray(ks).astype(np.int64); ro=np.asarray(ranks_w).astype(object)
    KL,rL=_quad_fast(T,ko[:,:4],ro[:,:4]); KR,rR=_quad_fast(T,ko[:,4:],ro[:,4:])
    K=KL+KR
    rank=T.cum8o[K]+T.Q4[KL,K]+rL*T.C4o[KR]+rR
    return ((rank>>64)&((1<<64)-1)).astype(np.uint64),(rank&((1<<64)-1)).astype(np.uint64)
def _group_searchsorted(bounds_col,vals):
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
    rank=(np.asarray(hi).astype(object)<<64)|np.asarray(lo).astype(object)
    K=np.clip(np.searchsorted(T.cum8o,rank,side='right')-1,0,len(T.cum8o)-2)
    rem=rank-T.cum8o[K]
    KL=np.zeros(len(rank),dtype=np.int64)
    for Kv in np.unique(K):
        m=np.where(K==Kv)[0]
        KL[m]=_group_searchsorted(T.Q4[:,int(Kv)],rem[m])
    KR=K-KL
    rem2=rem-T.Q4[KL,K]
    rL=rem2//T.C4o[KR]; rR=rem2%T.C4o[KR]
    kL,rLw=_quad_unpack_fast(T,KL,rL); kR,rRw=_quad_unpack_fast(T,KR,rR)
    return np.concatenate([rLw,rRw],axis=1).astype(np.int64),np.concatenate([kL,kR],axis=1).astype(np.int64)
