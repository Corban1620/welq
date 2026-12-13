"""exp92 vectorized GPU E8 leader encoder: bit-identical to sphere79 LeaderCoder.encode (verified in step1_92.py)."""
import sys,os
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import torch, numpy as np
from sphere79 import LeaderCoder
DEV='cuda:0'
_FACT=None
def _fact():
    global _FACT
    if _FACT is None:
        import math
        _FACT=torch.tensor([math.factorial(i) for i in range(9)],dtype=torch.int64,device=DEV)
    return _FACT
def _multinomial_gpu(cnt):
    FACT=_fact()
    rem=cnt.sum(-1)
    out=FACT[rem].clone()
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
            u=vals_t[vi]
            sel=(x>u)&(cnt[:,vi]>0)
            if bool(sel.any()):
                c=cnt[sel].clone(); c[:,vi]-=1
                rank[sel]+=_multinomial_gpu(c)
        xi=torch.searchsorted(vals_t,x)
        cnt[ar,xi]-=1
    return rank
class EncoderGPU:
    def __init__(self,coder):
        self.coder=coder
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
    def encode(self,V):
        # V: torch fp32 [N,8] on DEV -> (ks, ranks) int64 torch on DEV
        b=torch.round(torch.abs(V)*2).to(torch.int64)
        n2=(V.double()**2).sum(1)
        ks=torch.round(n2/2).to(torch.int64)
        desc,_=torch.sort(b,dim=1,descending=True)
        codes=(desc*self.pow16).sum(1)
        pos=torch.searchsorted(self.codes_t,codes)
        assert bool((self.codes_t[pos.clamp(max=len(self.codes_t)-1)]==codes).all()), 'leader code miss'
        k_of=self.k_t[pos]; li_of=self.li_t[pos]
        ranks_w=torch.zeros(len(V),dtype=torch.int64,device=DEV)
        uniq,inv=torch.unique(codes,return_inverse=True)
        coder=self.coder
        for ui in range(len(uniq)):
            idxs=torch.where(inv==ui)[0]
            p0=int(pos[idxs[0]])
            k=int(self.k_t[p0]); li=int(self.li_t[p0])
            leader=coder.leaders[k][li]
            vals_np=np.unique(leader)
            vals_t=torch.tensor(vals_np,dtype=torch.int64,device=DEV)
            cnt0_t=torch.tensor([int((leader==v).sum()) for v in vals_np],dtype=torch.int64,device=DEV)
            bsub=b[idxs]
            # arrangement cache
            acodes=(bsub*self.pow16).sum(1)
            ucode,uinv=torch.unique(acodes,return_inverse=True)
            first=torch.zeros(len(ucode),dtype=torch.int64,device=DEV)
            # first occurrence per unique code: use scatter via sorting trick (unique sorted; first idx = segment starts in sorted order of acodes)
            order=torch.argsort(acodes,stable=True)
            sorted_codes=acodes[order]
            starts=torch.ones(len(order),dtype=torch.bool,device=DEV); starts[1:]=sorted_codes[1:]!=sorted_codes[:-1]
            first_pos=order[starts]
            perm_u=_perm_rank_gpu(bsub[first_pos],vals_t,cnt0_t)
            perm=perm_u[uinv]
            Vsub=V[idxs]
            if (leader%2==0).all():
                nz=int((leader>0).sum()); sc=1<<nz
                sgn=(Vsub<0)
                sign_rank=torch.zeros(len(idxs),dtype=torch.int64,device=DEV)
                posmask=bsub>0
                for j in range(8):
                    sel=posmask[:,j]
                    sign_rank=torch.where(sel,sign_rank*2+sgn[:,j].to(torch.int64),sign_rank)
            else:
                sc=128
                mask=torch.zeros(len(idxs),dtype=torch.int64,device=DEV)
                for j in range(8):
                    mask|=((Vsub[:,j]<0).to(torch.int64)<<j)
                hkey=(k,li)
                if hkey not in self._half_cache:
                    valid=coder._half_valid(leader)
                    ranktab=np.full(256,-1,dtype=np.int64)
                    for r_,m_ in enumerate(valid): ranktab[m_]=r_
                    self._half_cache[hkey]=torch.tensor(ranktab,device=DEV)
                sign_rank=self._half_cache[hkey][mask]
                assert bool((sign_rank>=0).all()), 'half sign pattern invalid'
            off=int(coder.orbit_cum[k][li])
            ranks_w[idxs]=off+perm*sc+sign_rank
        return ks,ranks_w
