"""Leader-enumerative E8 shell coding (exp79): leaders, orbit sizes, bijective (k,rank)<->point,
Sphere4 uint64 pack/unpack with Kmax=17 (exact DP counts)."""
import torch, numpy as np, math
from collections import Counter

def sigma3(k): return sum(d**3 for d in range(1,k+1) if k%d==0)

def gen_leaders(Kmax=17):
    out={}
    for k in range(Kmax+1):
        if k==0:
            out[k]=np.zeros((1,8),dtype=np.int64); continue
        S2=8*k; leaders=[]
        def rec(pos,remaining,maxv,cur,is_int):
            if pos==8:
                if remaining==0: leaders.append(tuple(cur))
                return
            slots=8-pos
            for b in range(min(maxv,int(math.isqrt(remaining))),-1,-1):
                if is_int and b%2==1: continue
                if (not is_int) and (b%2==0 or b==0): continue
                nb=b*b
                if nb>remaining: continue
                rem2=remaining-nb
                if rem2>(slots-1)*b*b: continue
                if not is_int and rem2<slots-1: continue
                cur.append(b); rec(pos+1,rem2,b,cur,is_int); cur.pop()
        for is_int in (True,False): rec(0,S2,int(math.isqrt(S2)),[],is_int)
        arr=[]
        for t in leaders:
            if max(t)%2==0:
                if sum(t)%4!=0: continue
            else:
                if any(x%2==0 for x in t): continue
            arr.append(t)
        out[k]=np.array(arr,dtype=np.int64).reshape(-1,8) if arr else np.zeros((0,8),dtype=np.int64)
    return out

def orbit_size(leaders_k):
    sizes=[]
    for b in leaders_k:
        _v,cnts=np.unique(b,return_counts=True)
        mult=math.factorial(8)
        for c in cnts: mult//=math.factorial(int(c))
        nz=int((b>0).sum())
        sc=(1<<nz) if (b%2==0).all() else 128
        sizes.append(mult*sc)
    return np.array(sizes,dtype=np.int64)

FACT=np.array([math.factorial(i) for i in range(9)],dtype=np.int64)
def _multinomial(cnt):
    """cnt [...,V] counts (sum=rem) -> multinomial coeff array."""
    rem=cnt.sum(-1)
    out=FACT[rem].copy()
    for j in range(cnt.shape[-1]):
        out=out//FACT[cnt[...,j]]
    return out

class LeaderCoder:
    def __init__(self,Kmax=17):
        self.Kmax=Kmax
        self.leaders=gen_leaders(Kmax)
        self.orbit={}; self.orbit_cum={}; self.shell_offset={}
        total=0
        for k in range(Kmax+1):
            o=orbit_size(self.leaders[k]); self.orbit[k]=o
            cum=np.concatenate([[0],np.cumsum(o)]); self.orbit_cum[k]=cum
            self.shell_offset[k]=total; total+=int(o.sum())
            expect=1 if k==0 else 240*sigma3(k)
            assert int(o.sum())==expect, f'shell {k}: {o.sum()} != {expect}'
        self.total_points=total
        self.leader_index={}
        for k in range(Kmax+1):
            for i,row in enumerate(self.leaders[k]):
                self.leader_index[row.astype(np.int8).tobytes()]=(k,i)
        self.half_masks=[m for m in range(256) if bin(m).count('1')%2==0]
        self.half_rank=np.full(256,-1,dtype=np.int64)
        for r,m in enumerate(self.half_masks): self.half_rank[m]=r
        self.half_unrank=np.array(self.half_masks,dtype=np.int64)
    def stored_bytes(self):
        n=sum(len(v) for v in self.leaders.values())
        return dict(n_leaders=int(n),int8_bytes=int(n*8),nibble_bytes=int(n*4))
    def _half_valid(self,leader):
        key=leader.tobytes()
        if not hasattr(self,'_hv_cache'): self._hv_cache={}
        if key in self._hv_cache: return self._hv_cache[key]
        valid=[]
        for m in range(256):
            tot=0
            for j in range(8):
                tot+=(-1 if (m>>j)&1 else 1)*int(leader[j])
            if tot%4==0: valid.append(m)
        assert len(valid)==128, (len(valid),leader)
        self._hv_cache[key]=valid
        return valid
    # ---- permutation rank/unrank (ascending lex over distinct permutations) ----
    def _perm_rank(self,absvals,vals,cnt0):
        N=absvals.shape[0]; V=len(vals)
        cnt=np.tile(cnt0,(N,1)).astype(np.int64)
        rank=np.zeros(N,dtype=np.int64)
        val_to_idx={int(v):i for i,v in enumerate(vals)}
        for pos in range(8):
            rem=7-pos
            x=absvals[:,pos]
            for vi,u in enumerate(vals):
                sel=(x>u)&(cnt[:,vi]>0)
                if sel.any():
                    c=cnt[sel].copy(); c[:,vi]-=1
                    rank[sel]+=_multinomial(c)
            xi=np.array([val_to_idx[int(v)] for v in x])
            cnt[np.arange(N),xi]-=1
        return rank
    def _perm_unrank(self,vals,cnt0,perm_rank):
        N=len(perm_rank); V=len(vals)
        cnt=np.tile(cnt0,(N,1)).astype(np.int64)
        out=np.zeros((N,8),dtype=np.int64)
        r=perm_rank.copy()
        for pos in range(8):
            done=np.zeros(N,dtype=bool)
            rem=7-pos
            for vi,u in enumerate(vals):
                have=(cnt[:,vi]>0)&(~done)
                if not have.any(): continue
                c=cnt.copy(); c[:,vi]-=1
                block=np.where(cnt[:,vi]>0,_multinomial(np.clip(c,0,None)),0)
                take=have&(r<block)
                out[take,pos]=u; cnt[take,vi]-=1; done|=take
                r=np.where(have&~take,r-block,r)
        return out
    def encode(self,V):
        """V [N,8] fp32 numpy (E8 points, k<=Kmax). Returns (ks int64 [N], ranks_w int64 [N])."""
        b=np.round(np.abs(V)*2).astype(np.int64)
        n2=(V.astype(np.float64)**2).sum(1)
        ks=np.round(n2/2).astype(np.int64)
        leader_desc=np.sort(b,axis=1)[:,::-1]
        ranks_w=np.zeros(len(V),dtype=np.int64)
        # group by leader
        keys={}
        for i,row in enumerate(leader_desc):
            keys.setdefault(row.tobytes() if False else row.astype(np.int8).tobytes(),[]).append(i)
        for key,idxs in keys.items():
            k,li=self.leader_index[key]
            leader=self.leaders[k][li]
            idxs=np.array(idxs)
            vals=np.unique(leader)
            cnt0=np.array([(leader==v).sum() for v in vals],dtype=np.int64)
            perm=self._perm_rank(b[idxs],vals,cnt0)
            if (leader%2==0).all():
                nzpos=leader>0
                nz=int(nzpos.sum()); sc=1<<nz
                sgn=(V[idxs]<0)
                sign_rank=np.zeros(len(idxs),dtype=np.int64)
                # bits over nonzero positions in original order
                posmask=b[idxs]>0
                bits=np.where(posmask,sgn.astype(np.int64),0)
                # compress to nz bits (positional order of nonzero entries of each row = same positions since leader perm preserves zero pattern? nonzero positions are those with b>0 in original v)
                for j in range(8):
                    sel=posmask[:,j]
                    sign_rank=np.where(sel,sign_rank*2+sgn[:,j].astype(np.int64),sign_rank)
            else:
                sc=128
                mask=np.zeros(len(idxs),dtype=np.int64)
                for j in range(8):
                    mask|=((V[idxs,j]<0).astype(np.int64)<<j)
                valid=self._half_valid(leader)
                ranktab=np.full(256,-1,dtype=np.int64)
                for r_,m_ in enumerate(valid): ranktab[m_]=r_
                sign_rank=ranktab[mask]
                assert (sign_rank>=0).all(), 'half sign pattern invalid for leader'
            ranks_w[idxs]=self.orbit_cum[k][li]+perm*sc+sign_rank
        return ks,ranks_w
    def decode(self,ks,ranks_w):
        """Returns V [N,8] fp32 numpy."""
        N=len(ks); V=np.zeros((N,8),dtype=np.float32)
        for k in range(self.Kmax+1):
            sel=np.where(ks==k)[0]
            if len(sel)==0: continue
            cum=self.orbit_cum[k]
            li=np.searchsorted(cum,ranks_w[sel],side='right')-1
            rem=ranks_w[sel]-cum[li]
            for l in np.unique(li):
                rows=sel[li==l]
                leader=self.leaders[k][l]
                vals=np.unique(leader)
                cnt0=np.array([(leader==v).sum() for v in vals],dtype=np.int64)
                if (leader%2==0).all():
                    nz=int((leader>0).sum()); sc=1<<nz
                else:
                    sc=128
                perm=rem[li==l]//sc; srank=rem[li==l]%sc
                absvals=self._perm_unrank(vals,cnt0,perm)
                if (leader%2==0).all():
                    nzpos=absvals>0
                    signs=np.ones_like(absvals,dtype=np.float32)
                    # bits MSB-first over nonzero positions in order
                    bits=np.zeros_like(absvals)
                    sr=srank.copy()
                    # extract bits from last nonzero backwards
                    pos_list=list(range(8))
                    # weight per position: iterate j from 7 down, bit = (srank >> (nz-1-jpos)) &1 — compute jpos index per row below via loop over positions reversed with running shift
                    shift=np.full(len(rows),nz,dtype=np.int64)
                    for j in range(7,-1,-1):
                        m=nzpos[:,j]
                        if j==0 and nz>0 and False: pass
                        # decrement shift for nonzero at j (from the right): bit position = (number of nonzero at positions >= j) ... simpler: recompute below per row loop fallback
                        pass
                    # robust per-row sign extraction (rows here are per-leader group, small loops over 8 positions vectorized by rank order)
                    # rank bits: most significant bit corresponds to FIRST nonzero position in original order.
                    # Compute bit weights: for each row, nonzero positions list; weights 2^(nz-1-t)
                    neg=np.zeros((len(rows),8),dtype=bool)
                    cnt_after=np.cumsum(nzpos[:,::-1],axis=1)[:,::-1]  # at pos j: #nonzero in j..7
                    # encode: first nonzero (positional order) is MSB -> exponent = cnt_after-1
                    e=np.where(nzpos,cnt_after-1,-1)
                    neg=nzpos&(((srank[:,None]>>np.clip(e,0,62))&1)==1)
                    signs=np.where(neg,-1.0,1.0)
                else:
                    valid=self._half_valid(leader)
                    mask=np.array(valid,dtype=np.int64)[srank]
                    signs=np.where(((mask[:,None]>>np.arange(8)[None,:])&1)==1,-1.0,1.0)
                V[rows]=(absvals.astype(np.float32)/2.0)*signs
        return V

def dp_tables79(counts):
    C1=[int(x) for x in counts]
    def conv(a,b):
        out=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            if x==0: continue
            for j,y in enumerate(b): out[i+j]+=x*y
        return out
    C2=conv(C1,C1); C4=conv(C2,C2); C8=conv(C4,C4)
    def cum(c):
        out=[0]
        for x in c: out.append(out[-1]+x)
        return out
    return dict(C1=C1,C2=C2,C4=C4,C8=C8,cum2=cum(C2),cum4=cum(C4),cum8=cum(C8))

def _po_qo(tab):
    C1,C2=tab['C1'],tab['C2']
    po=np.zeros((len(C1),len(C2)),dtype=np.int64)
    for s in range(len(C2)):
        acc=0
        for k0 in range(len(C1)):
            po[k0,s]=acc
            k1=s-k0
            if 0<=k1<len(C1): acc+=C1[k0]*C1[k1]
    qo=np.zeros((len(C2),18),dtype=np.uint64)
    for K in range(18):
        acc=0
        for s01 in range(len(C2)):
            qo[s01,K]=acc
            s23=K-s01
            if 0<=s23<len(C2): acc+=C2[s01]*C2[s23]
    return po,qo

def pack4_79(ranks_w,ks,tab):
    C1,C2,cum4=tab['C1'],tab['C2'],tab['cum4']
    po,qo=_po_qo(tab)
    k0,k1,k2,k3=[ks[:,i] for i in range(4)]
    r0,r1,r2,r3=[ranks_w[:,i] for i in range(4)]
    s01=k0+k1; s23=k2+k3
    C1a=np.array(C1,dtype=np.uint64); C2a=np.array(C2,dtype=np.uint64)
    idx01=po[k0,s01].astype(np.uint64)+r0.astype(np.uint64)*C1a[k1]+r1.astype(np.uint64)
    idx23=po[k2,s23].astype(np.uint64)+r2.astype(np.uint64)*C1a[k3]+r3.astype(np.uint64)
    K=s01+s23
    cum4a=np.array([min(c,(1<<64)-1) for c in cum4],dtype=np.uint64)
    return cum4a[K]+qo[s01,K]+idx01*C2a[s23]+idx23

def unpack4_79(u,tab):
    C1,C2,cum4=tab['C1'],tab['C2'],tab['cum4']
    po,qo=_po_qo(tab)
    C1a=np.array(C1,dtype=np.uint64); C2a=np.array(C2,dtype=np.uint64)
    cum4a=np.array([min(c,(1<<64)-1) for c in cum4],dtype=np.uint64)
    K=np.clip(np.searchsorted(cum4a,u,side='right')-1,0,17)
    rem=u-cum4a[K]
    G=len(u); ks=np.zeros((G,4),dtype=np.int64); ranks=np.zeros((G,4),dtype=np.int64)
    for Kv in range(18):
        mask=K==Kv
        if not mask.any(): continue
        cums=np.zeros(len(C2)+1,dtype=np.uint64)
        for s01 in range(len(C2)):
            s23=Kv-s01
            cums[s01+1]=cums[s01]+(C2a[s01]*C2a[s23] if 0<=s23<len(C2) else np.uint64(0))
        idxs=np.where(mask)[0]
        s01s=np.clip(np.searchsorted(cums,rem[mask],side='right')-1,0,len(C2)-1)
        remm=rem[mask]-cums[s01s]; s23=Kv-s01s
        idx01=remm//C2a[s23]; idx23=remm%C2a[s23]
        for half,(s_arr,idx_arr) in enumerate([(s01s,idx01),(s23,idx23)]):
            k0s=np.zeros(len(s_arr),dtype=np.int64)
            for sv in range(len(C2)):
                m2=s_arr==sv
                if not m2.any(): continue
                bounds=[int(po[k0,sv]) for k0 in range(len(C1))]
                bounds.append(int(po[-1,sv])+(C1[-1]*C1[sv-(len(C1)-1)] if 0<=sv-(len(C1)-1)<len(C1) else 0))
                k0s[m2]=np.searchsorted(np.array(bounds,dtype=np.int64),idx_arr[m2].astype(np.int64),side='right')-1
            k0s=np.clip(k0s,0,len(C1)-1); k1s=s_arr-k0s
            rem2=idx_arr.astype(np.int64)-po[k0s,s_arr]
            C1i=np.array(C1,dtype=np.int64)
            r0=rem2//C1i[k1s]; r1=rem2%C1i[k1s]
            base=half*2
            ks[idxs,base]=k0s; ks[idxs,base+1]=k1s; ranks[idxs,base]=r0; ranks[idxs,base+1]=r1
    return ranks,ks

@torch.no_grad()
def bisect_clip79(Xg,Delta,Kmax,steps=8):
    """Xg [...,B,8]: largest rho in (0,1] (8-step bisection) with sum k_m <= Kmax. Returns v [..,B,8]."""
    from e8lib77 import q_e8 as _q
    shp=Xg.shape[:-2]
    lo=torch.zeros(shp,device=Xg.device); hi=torch.ones(shp,device=Xg.device)
    for _ in range(steps):
        mid=(lo+hi)/2
        v=_q(Xg*mid.unsqueeze(-1).unsqueeze(-1)/Delta)
        feas=((v**2).sum(-1)/2.0).sum(-1)<=Kmax
        lo=torch.where(feas,mid,lo); hi=torch.where(feas,hi,mid)
    return _q(Xg*lo.unsqueeze(-1).unsqueeze(-1)/Delta)

# ---------- Sphere8 pack/unpack (generic in tab counts, Python-int exact) ----------
import bisect as _bisect
def _pair_rank79(k0,r0,k1,r1,tab):
    C1=tab['C1']; s=k0+k1; off=0
    for kk in range(k0):
        k1b=s-kk
        if 0<=k1b<len(C1): off+=C1[kk]*C1[k1b]
    return s, off + r0*C1[k1] + r1
def _quad_within79(k4,r4,tab):
    C2=tab['C2']
    s01,i01=_pair_rank79(k4[0],r4[0],k4[1],r4[1],tab)
    s23,i23=_pair_rank79(k4[2],r4[2],k4[3],r4[3],tab)
    K=s01+s23; off=0
    for s in range(s01):
        s2=K-s
        if 0<=s2<len(C2): off+=C2[s]*C2[s2]
    return K, off+i01*C2[s23]+i23
def pack8_79(ranks_w,ks,tab):
    C4=tab['C4']; cum8=tab['cum8']
    G=len(ks); hi_b=bytearray(); lo_b=bytearray()
    for gi in range(G):
        kk=ks[gi]; rr=ranks_w[gi]
        KL,rL=_quad_within79(kk[:4],rr[:4],tab)
        KR,rR=_quad_within79(kk[4:],rr[4:],tab)
        K=KL+KR
        off=0
        for s in range(KL):
            s2=K-s
            if 0<=s2<len(C4): off+=C4[s]*C4[s2]
        rank=cum8[K]+off+rL*C4[KR]+rR
        hi_b+=((rank>>64)&((1<<64)-1)).to_bytes(8,'little')
        lo_b+=(rank&((1<<64)-1)).to_bytes(8,'little')
    return np.frombuffer(bytes(hi_b),dtype=np.uint64).copy(),np.frombuffer(bytes(lo_b),dtype=np.uint64).copy()
def _pair_unpack79(s,idx,tab):
    C1=tab['C1']; L=len(C1)
    bounds=[0]; acc=0
    for k0 in range(L):
        k1=s-k0
        acc+=C1[k0]*C1[k1] if 0<=k1<L else 0
        bounds.append(acc)
    k0=_bisect.bisect_right(bounds,idx)-1
    k0=max(0,min(L-1,k0)); k1=s-k0
    rem=idx-bounds[k0]
    return k0,rem//C1[k1],k1,rem%C1[k1]
def _quad_unpack79(K,rankw,tab):
    C2=tab['C2']
    bounds=[0]; acc=0
    for s in range(len(C2)):
        s2=K-s
        acc+=C2[s]*C2[s2] if 0<=s2<len(C2) else 0
        bounds.append(acc)
    s01=_bisect.bisect_right(bounds,rankw)-1
    s01=max(0,min(len(C2)-1,s01))
    rem=rankw-bounds[s01]; s23=K-s01
    i01=rem//C2[s23]; i23=rem%C2[s23]
    k0,r0,k1,r1=_pair_unpack79(s01,i01,tab)
    k2,r2,k3,r3=_pair_unpack79(s23,i23,tab)
    return [k0,k1,k2,k3],[r0,r1,r2,r3]
def unpack8_79(hi,lo,tab):
    C4=tab['C4']; cum8=tab['cum8']
    G=len(hi); ks=[[0]*8 for _ in range(G)]; ranks=[[0]*8 for _ in range(G)]
    for gi in range(G):
        rank=(int(hi[gi])<<64)|int(lo[gi])
        K=_bisect.bisect_right(cum8,rank)-1
        rem=rank-cum8[K]
        bounds=[0]; acc=0
        for s in range(len(C4)):
            s2=K-s
            acc+=C4[s]*C4[s2] if 0<=s2<len(C4) else 0
            bounds.append(acc)
        KL=_bisect.bisect_right(bounds,rem)-1
        KL=max(0,min(len(C4)-1,KL)); KR=K-KL; rem2=rem-bounds[KL]
        rL=rem2//C4[KR]; rR=rem2%C4[KR]
        kk,rr=_quad_unpack79(KL,rL,tab); ks[gi][:4]=kk; ranks[gi][:4]=rr
        kk,rr=_quad_unpack79(KR,rR,tab); ks[gi][4:]=kk; ranks[gi][4:]=rr
    return np.array(ranks),np.array(ks)
