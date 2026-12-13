"""Exact bijective enumerative shell mapping for exp78 (Sphere4/8), E8 LUT (k<=9, 522001 pts)."""
import torch, numpy as np, bisect, math
from e8lib77 import q_e8, DEV

def load_lut():
    d=torch.load('../exp_opt77/work/E8_LUT.pt',weights_only=False)
    pts=d['pts'][:522001]; n2=d['norm2'][:522001]
    assert int(n2.max())==18 and len(n2)==522001
    counts=np.array([int((n2==2*k).sum()) for k in range(10)],dtype=np.int64)
    offsets=np.concatenate([[0],np.cumsum(counts)[:-1]])
    return pts,n2,counts,offsets

def dp_tables(counts):
    """Exact Python-int DP: C1=N(k); C2 conv; C4 conv; C8 conv. Returns dict with cumsums (Python ints lists)."""
    C1=[int(x) for x in counts]
    def conv(a,b):
        out=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            if x==0: continue
            for j,y in enumerate(b):
                out[i+j]+=x*y
        return out
    C2=conv(C1,C1)          # len19 (s<=18)
    C4=conv(C2,C2)          # len37 (K<=36)
    C8=conv(C4,C4)          # len73 (K<=72)
    def cum(c): 
        out=[0]
        for x in c: out.append(out[-1]+x)
        return out
    return dict(C1=C1,C2=C2,C4=C4,C8=C8,cum2=cum(C2),cum4=cum(C4),cum8=cum(C8))

def _pair_offsets(C1,C2):
    """pair_off[k0][s] = sum_{k0'<k0, k1'=s-k0' in [0,9]} C1[k0']C1[k1']; quad_off[s01][K] similar with C2."""
    po=np.zeros((10,19),dtype=np.int64)
    for s in range(19):
        acc=0
        for k0 in range(10):
            po[k0,s]=acc
            k1=s-k0
            if 0<=k1<=9: acc+=C1[k0]*C1[k1]
    qo=np.zeros((37,18),dtype=np.uint64)
    for K in range(18):
        acc=0
        for s01 in range(37):
            qo[s01,K]=acc
            s23=K-s01
            if 0<=s23<37: acc+=C2[s01]*C2[s23]
    return po,qo

def pack4(ranks_w,ks,tab,offs):
    """ranks_w [G,4] int64 within-shell ranks; ks [G,4]. Returns uint64 [G]. Requires sum ks<=16 (or valid K=17 partial)."""
    C1,C2,cum4=tab['C1'],tab['C2'],tab['cum4']
    po,qo=_pair_offsets(C1,C2)
    k0,k1,k2,k3=[ks[:,i] for i in range(4)]
    r0,r1,r2,r3=[ranks_w[:,i] for i in range(4)]
    s01=k0+k1; s23=k2+k3
    C1a=np.array(C1,dtype=np.uint64); C2a=np.array(C2,dtype=np.uint64)
    idx01=po[k0,s01].astype(np.uint64)+r0.astype(np.uint64)*C1a[k1]+r1.astype(np.uint64)
    idx23=po[k2,s23].astype(np.uint64)+r2.astype(np.uint64)*C1a[k3]+r3.astype(np.uint64)
    K=s01+s23
    cum4a=np.array([min(c,(1<<64)-1) for c in cum4],dtype=np.uint64)
    rank=cum4a[K]+qo[s01,K].astype(np.uint64)+idx01*C2a[s23]+idx23
    return rank

def unpack4(u,tab,offs):
    """uint64 [G] -> (ranks_w [G,4] int64, ks [G,4] int64)."""
    C1,C2,cum4=tab['C1'],tab['C2'],tab['cum4']
    po,qo=_pair_offsets(C1,C2)
    C1a=np.array(C1,dtype=np.uint64); C2a=np.array(C2,dtype=np.uint64)
    cum4a=np.array([min(c,(1<<64)-1) for c in cum4],dtype=np.uint64)
    K=np.searchsorted(cum4a,u,side='right')-1
    K=np.clip(K,0,36)
    rem=u-cum4a[K]
    G=len(u); ks=np.zeros((G,4),dtype=np.int64); ranks=np.zeros((G,4),dtype=np.int64)
    # per K: find s01 via quad cum (qo[s, K] cumulative over s of C2[s]C2[K-s])
    for Kv in range(37):
        mask=K==Kv
        if not mask.any(): continue
        # cum over s01
        cums=np.zeros(38,dtype=np.uint64)
        for s01 in range(37):
            cums[s01+1]=cums[s01]+(C2a[s01]*C2a[Kv-s01] if 0<=Kv-s01<37 else np.uint64(0))
        s01s=np.searchsorted(cums,rem[mask],side='right')-1
        s01s=np.clip(s01s,0,36)
        remm=rem[mask]-cums[s01s]
        s23=Kv-s01s
        idx01=remm//C2a[s23]; idx23=remm%C2a[s23]
        # unpack pairs
        for half,(s_arr,idx_arr) in enumerate([(s01s,idx01),(s23,idx23)]):
            # pair cum per s: po[k0,s] offsets; find k0 by searchsorted on po[:,s] per distinct s
            k0s=np.zeros(len(s_arr),dtype=np.int64)
            for sv in range(19):
                m2=s_arr==sv
                if not m2.any(): continue
                # cum over k0: po[k0,sv] is offset; boundaries po[k0+1,sv] (po[9] + C1[9]C1[sv-9])
                bounds=[int(po[k0,sv]) for k0 in range(10)]+[int(po[9,sv])+(C1[9]*C1[sv-9] if 0<=sv-9<=9 else 0)]
                k0s[m2]=np.searchsorted(np.array(bounds,dtype=np.int64),idx_arr[m2].astype(np.int64),side='right')-1
            k0s=np.clip(k0s,0,9); k1s=s_arr-k0s
            rem2=idx_arr.astype(np.int64)-po[k0s,s_arr]
            r0=rem2//np.array(C1,dtype=np.int64)[k1s]; r1=rem2%np.array(C1,dtype=np.int64)[k1s]
            base=half*2
            ks[np.where(mask)[0],base]=k0s; ks[np.where(mask)[0],base+1]=k1s
            ranks[np.where(mask)[0],base]=r0; ranks[np.where(mask)[0],base+1]=r1
    return ranks,ks

def shell_clip_encode78(Xg,Delta,Smax):
    """Xg [...,B,8] -> v with per-block k<=9 and group sum k <= Smax/2 (Smax in norm^2 units)."""
    v=q_e8(Xg/Delta)
    scale=torch.ones(Xg.shape[:-1],device=Xg.device)
    Kmax=Smax/2.0
    for _ in range(40):
        norm2=(v**2).sum(-1)
        kn=norm2/2.0
        gsum=kn.sum(-1,keepdim=True)
        bad_g=gsum>Kmax
        bad_b=kn>9
        if not bool(bad_g.any()) and not bool(bad_b.any()): break
        f=torch.ones_like(norm2)
        f=torch.where(bad_b,torch.sqrt(18.0/norm2.clamp_min(1e-30))*0.999,f)
        gf=torch.sqrt(torch.clamp(torch.tensor(Kmax,device=Xg.device)/gsum.clamp_min(1e-30),max=1.0))
        f=torch.where(bad_g,torch.minimum(f,gf*0.999),f)
        scale=scale*f
        v=q_e8(Xg*scale.unsqueeze(-1)/Delta)
    return v

# ---------- Sphere8: Python-int exact pack/unpack (pair-of-quads joint enumeration) ----------
def _pair_rank_py(k0,r0,k1,r1,tab):
    C1=tab['C1']; s=k0+k1
    off=0
    for kk in range(k0):
        k1b=s-kk
        if 0<=k1b<=9: off+=C1[kk]*C1[k1b]
    return s, off + r0*C1[k1] + r1
def _quad_within_py(k4,r4,tab):
    """k4,r4: 4-tuples (lists). Returns (s01,idx01,s23,idx23,K,rank_within_K)."""
    C2=tab['C2']
    s01,i01=_pair_rank_py(k4[0],r4[0],k4[1],r4[1],tab)
    s23,i23=_pair_rank_py(k4[2],r4[2],k4[3],r4[3],tab)
    K=s01+s23
    off=0
    for s in range(s01):
        s2=K-s
        if 0<=s2<len(C2): off+=C2[s]*C2[s2]
    return s01,i01,s23,i23,K,off+i01*C2[s23]+i23
def pack8_py(ranks_w,ks,tab):
    """ranks_w,ks: lists of lists [G,8] python ints. Returns (hi np.uint64, lo np.uint64)."""
    C4=tab['C4']; cum8=tab['cum8']
    G=len(ks); hi_bytes=bytearray(); lo_bytes=bytearray()
    for gi in range(G):
        kk=ks[gi]; rr=ranks_w[gi]
        _,_,_,_,KL,rL=_quad_within_py(kk[:4],rr[:4],tab)
        _,_,_,_,KR,rR=_quad_within_py(kk[4:],rr[4:],tab)
        K=KL+KR
        off=0
        for s in range(KL):
            s2=K-s
            if 0<=s2<len(C4): off+=C4[s]*C4[s2]
        rank=cum8[K]+off+rL*C4[KR]+rR
        hi_bytes+=((rank>>64)&((1<<64)-1)).to_bytes(8,'little')
        lo_bytes+=(rank&((1<<64)-1)).to_bytes(8,'little')
    return np.frombuffer(bytes(hi_bytes),dtype=np.uint64).copy(),np.frombuffer(bytes(lo_bytes),dtype=np.uint64).copy()
def _pair_unpack_py(s,idx,tab):
    C1=tab['C1']
    bounds=[0]
    acc=0
    for k0 in range(10):
        k1=s-k0
        acc+=C1[k0]*C1[k1] if 0<=k1<=9 else 0
        bounds.append(acc)
    k0=bisect.bisect_right(bounds,idx)-1
    k0=max(0,min(9,k0)); k1=s-k0
    rem=idx-bounds[k0]
    return k0,rem//C1[k1],k1,rem%C1[k1]
def _quad_unpack_py(K,rankw,tab):
    C2=tab['C2']
    bounds=[0]; acc=0
    for s in range(len(C2)):
        s2=K-s
        acc+=C2[s]*C2[s2] if 0<=s2<len(C2) else 0
        bounds.append(acc)
    s01=bisect.bisect_right(bounds,rankw)-1
    rem=rankw-bounds[s01]; s23=K-s01
    i01=rem//C2[s23]; i23=rem%C2[s23]
    k0,r0,k1,r1=_pair_unpack_py(s01,i01,tab)
    k2,r2,k3,r3=_pair_unpack_py(s23,i23,tab)
    return [k0,k1,k2,k3],[r0,r1,r2,r3]
def unpack8_py(hi,lo,tab):
    C4=tab['C4']; cum8=tab['cum8']
    G=len(hi); ks=[[0]*8 for _ in range(G)]; ranks=[[0]*8 for _ in range(G)]
    for gi in range(G):
        rank=(int(hi[gi])<<64)|int(lo[gi])
        K=bisect.bisect_right(cum8,rank)-1
        rem=rank-cum8[K]
        bounds=[0]; acc=0
        for s in range(37):
            s2=K-s
            acc+=C4[s]*C4[s2] if 0<=s2<len(C4) else 0
            bounds.append(acc)
        KL=bisect.bisect_right(bounds,rem)-1
        KR=K-KL; rem2=rem-bounds[KL]
        rL=rem2//C4[KR]; rR=rem2%C4[KR]
        kk,rr=_quad_unpack_py(KL,rL,tab); ks[gi][:4]=kk; ranks[gi][:4]=rr
        kk,rr=_quad_unpack_py(KR,rR,tab); ks[gi][4:]=kk; ranks[gi][4:]=rr
    return np.array(ranks),np.array(ks)
