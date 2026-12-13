"""K17_sub exact solver-enforced packing (exp80): allowed shell-17 tuples fitting uint64 remainder."""
import torch, numpy as np, bisect
from sphere79 import dp_tables79, pack4_79, unpack4_79, sigma3

def build_k17sub():
    counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
    tab=dp_tables79(counts)
    cum4=tab['cum4']; C4=tab['C4']
    R17=(1<<64)-cum4[17]  # capacity for shell 17 (cum4[17] = sum_{K<=16})
    tuples=[]
    for k0 in range(18):
        for k1 in range(18-k0):
            for k2 in range(18-k0-k1):
                k3=17-k0-k1-k2
                tuples.append((k0,k1,k2,k3))
    assert len(tuples)==1140
    def cnt(t):
        c=1
        for ki in t: c*=int(counts[ki])
        return c
    tuples.sort(key=lambda t:(sum(x*x for x in t),max(t),t))
    allowed=[]; offsets=[]; used=0
    for t in tuples:
        c=cnt(t)
        if used+c<=R17:
            allowed.append(t); offsets.append(used); used+=c
    # GPU allowed mask [18,18,18] indexed (k0,k1,k2), only meaningful when sum<=17
    AL=np.zeros((18,18,18),dtype=bool)
    for (k0,k1,k2,k3) in allowed: AL[k0,k1,k2]=True
    return dict(counts=counts,tab=tab,R17=R17,used=used,allowed=allowed,offsets=offsets,
                ALLOWED_GPU=torch.from_numpy(AL).to('cuda:0'),
                frac_states=used/max(C4[17],1),cum4_17=cum4[17],C4_17=C4[17])

def pack4_80(ranks_w,ks,sub):
    """ranks_w,ks [G,4] int64. Groups with sum<=16 use exp79 pack; sum==17 use K17_sub offsets."""
    tab=sub['tab']; counts=sub['counts']
    u=pack4_79(ranks_w,ks,tab)  # valid for sum<=16; sum==17 computed below (overwrites)
    K=ks.sum(1)
    idx17=np.where(K==17)[0]
    if len(idx17):
        off_map={t:i for i,t in enumerate(sub['allowed'])}
        offs=np.array(sub['offsets'],dtype=np.uint64)
        cum17=np.uint64(sub['cum4_17'])
        for gi in idx17:
            t=tuple(int(x) for x in ks[gi])
            if t not in off_map: raise ValueError(f'tuple {t} not in ALLOWED_K17')
            r=ranks_w[gi]
            within=((int(r[0])*int(counts[t[1]])+int(r[1]))*int(counts[t[2]])+int(r[2]))*int(counts[t[3]])+int(r[3])
            u[gi]=cum17+np.uint64(sub['offsets'][off_map[t]])+np.uint64(within)
    return u

def unpack4_80(u,tab,sub):
    counts=sub['counts']
    cum4_17=sub['cum4_17']
    ranks=np.zeros((len(u),4),dtype=np.int64); ks=np.zeros((len(u),4),dtype=np.int64)
    is17=u>=np.uint64(cum4_17)
    if (~is17).any():
        r16,k16=unpack4_79(u[~is17],tab)
        ranks[~is17]=r16; ks[~is17]=k16
    if is17.any():
        offs=sub['offsets']; allowed=sub['allowed']
        cum_offs=np.array([0]+[offs[i]+0 for i in range(len(offs))],dtype=object)
        # cumulative ends:
        ends=[]
        for i,t in enumerate(allowed):
            c=1
            for ki in t: c*=int(counts[ki])
            ends.append(offs[i]+c)
        ends=np.array(ends,dtype=object)
        for gi in np.where(is17)[0]:
            rem=int(u[gi])-cum4_17
            ti=bisect.bisect_right(ends,rem)
            t=allowed[ti]; rem2=rem-offs[ti]
            r3=rem2%int(counts[t[3]]); rem2//=int(counts[t[3]])
            r2=rem2%int(counts[t[2]]); rem2//=int(counts[t[2]])
            r1=rem2%int(counts[t[1]]); r0=rem2//int(counts[t[1]])
            ks[gi]=t; ranks[gi]=[r0,r1,r2,r3]
    return ranks,ks
