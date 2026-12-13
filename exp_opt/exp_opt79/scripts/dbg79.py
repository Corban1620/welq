import sys,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt77/scripts']
import numpy as np, itertools
from sphere79 import LeaderCoder
coder=LeaderCoder(17)
# perm rank/unrank inverse test on random leader multisets
rng=np.random.default_rng(0)
for trial in range(6):
    leader=np.sort(rng.integers(0,5,size=8))[::-1]
    vals=np.unique(leader); cnt0=np.array([(leader==v).sum() for v in vals])
    seqs=np.stack([rng.permutation(leader) for _ in range(200)])
    r=coder._perm_rank(seqs,vals,cnt0)
    back=coder._perm_unrank(vals,cnt0,r)
    print('perm trial',trial,'leader',leader,'ok',bool((back==seqs).all()),'maxrank',r.max())
# int orbit test: leader b=[2,2,0,0,0,0,0,0] -> points +-1 at two positions
pts=[]
for i,j in itertools.combinations(range(8),2):
    for si in (1,-1):
        for sj in (1,-1):
            v=np.zeros(8); v[i]=si; v[j]=sj; pts.append(v)
V=np.array(pts,dtype=np.float32)
ks,rw=coder.encode(V); V2=coder.decode(ks,rw)
print('int orbit k=1: n',len(V),'ks set',set(ks.tolist()),'exact',float((V2==V).all(1).mean()))
bad=np.where(~(V2==V).all(1))[0][:5]
for i in bad: print(' bad',V[i],'->',V2[i],'k,rw',ks[i],rw[i])
# half orbit: (±.5)^8 even minus
pts=[]
for signs in itertools.product([0.5,-0.5],repeat=8):
    if sum(1 for s in signs if s<0)%2==0: pts.append(signs)
V=np.array(pts,dtype=np.float32)
ks,rw=coder.encode(V); V2=coder.decode(ks,rw)
print('half orbit k=1: n',len(V),'ks set',set(ks.tolist()),'exact',float((V2==V).all(1).mean()))
bad=np.where(~(V2==V).all(1))[0][:5]
for i in bad: print(' bad',V[i],'->',V2[i],'k,rw',ks[i],rw[i])
