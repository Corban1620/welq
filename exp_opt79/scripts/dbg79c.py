import sys,torch
sys.path[:0]=['../exp_opt79/scripts']
import numpy as np
from sphere79 import LeaderCoder
coder=LeaderCoder(17)
leader=np.array([5,5,3,1,1,1,1,1])
vals=np.unique(leader); cnt0=np.array([(leader==v).sum() for v in vals])
seq=np.array([[5,1,1,1,3,5,1,1]])
r=coder._perm_rank(seq,vals,cnt0)
back=coder._perm_unrank(vals,cnt0,r)
print('vals',vals,'cnt0',cnt0,'rank',r,'back',back,'ok',bool((back==seq).all()))
# exhaustive check for this leader: all distinct perms
import itertools
perms=set(itertools.permutations(leader.tolist()))
seqs=np.array(list(perms))
r=coder._perm_rank(seqs,vals,cnt0)
back=coder._perm_unrank(vals,cnt0,r)
print('exhaustive n',len(seqs),'ok frac',float((back==seqs).all(1).mean()),'rank range',r.min(),r.max(),'unique ranks',len(set(r.tolist())))
