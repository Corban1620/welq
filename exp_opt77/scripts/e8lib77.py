"""E8 lattice utilities for exp77: shell enumeration, Conway-Sloane nearest-point decoder,
sorted LUT + rank hash lookup, shell counts (240*sigma_3), Pool4 bitfield packing helpers."""
import torch, numpy as np, math
DEV='cuda:0'

def enumerate_e8(max_norm2):
    """All E8 points with ||x||^2 <= max_norm2, sorted by (norm2, lex). Returns (pts fp32 [N,8] GPU, norm2 int64 CPU np)."""
    S2=int(round(max_norm2*4))  # sum of c2^2 where c2=2x
    cmax=int(math.isqrt(S2))
    vals=torch.arange(-cmax,cmax+1,device=DEV,dtype=torch.int16)
    pts=torch.zeros((1,0),device=DEV,dtype=torch.int16)
    sumsq=torch.zeros(1,device=DEV,dtype=torch.int32)
    for coord in range(8):
        n=pts.shape[0]
        pts=torch.cat([pts.repeat_interleave(len(vals),0), vals.repeat(n).unsqueeze(1)],dim=1)
        sumsq=(sumsq.repeat_interleave(len(vals))+vals.int().square().repeat(n))
        keep=sumsq<=S2
        pts=pts[keep]; sumsq=sumsq[keep]
    p=pts.cpu().numpy().astype(np.int16)
    all_even=(p%2==0).all(1); all_odd=(p%2!=0).all(1)
    parity=all_even|all_odd
    ssum=p.sum(1).astype(np.int32)
    keep=parity&(ssum%4==0)
    p=p[keep]
    n2=(p.astype(np.int32)**2).sum(1)//4
    order=np.lexsort((p[:,7],p[:,6],p[:,5],p[:,4],p[:,3],p[:,2],p[:,1],p[:,0],n2))
    p=p[order]; n2=n2[order]
    return torch.from_numpy(p.astype(np.float32)/2.0).to(DEV), n2

def shell_counts(kmax):
    """h[k] = #{E8 points with norm^2 = 2k} = 240*sigma_3(k), h[0]=1 (Python ints)."""
    h=[1]
    for k in range(1,kmax+1):
        s3=sum(d**3 for d in range(1,k+1) if k%d==0)
        h.append(240*s3)
    return h

def _q_d8(x):
    a=torch.round(x)
    s=a.sum(-1)
    odd=(s%2)!=0
    if not bool(odd.any()): return a
    frac=(x-a).abs()
    i=frac.argmax(-1)
    # flip rounding of coord i: move to the other nearest integer
    ai=a.gather(-1,i.unsqueeze(-1)).squeeze(-1)
    xi=x.gather(-1,i.unsqueeze(-1)).squeeze(-1)
    step=torch.where(xi>=ai,torch.ones_like(ai),-torch.ones_like(ai))
    a=a.clone(); a.scatter_(-1,i.unsqueeze(-1),(ai+step).unsqueeze(-1))
    a=torch.where(odd.unsqueeze(-1),a,torch.round(x))
    return a

def q_e8(x):
    """Conway-Sloane exact E8 nearest-point decoder (vectorized, last dim 8)."""
    c1=_q_d8(x)
    c2=_q_d8(x-0.5)+0.5
    d1=((x-c1)**2).sum(-1); d2=((x-c2)**2).sum(-1)
    return torch.where((d1<=d2).unsqueeze(-1),c1,c2)

class E8RankIndex:
    """Vectorized point->rank lookup into a norm-sorted LUT (pts fp32 GPU [N,8])."""
    def __init__(self,pts):
        self.pts=pts
        c2=np.round(pts.cpu().numpy()*2).astype(np.int16)
        self.keys_void=c2.view(np.void(c2.shape[1]*2)).ravel()
        self.lex_order=np.argsort(self.keys_void)
        self.sorted_keys=self.keys_void[self.lex_order]
    def lookup(self,q_pts):
        """q_pts fp32 [...,8] on GPU (values on E8 lattice). Returns (ranks int64 np, found bool np)."""
        c2=np.round(q_pts.detach().cpu().numpy()*2).astype(np.int16)
        shp=c2.shape[:-1]
        kv=c2.reshape(-1,8).view(np.void(16)).ravel()
        pos=np.searchsorted(self.sorted_keys,kv)
        pos_c=np.clip(pos,0,len(self.sorted_keys)-1)
        found=self.sorted_keys[pos_c]==kv
        ranks=self.lex_order[pos_c]
        return ranks.reshape(shp),found.reshape(shp)
