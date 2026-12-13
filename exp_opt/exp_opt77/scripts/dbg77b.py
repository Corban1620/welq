import sys,torch
sys.path[:0]=['../exp_opt77/scripts']
src=open('../exp_opt77/scripts/bakeoff77.py').read().split('def main')[0]
ns={}; exec(src,ns)
g=torch.Generator(device='cuda').manual_seed(0)
X=torch.randn(5000,16,generator=g,device='cuda').abs()
C=torch.randn(4096,16,generator=g,device='cuda').abs()
idx=ns['assign_chunked'](X,C.half())
ref=torch.cdist(X,C).argmin(1)
print('match frac',float((idx==ref).float().mean()))
# active fraction sanity: random init centroids, one assignment pass over 200k
X2=torch.randn(200000,16,generator=g,device='cuda').abs()
idx2=ns['assign_chunked'](X2,C.half())
print('active frac random init',float((torch.bincount(idx2,minlength=4096)>0).float().mean()))
idx2r=torch.cdist(X2[:20000],C).argmin(1)
print('active frac (20k, cdist check)',float((torch.bincount(idx2r,minlength=4096)>0).float().mean()))
