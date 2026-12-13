import sys,torch
sys.path[:0]=['../exp_opt77/scripts']
import importlib.util
spec=importlib.util.spec_from_file_location('bk','../exp_opt77/scripts/bakeoff77.py')
# don't exec main; just import functions by reading file up to main def
src=open('../exp_opt77/scripts/bakeoff77.py').read().split('def main')[0]
ns={}
exec(src,ns)
d=torch.load('../exp_opt77/work/E8_exact.pt',weights_only=False)
print('saved',d['which'],d['C'].shape,d['C'].dtype)
Cinit=(d['C'].float()*d['delta']).half().cuda()
X=torch.randn(1000,8,device='cuda')
print('X',X.shape,'C',Cinit.shape)
idx=ns['assign_chunked'](X,Cinit)
print('idx',idx.shape,idx[:5])
