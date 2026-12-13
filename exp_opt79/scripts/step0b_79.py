import sys,os,json,math,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, DEV
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
@torch.no_grad()
def exp77_clip(Xg,Delta,Smax):
    """Exact copy of exp77 bakeoff77b.shell_clip_encode procedure."""
    v=q_e8(Xg/Delta)
    for _ in range(6):
        s=(v**2).sum(dim=(-1,-2)); bad=s>Smax
        if not bool(bad.any()): break
        alpha=torch.sqrt(torch.clamp(torch.tensor(float(Smax),device=DEV)/s.clamp_min(1e-30),max=1.0))
        Xs=Xg.clone(); Xs[bad]=Xg[bad]*alpha[bad].view(-1,1,1)
        v2=q_e8(Xs/Delta); v=torch.where(bad.view(-1,1,1),v2,v)
    return v
g=torch.Generator().manual_seed(123)
G_test=torch.randn(4096,4096,generator=g).to(DEV)
gg=torch.Generator(device='cuda').manual_seed(555)
Xtr=torch.randn(200000,32,generator=gg,device=DEV).reshape(-1,4,8)
Xte=G_test.reshape(-1,32).reshape(-1,4,8)
best=None
for Delta in np.geomspace(0.3,1.8,22):
    v=exp77_clip(Xtr,float(Delta),32)
    Q=(v*float(Delta)).reshape(200000,32); X=Xtr.reshape(200000,32)
    beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
    if best is None or mse<best[0]: best=(mse,float(Delta),beta)
_,Delta,beta=best
v=exp77_clip(Xte,Delta,32)
kn=(v**2).sum(-1)/2.0
viol_g=float((kn.sum(1)>16).float().mean()); viol_b=float((kn>9).float().mean())
Q=(v*Delta*beta).reshape(-1,32)
m=metrics(G_test.reshape(-1,32),Q)
print('L4_exp77proc',dict(delta=round(Delta,4),beta=round(beta,4),group_viol=round(viol_g,4),block_viol=round(viol_b,4),max_groupk=float(kn.sum(1).max()),**m))
# also Sphere8 exp77 proc
gg8=torch.Generator(device='cuda').manual_seed(563)
Xtr8=torch.randn(200000,64,generator=gg8,device=DEV).reshape(-1,8,8)
Xte8=G_test.reshape(-1,64).reshape(-1,8,8)
best=None
for Delta in np.geomspace(0.3,1.8,22):
    v=exp77_clip(Xtr8,float(Delta),64)
    Q=(v*float(Delta)).reshape(200000,64); X=Xtr8.reshape(200000,64)
    beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
    if best is None or mse<best[0]: best=(mse,float(Delta),beta)
_,Delta,beta=best
v=exp77_clip(Xte8,Delta,64)
kn=(v**2).sum(-1)/2.0
print('L4_Sphere8_exp77proc',dict(delta=round(Delta,4),beta=round(beta,4),group_viol=round(float((kn.sum(1)>32).float().mean()),4),block_viol=round(float((kn>9).float().mean()),4),**metrics(G_test.reshape(-1,64),(v*Delta*beta).reshape(-1,64))))
