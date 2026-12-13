import sys,os,json,torch
sys.path[:0]=['../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, SRC, DEV
from packed74 import iter0_packed, decode_engine, _derived, HB
from cslq import quantize as CQ
from fastbcd66 import build_balanced_ivf
import packed74 as P74
KEY='model.layers.1.self_attn.k_proj'
def main():
    grams=torch.load('../exp_opt74/work/grams74.pt',weights_only=False)
    Hc=grams[KEY]['Hcal']; He=grams[KEY]['Heval']
    C=S8.prepare_codebook(DEV); Cf=C.float()
    Whf=get_w(SRC,KEY).float(); Wt=Whf.T.contiguous()
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    W0,pk0,info=iter0_packed(Wt,Hc,C,base.get(KEY,9e9))
    print('iter0 info',info)
    k,n=Wt.shape
    A_r,s_c,C_tgt,hdiag,Mc=P74._derived(Wt,Hc,pk0['su2'],pk0['sv2'],pk0['Dc'],pk0['din'],pk0['dout'])
    # decode(C_tgt) vs Wt: decode via phi identity: Wt_dec = phi(C_tgt - C_tgt)+Wt trivial; instead direct decode_engine on quantized C_tgt? Use linear decode function on arbitrary matrix:
    def decode_mat(M):
        y=CQ.preapply_had(M,0); y=y*pk0['su2'].to(DEV)[:,None]; y=y*pk0['din'].to(DEV)[:,None]
        y=CQ.preapply_had(y,1); y=y*pk0['sv2'].to(DEV)[None,:]; y=y*pk0['dout'].to(DEV)[None,:]
        if pk0['Dc'] is not None: y=y/pk0['Dc'].to(DEV)[:,None]
        return y
    print('decode(C_tgt) vs Wt maxd',float((decode_mat(C_tgt)-Wt.to(DEV)).abs().max()))
    idx0=pk0['idx'].to(DEV)
    C_cur=Cf[idx0.reshape(-1)].reshape(k,n)
    def phi(D):
        y=CQ.preapply_had(D,0); y=CQ.preapply_had(y,1); return A_r[:,None]*y*s_c[None,:]
    print('phi(Delta)+Wt vs decode_mat(C_cur) maxd',float(((Wt.to(DEV)+phi(C_cur-C_tgt))-decode_mat(C_cur)).abs().max()))
    print('decode(idx0) vs W0iter0 maxd',float((decode_mat(C_cur)-W0.to(DEV)).abs().max()))
    # quad check single block
    torch.manual_seed(0)
    r0,jj0=100,37
    delta=torch.zeros(k,n,device=DEV); dv=torch.randn(8,device=DEV)*0.05
    delta[r0,jj0*8:jj0*8+8]=dv
    U=phi(delta); quad_true=float((U*(Hc.to(DEV)@U)).sum())
    quad_pred=float(hdiag[r0]*((dv@Mc[jj0])*dv).sum())
    print('quad true',quad_true,'pred',quad_pred)
    # gradient check: J(C) via phi, G=2phi*(H phi(Delta)); finite diff on one element
    E=phi(C_cur-C_tgt); HE=Hc.to(DEV)@E
    Y=HE*(A_r[:,None]*s_c[None,:]); Y=CQ.preapply_had(Y,1); G=2*CQ.preapply_had(Y,0)
    eps=1e-3
    def Jof(D):
        e=phi(D); return float((e*(Hc.to(DEV)@e)).sum())
    Dp=(C_cur-C_tgt).clone(); Dp[r0,jj0*8+3]+=eps
    Dm=(C_cur-C_tgt).clone(); Dm[r0,jj0*8+3]-=eps
    fd=(Jof(Dp)-Jof(Dm))/(2*eps)
    print('grad fd',fd,'G',float(G[r0,jj0*8+3]))
    # dJ exactness for a candidate change at (r0,jj0): pick cand = nearest to C_cur+step
    cur=C_cur[r0,jj0*8:jj0*8+8].clone()
    dvec=(torch.randn(8,device=DEV)*0.03)
    D2=(C_cur-C_tgt).clone(); D2[r0,jj0*8:jj0*8+8]+=dvec
    dJ_true=Jof(D2)-Jof(C_cur-C_tgt)
    dJ_pred=float(hdiag[r0]*((dvec@Mc[jj0])*dvec).sum()+(dvec*G[r0,jj0*8:jj0*8+8]).sum())
    print('dJ true',dJ_true,'pred',dJ_pred)
if __name__=='__main__': main()
