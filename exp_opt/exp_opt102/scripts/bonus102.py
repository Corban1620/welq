"""Bonus diagnostic: per-16-weight 4-bit group scale (2.25bpw) Euclidean SQNR on L1q/L1down V-blocks vs Sym8-1024-HT plain."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from fastcore.pack import unpack8_fast, CodecGPU
from quant102 import encode_unit102, CB102
RES=Path('../exp_opt102/results')
def main():
    lf=open(RES/'bonus102.jsonl','a')
    cg=CodecGPU()
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    scales16=torch.tensor(0.55*((2.0/0.55)**(np.arange(16)/15.0)),dtype=torch.float32,device='cuda:0')
    for key in ['model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj']:
        pu=ckpt['matrices'][key]['packed_u64']; M=int(pu.shape[0]); ng=int(pu.shape[1]); N=ng*64
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw,k=unpack8_fast(hi,lo)
        V=cg.decode(torch.from_numpy(k.reshape(-1)).to('cuda:0'),torch.from_numpy(rw.reshape(-1)).to('cuda:0')).reshape(M,N).float()
        Xb=V.reshape(-1,8)[::4]  # subsample blocks
        # plain Sym1024HT beta sweep
        best=None
        for beta in np.exp(np.linspace(np.log(0.3),np.log(1.6),13)):
            P,c,s=encode_unit102(Xb/float(beta),'Sym8-1024-HT')
            mse=float(((Xb-P*float(beta))**2).mean())
            if best is None or mse<best[0]: best=(mse,float(beta))
        sq_plain=10*np.log10(float((Xb**2).mean())/best[0])
        # per-16-weight scale: groups of 2 blocks; try 16 scales per group on subsample groups (vectorized over scales)
        Xg=Xb.reshape(-1,2,8)
        best_sse=torch.full((Xg.shape[0],),float('inf'),device='cuda:0')
        for si in range(16):
            gs=float(scales16[si])
            P,c,s=encode_unit102((Xg/gs).reshape(-1,8)/best[1],'Sym8-1024-HT')
            Vh=(P.reshape(Xg.shape)*gs*best[1])
            sse=((Xg-Vh)**2).sum(dim=(1,2))
            best_sse=torch.minimum(best_sse,sse)
        mse16=float(best_sse.mean()/16)
        sq16=10*np.log10(float((Xb**2).mean())/mse16)
        rec=dict(kind='bonus',key=key,sq_plain_1024HT=round(float(sq_plain),3),sq_per16scale_4bit=round(float(sq16),3),gain_db=round(float(sq16-sq_plain),3),bpw_note='plain 2.0063 vs +16w-scale 2.25')
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
        del V,Xb,Xg,P; torch.cuda.empty_cache()
    lf.close(); print('BONUS DONE',flush=True)
if __name__=='__main__': main()
