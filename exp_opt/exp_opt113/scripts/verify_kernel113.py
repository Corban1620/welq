"""exp113: direct Col256-Par-v5 engine-kernel parity vs decoded W (fp32 from packed checkpoint) on L0.q and L35.down."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load
from diag73 import DEV
from packed85 import decode_U85
from packed75 import signs
from codebooks110 import make_emit
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results')
def from_par(par_u32,ntr,N):
    a=par_u32.reshape(ntr,N//8,32,4)
    lo=(a&np.uint32(0xFFFF)).astype(np.uint64); hi=(a>>np.uint32(16)).astype(np.uint64)
    segs=np.empty((ntr,N//8,32,8),dtype=np.uint64); segs[...,0::2]=lo; segs[...,1::2]=hi
    S=segs.transpose(0,1,3,2).reshape(ntr,N,32)
    out=np.zeros((ntr*N,8),dtype=np.uint64)
    for l in range(32):
        ch=S[:,:,l].reshape(-1); bit=16*l; wi=bit//64; off=bit%64; out[:,wi]|=ch<<np.uint64(off)
    return out
def main():
    ck=torch.load(str(WORK/'welq_col256_v113.pt'),weights_only=False,map_location='cpu')
    encext=load(name='enc110ext',sources=[str(Path('../exp_opt110/scripts/enc110.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(Path('../exp_opt110/work/extbuildenc110')),verbose=False)
    ext=load(name='welqengine112',sources=[str(Path('../exp_opt112/scripts/welqengine112.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(Path('../exp_opt112/work/extbuildengine112')),verbose=False)
    emit_np,meta,_=make_emit('V2-L14-ICDF'); emit_t=torch.from_numpy(np.ascontiguousarray(emit_np)).to(DEV)
    lut=ck['icdf_lut_u32'].to(DEV).contiguous()
    dins={4096:torch.as_tensor(ck['sign_tables']['4096'],dtype=torch.float32,device=DEV).contiguous(),
          12288:torch.as_tensor(ck['sign_tables']['12288'],dtype=torch.float32,device=DEV).contiguous()}
    lf=open(RES/'verify_kernel113.jsonl','w'); lf.close(); lf=open(RES/'verify_kernel113.jsonl','a')
    for key in ['model.layers.0.self_attn.q_proj','model.layers.35.mlp.down_proj']:
        e=ck['matrices'][key]; M,N=int(e['rows']),int(e['cols']); Delta=float(e['Delta_star']); ntr=M//256
        par=e['packed_u4'].numpy().astype(np.uint32)
        wnp=from_par(par,ntr,N)
        words_t=torch.from_numpy(np.ascontiguousarray(wnp).view(np.int64)).to(DEV)
        P=torch.empty((ntr*N,256),dtype=torch.float32,device=DEV); encext.launch_decode_tiles(words_t,emit_t,P,4)
        V=(P*Delta).reshape(ntr,N,256).permute(0,2,1).reshape(M,N).contiguous()
        su_f=e['su'].float().to(DEV); sv_f=e['sv'].float().to(DEV)
        din=signs(N).float().to(DEV); dout=signs(M).float().to(DEV); onesN=torch.ones(N,device=DEV)
        Wf=decode_U85(V,su_f,sv_f,onesN,din,dout,4096,128)
        x=torch.randn(N,device=DEV)
        y_ref=Wf@x
        # engine kernel: prewht with din, colmat single-mat, epilogue
        xrot=torch.empty(N,device=DEV); ext.prewht(x,dins[N],xrot)
        if N==4096:
            W,SK,SF=8,16,0; partials=torch.empty((SK,M),device=DEV)
        else:
            W,SK,SF=8,32,0; partials=torch.empty((SK,M),device=DEV)
        su_sc=(e['su'].float().to(DEV)*Delta).contiguous()
        pack_t=torch.from_numpy(np.ascontiguousarray(par)).to(DEV)
        sv_t=sv_f.reshape(1,N).contiguous()
        ext.colmat(pack_t,su_sc,xrot,sv_t,dout,partials,M,N,W,SK,SF,ntr,ntr,lut)
        yk=torch.empty(M,device=DEV); ext.epilogue(partials,su_sc,dout,yk,M,SK)
        cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mx=float((yk-y_ref).abs().max())
        rec=dict(kind='kernel_parity',key=key,shape=[M,N],cos=cos,rel_L2=rel,maxdiff=mx,pass_cos=bool(cos>=0.999999),pass_rel=bool(rel<=1e-5))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
        # also compare against bf16 shard weight (for reference only: bf16 rounding rel ~2e-3 expected)
        del V,P,Wf,words_t; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('VERIFY_KERNEL113 DONE',flush=True)
if __name__=='__main__': main()
