"""Codec backend for WELQ multi-BPW compilers (native HIP Viterbi + decode)."""
from __future__ import annotations
import os, math
from pathlib import Path
import numpy as np, torch
from torch.utils.cpp_extension import load
ROOT=Path(__file__).resolve().parents[2]
from welq.codebooks.col256 import (cfg,make_emit,emit_to_half2_u32,emit_half2_to_torch,decode_torch)

_EXT={}
_HIGH_BMM_WARMED=False
def _warm_high_bmm(device):
    """Pre-load rocBLAS/rocSOLVER kernels used by high-BPW ultra quantization."""
    global _HIGH_BMM_WARMED
    if _HIGH_BMM_WARMED:
        return
    try:
        dev=torch.device(device)
        if dev.type!='cuda':
            return
        _HIGH_BMM_WARMED=True
        # fast block-LDL path (N=4096) matmul + trailing rank-64 update
        a=torch.zeros((1,4032,64),device=dev)
        b=torch.zeros((1,64,64),device=dev)
        _=torch.matmul(a,b)
        out=torch.zeros((1,4032,4032),device=dev)
        torch.baddbmm(out,a,a.transpose(1,2),beta=1,alpha=-1,out=out)
        # BCD G update shape (E=16,M=768,K=16,N~4080)
        dq=torch.zeros((16,768,16),device=dev)
        hs=torch.zeros((16,16,4080),device=dev)
        gs=torch.zeros((16,768,4080),device=dev)
        torch.baddbmm(gs,dq,hs,beta=1,alpha=1,out=gs)
        # V-U @ H_rot pass gradient shape
        vm=torch.zeros((1,768,4096),device=dev)
        hm=torch.zeros((1,4096,4096),device=dev)
        _=torch.bmm(vm,hm)
        # iter0 baddbmm shapes
        tv=torch.zeros((16,768,64),device=dev)
        rr=torch.zeros((16,768,4096),device=dev)
        ll=torch.zeros((16,4096,64),device=dev)
        torch.baddbmm(tv,rr,ll,beta=1,alpha=1,out=tv)
        # lazy G-update bmm shape (E,16,K) @ (E,K,M) + strided slice add
        hb=torch.zeros((16,16,2048),device=dev)
        da=torch.zeros((16,2048,768),device=dev)
        lo=torch.bmm(hb,da)
        gs2=torch.zeros((16,768,4096),device=dev)
        gs2[:,:,2048:2064].add_(lo.transpose(1,2))
        # 64x64 cholesky batch
        eye=torch.eye(64,device=dev,dtype=torch.float32).expand(16,64,64).contiguous()
        _=torch.linalg.cholesky(eye)
        del a,b,out,dq,hs,gs,vm,hm,tv,rr,ll,eye,hb,da,lo,gs2
    except Exception:
        pass

def get_viterbi_ext(build_dir=None):
    bd=Path(build_dir) if build_dir else Path(os.environ.get('WELQ_BUILD_DIR',str(ROOT/'.welq_build'/'viterbi_col256')))
    bd.mkdir(parents=True,exist_ok=True)
    key=str(bd)
    if key not in _EXT:
        _EXT[key]=load(name='viterbi_col256',sources=[str(ROOT/'welq'/'kernels'/'viterbi_col256_151.hip')],
            extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(bd),verbose=False)
    return _EXT[key]

class Col256Codec:
    def __init__(self,bpw,L=None,n_lut=512,device='cuda:0',build_dir=None,tb_mode=0,Kc=1,T=128):
        self.bpw=round(float(bpw),2); self.c=cfg(self.bpw,L)
        self.k=self.c['k']; self.k_alt=int(self.c.get('k_alt',0)); self.k0=self.k; self.k1=self.k_alt
        self.L=self.c['L']; self.T=int(T); self.tb_mode=int(tb_mode); self.Kc=int(Kc)
        self.fractional=bool(self.k1>0)
        self.n_lut=int(n_lut); self.device=torch.device(device)
        kmax=max(self.k0,self.k1)
        self.emit,self.lut=make_emit(kmax,self.L,self.n_lut)
        self.emit_u32=emit_to_half2_u32(self.emit)
        self.emit_t=emit_half2_to_torch(self.emit_u32,self.device)
        self.lut_mag_t=torch.from_numpy(np.ascontiguousarray(self.lut).view(np.uint16).copy()).to(self.device)
        self.ext=get_viterbi_ext(build_dir)
        self.empty_w=torch.empty(0,dtype=torch.float32,device=self.device)
        self.empty_s=torch.empty(0,dtype=torch.int32,device=self.device)
        self.NW=int(self.c['words_per_tile']) if self.T==128 else ((self.T*self.k0+63)//64 if self.k1==0 else ((self.T//2)*(self.k0+self.k1)+63)//64)
        self.emit_g=None
        self.emit2_g=None
        self.logn=int(round(math.log2(int(self.n_lut))))
        if self.k0>=7:
            _warm_high_bmm(self.device)
        if (self.T==128 and self.k1==0 and self.k0<=8 and self.L>=self.k0
                and hasattr(self.ext,'launch_viterbi_mode_g4')):
            S=1<<self.L; self.emit_g=self.emit_t.reshape(S,(1<<self.k0)//4,4).transpose(0,1).contiguous()
            if self.k0>=7:
                e16=self.emit.astype(np.float16)
                sq=(e16.astype(np.float32)**2).astype(np.float16).view(np.uint16)
                sq_u32=(sq[:,0].astype(np.uint32)|(sq[:,1].astype(np.uint32)<<np.uint32(16)))
                sq_t=torch.from_numpy(np.ascontiguousarray(sq_u32)).to(self.device)
                self.emit2_g=sq_t.reshape(S,(1<<self.k0)//4,4).transpose(0,1).contiguous()
    @torch.no_grad()
    def encode_points_ext(self,Xt,weights=None,words=None,tb_mode=None,Kc=None):
        B=int(Xt.shape[0]); tb=self.tb_mode if tb_mode is None else int(tb_mode)
        kc=self.Kc if Kc is None else int(Kc)
        if words is None:
            words=torch.empty((B,self.NW),dtype=torch.int64,device=self.device)
        Wt=weights if weights is not None else self.empty_w
        starts=torch.zeros((B,),dtype=torch.int32,device=self.device) if tb==1 else self.empty_s
        if self.emit_g is not None:
            if self.k0>=7 and self.emit2_g is not None:
                self.ext.launch_viterbi_mode_g4(Xt.contiguous(),self.emit_t,self.emit_g,self.emit2_g,
                                                Wt,words,starts,self.k0,self.k1,self.L,self.T,tb,kc,self.logn)
            else:
                self.ext.launch_viterbi_mode_g4(Xt.contiguous(),self.emit_t,self.emit_g,Wt,words,
                                                starts,self.k0,self.k1,self.L,self.T,tb,kc)
        else:
            self.ext.launch_viterbi_mode(Xt.contiguous(),self.emit_t,Wt,words,
                                         starts,self.k0,self.k1,self.L,self.T,tb,kc)
        P=self.decode_words(words,start_states=starts if tb==1 else None,tb_mode=tb)
        return P,words,starts
    @torch.no_grad()
    def encode_points(self,Xt,weights=None,words=None):
        P,w,_=self.encode_points_ext(Xt,weights,words)
        return P,w
    @torch.no_grad()
    def decode_words(self,words,start_states=None,tb_mode=None):
        B=int(words.shape[0]); P=torch.empty((B,256),dtype=torch.float32,device=self.device)
        tb=self.tb_mode if tb_mode is None else int(tb_mode)
        st=start_states if start_states is not None else self.empty_s
        self.ext.launch_decode_multi2(words.contiguous(),self.emit_t,P,st,
                                      self.k0,self.k1,self.L,self.T,tb)
        return P
    @torch.no_grad()
    def pack_words_gpu(self,words_flat):
        """Pack codec words [B, N, 2k] on GPU -> uint32 [B, N/8, 32, k]."""
        return self.ext.pack_col256_words(words_flat.contiguous(),self.k0,int(words_flat.shape[1]))

    @torch.no_grad()
    def rms_rel_batch(self,W_hat,W_ref):
        return self.ext.rms_rel_batch(W_hat.contiguous(),W_ref.contiguous())

    def has_quant_helpers(self):
        return all(hasattr(self.ext,n) for n in ('pack_col256_words','rms_rel_batch','bcd_prep_xt','bcd_prep_dq','bcd_row_update','iter0_prep_xt','iter0_update'))

    @torch.no_grad()
    def encode_tiles(self,Xt,Delta,weights=None):
        P,w=self.encode_points((Xt/Delta).contiguous(),weights)
        return P*Delta,w
    @torch.no_grad()
    def encode_cols(self,Ycols,su2,Delta):
        one_dim=(Ycols.ndim==1)
        if one_dim: Ycols=Ycols.unsqueeze(1)
        M,B=Ycols.shape; nt=M//256
        Xt=(Ycols/Delta).permute(1,0).reshape(-1,256).contiguous()
        Wt=su2.reshape(nt,256).repeat(B,1).contiguous() if su2 is not None else None
        P,w=self.encode_points(Xt,Wt)
        out=(P*Delta).reshape(B,nt,256).permute(1,0,2).reshape(M,B)
        return (out[:,0] if one_dim else out),w
