"""Codec backend for WELQ multi-BPW compilers (native HIP Viterbi + decode)."""
from __future__ import annotations
import os, math
from pathlib import Path
import numpy as np, torch
from torch.utils.cpp_extension import load
ROOT=Path(__file__).resolve().parents[2]
from welq.codebooks.col256 import (cfg,make_emit,emit_to_half2_u32,emit_half2_to_torch,decode_torch)

_EXT={}
def get_viterbi_ext(build_dir=None):
    bd=Path(build_dir) if build_dir else Path(os.environ.get('WELQ_BUILD_DIR',str(ROOT/'exp_opt114'/'work'/'extbuild_viterbi')))
    bd.mkdir(parents=True,exist_ok=True)
    key=str(bd)
    if key not in _EXT:
        _EXT[key]=load(name='viterbi_col256',sources=[str(ROOT/'welq'/'kernels'/'viterbi_col256.hip')],
            extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(bd),verbose=False)
    return _EXT[key]

class Col256Codec:
    def __init__(self,bpw,L=None,n_lut=512,device='cuda:0',build_dir=None):
        self.bpw=round(float(bpw),1); self.c=cfg(self.bpw,L); self.k=self.c['k']; self.L=self.c['L']
        self.n_lut=int(n_lut); self.device=torch.device(device)
        self.emit,self.lut=make_emit(self.k,self.L,self.n_lut)
        self.emit_u32=emit_to_half2_u32(self.emit)
        self.emit_t=emit_half2_to_torch(self.emit_u32,self.device)
        self.lut_mag_t=torch.from_numpy(np.ascontiguousarray(self.lut).view(np.uint16).copy()).to(self.device)
        self.ext=get_viterbi_ext(build_dir)
        self.empty_w=torch.empty(0,dtype=torch.float32,device=self.device)
    @torch.no_grad()
    def encode_points(self,Xt,weights=None,words=None):
        B=int(Xt.shape[0]); k=self.k
        if words is None:
            words=torch.empty((B,2*k),dtype=torch.int64,device=self.device)
        Wt=weights if weights is not None else self.empty_w
        self.ext.launch_viterbi_multi(Xt.contiguous(),self.emit_t,Wt,words,k,self.L,1)
        P=torch.empty((B,256),dtype=torch.float32,device=self.device)
        self.ext.launch_decode_multi(words,self.emit_t,P,k,self.L)
        return P,words
    @torch.no_grad()
    def decode_words(self,words):
        B=int(words.shape[0]); P=torch.empty((B,256),dtype=torch.float32,device=self.device)
        self.ext.launch_decode_multi(words.contiguous(),self.emit_t,P,self.k,self.L)
        return P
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
