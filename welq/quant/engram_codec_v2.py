"""exp124 WELQ-Engram-v2 66 B/row (4.125 bpw) codecs: Had128+E8-4bpw, Had128+D4-4bpw,
and Had128+V2-Trellis-4bpw (L=4/6, TB_circ). Exact 64 B payload + fp16 row scale."""
from __future__ import annotations
import math, time, os
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
_DEV = 'cuda:0'

def had128_torch(device='cuda:0', dtype=torch.float32):
    h=torch.ones((1,1),dtype=torch.float32)
    while h.shape[0]<128:
        h=torch.cat([torch.cat([h,h],0),torch.cat([h,-h],0)],1)
    return (h/math.sqrt(128.0)).to(device=device,dtype=dtype)

_NP_H = None
def had128_np():
    global _NP_H
    if _NP_H is None:
        h=np.ones((1,1),dtype=np.float32)
        while h.shape[0]<128:
            h=np.block([[h,h],[h,-h]])
        _NP_H=(h/math.sqrt(128.0)).astype(np.float32)
    return _NP_H

def _scale_bits(s_f16):
    return s_f16.contiguous().view(torch.uint16)

def _nearest_D_dims(z, dims):
    """Exact nearest D_dims lattice point (integer coords with even sum) to z[...,dims]."""
    n = torch.round(z)
    par = (n.sum(-1).to(torch.int64) & 1) != 0
    diff = z - n
    idx = diff.abs().argmin(-1)
    dsel = diff.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    delta = torch.where(dsel >= 0, torch.ones_like(dsel), -torch.ones_like(dsel))
    n2 = n.clone()
    if par.any():
        # scatter add only where odd parity (zero delta otherwise)
        add = torch.where(par, delta, torch.zeros_like(delta))
        n2.scatter_add_(-1, idx.unsqueeze(-1), add.unsqueeze(-1))
    sse = (z - n2).square().sum(-1)
    return n2, sse

class E8Codec:
    """Had128 + exact Conway-Sloane E8 lattice VQ, 4 bits/dim, 32 bits/8D block."""
    name='Had128+E8-4bpw'; bytes_per_row=66; payload_bytes=64; payload_dtype='uint8'
    def __init__(self, device='cuda:0', scale_mult=0.40, ls_refine=True, refine_passes=0):
        self.device=torch.device(device); self.scale_mult=float(scale_mult); self.ls_refine=bool(ls_refine)
        self.refine_passes=int(refine_passes)
        self.H=had128_torch(device, torch.float32)
        self.Hn=had128_np()
    def _encode_z(self, y, s):
        """y [N,128] float32 rotated; s [N] float32 positive. Returns codes uint8 [N,64], xhat [N,128] lattice coords."""
        N=y.shape[0]; z=(y/s[:,None]).reshape(N,16,8)
        n_int,sse_i=_nearest_D_dims(z,8)
        n_haf,sse_h=_nearest_D_dims(z-0.5,8)
        x_h=n_haf+0.5
        use_h=sse_h < sse_i
        x=torch.where(use_h[...,None], x_h, n_int)
        # map E8 point to 8 nibbles q: parity even->half (q=x+7.5); odd->int (q=x+8 except q7=x7+9)
        qh=x+7.5
        qi=x+8.0
        qi7=x[...,7]+9.0
        qi=torch.cat([qi[...,:7],qi7[...,None]],-1)
        q=torch.where(use_h[...,None], qh, qi)
        q=q.round().to(torch.int64)
        # clamp into 0..15 (range fallback; negligible for Gaussian)
        q=q.clamp(0,15)
        # decode back from q exactly (handles any clamped corner)
        qf=q.float()
        par=(q.sum(-1) & 1)==0
        xh=qf-7.5
        xi=qf-8.0
        xi7=qf[...,7]-9.0
        xi=torch.cat([xi[...,:7],xi7[...,None]],-1)
        xq=torch.where(par[...,None], xh, xi)
        # pack nibbles: [N,16,8] -> [N,16,4] bytes
        q4=q.to(torch.uint8)
        b=(q4[...,0::2] | (q4[...,1::2]<<4)).reshape(N,64).contiguous()
        return b, xq.reshape(N,128)
    @torch.no_grad()
    def encode_rows(self, x_rows):
        x=x_rows.to(self.device, torch.float32)
        N=x.shape[0]; y=x@self.H
        rms=y.square().mean(-1).sqrt().clamp_min(1e-12)
        s=(rms*self.scale_mult).to(torch.float16).float()
        codes,xq=self._encode_z(y,s)
        for _ in range(self.refine_passes):
            s=(y*xq).sum(-1)/xq.square().sum(-1).clamp_min(1e-12)
            s=s.clamp_min(1e-12).to(torch.float16).float()
            codes,xq=self._encode_z(y,s)
        if self.ls_refine:
            s2=((y*xq).sum(-1)/xq.square().sum(-1).clamp_min(1e-12)).clamp_min(1e-12)
            s=s2.to(torch.float16)
        else:
            s=s.to(torch.float16)
        return dict(codes=codes.cpu(), scale_f16=s.cpu().contiguous())
    @torch.no_grad()
    def decode_packed(self, codes, scale_f16):
        N=codes.shape[0]; dev=self.device
        c=codes.to(dev).reshape(N,16,4).to(torch.int64); q=torch.empty((N,16,8),dtype=torch.int64,device=dev)
        q[...,0::2]=c & 0x0F
        q[...,1::2]=(c>>4) & 0x0F
        par=(q.sum(-1)&1)==0
        qf=q.float(); xh=qf-7.5
        xi=qf-8.0; xi=torch.cat([xi[...,:7],(qf[...,7]-9.0)[...,None]],-1)
        x=torch.where(par[...,None],xh,xi).reshape(N,128)
        s=scale_f16.to(dev,torch.float32)
        return ((x*s[:,None]) @ self.H)
    def quant_dequant_rows(self, x_rows):
        p=self.encode_rows(x_rows)
        return self.decode_packed(p['codes'], p['scale_f16']).to(torch.bfloat16)
    def decode_row_cpu(self, row_bytes, scale_u16):
        raw=np.asarray(row_bytes,dtype=np.uint8)
        n=raw.view(np.uint8).copy()
        q=np.empty((16,8),dtype=np.int64)
        q[:,0::2]=n.reshape(16,4)&0x0F
        q[:,1::2]=(n.reshape(16,4)>>4)&0x0F
        par=(q.sum(-1)&1)==0
        qf=q.astype(np.float32)
        x=np.where(par[:,None], qf-7.5, qf-8.0)
        # coordinate 7 integer mapping -9
        x[:,7]=np.where(par, qf[:,7]-7.5, qf[:,7]-9.0)
        s=np.array([scale_u16],dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        return (x.reshape(128)*s) @ self.Hn

class D4Codec:
    """Had128 + exact D4 union coset lattice VQ, 16 bits/4D block (4 bits/dim)."""
    name='Had128+D4-4bpw'; bytes_per_row=66; payload_bytes=64; payload_dtype='uint8'
    def __init__(self, device='cuda:0', scale_mult=0.40, ls_refine=True, refine_passes=0):
        self.device=torch.device(device); self.scale_mult=float(scale_mult); self.ls_refine=bool(ls_refine)
        self.refine_passes=int(refine_passes); self.H=had128_torch(device,torch.float32); self.Hn=had128_np()
    def _encode_z(self, y, s):
        N=y.shape[0]; z=(y/s[:,None]).reshape(N,32,4)
        n_int,sse_i=_nearest_D_dims(z,4)
        n_haf,sse_h=_nearest_D_dims(z-0.5,4)
        x_h=n_haf+0.5
        use_h=sse_h < sse_i
        x=torch.where(use_h[...,None], x_h, n_int)
        qh=x+7.5
        qi=x+8.0; qi3=x[...,3]+9.0
        qi=torch.cat([qi[...,:3],qi3[...,None]],-1)
        q=torch.where(use_h[...,None],qh,qi).round().to(torch.int64).clamp(0,15)
        qf=q.float(); par=(q.sum(-1)&1)==0
        xh=qf-7.5
        xi=qf-8.0; xi=torch.cat([xi[...,:3],(qf[...,3]-9.0)[...,None]],-1)
        xq=torch.where(par[...,None],xh,xi)
        q4=q.to(torch.uint8)
        # 4 coords -> 2 bytes per block -> 64 bytes total
        b=(q4[...,0::2] | (q4[...,1::2]<<4)).reshape(N,64).contiguous()
        return b, xq.reshape(N,128)
    @torch.no_grad()
    def encode_rows(self, x_rows):
        x=x_rows.to(self.device,torch.float32); N=x.shape[0]; y=x@self.H
        rms=y.square().mean(-1).sqrt().clamp_min(1e-12)
        s=(rms*self.scale_mult).to(torch.float16).float()
        codes,xq=self._encode_z(y,s)
        for _ in range(self.refine_passes):
            s=((y*xq).sum(-1)/xq.square().sum(-1).clamp_min(1e-12)).clamp_min(1e-12).to(torch.float16).float()
            codes,xq=self._encode_z(y,s)
        if self.ls_refine:
            s=((y*xq).sum(-1)/xq.square().sum(-1).clamp_min(1e-12)).clamp_min(1e-12)
        s=s.to(torch.float16)
        return dict(codes=codes.cpu(), scale_f16=s.cpu().contiguous())
    @torch.no_grad()
    def decode_packed(self, codes, scale_f16):
        N=codes.shape[0]; dev=self.device; c=codes.to(dev).reshape(N,32,2).to(torch.int64)
        q=torch.empty((N,32,4),dtype=torch.int64,device=dev)
        q[...,0::2]=c&0x0F; q[...,1::2]=(c>>4)&0x0F
        par=(q.sum(-1)&1)==0; qf=q.float(); xh=qf-7.5
        xi=qf-8.0; xi=torch.cat([xi[...,:3],(qf[...,3]-9.0)[...,None]],-1)
        x=torch.where(par[...,None],xh,xi).reshape(N,128)
        s=scale_f16.to(dev,torch.float32)
        return ((x*s[:,None]) @ self.H)
    def quant_dequant_rows(self, x_rows):
        p=self.encode_rows(x_rows); return self.decode_packed(p['codes'],p['scale_f16']).to(torch.bfloat16)
    def decode_row_cpu(self, row_bytes, scale_u16):
        n=np.asarray(row_bytes,dtype=np.uint8).reshape(32,2)
        q=np.empty((32,4),dtype=np.int64); q[:,0::2]=n&0x0F; q[:,1::2]=(n>>4)&0x0F
        par=(q.sum(-1)&1)==0; qf=q.astype(np.float32)
        x=np.where(par[:,None],qf-7.5,qf-8.0)
        x[:,3]=np.where(par,qf[:,3]-7.5,qf[:,3]-9.0)
        s=np.array([scale_u16],dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        return (x.reshape(128)*s) @ self.Hn

class V2Trellis4Codec:
    """Had128 + V2-Trellis 4bpw Engram codec: 128 dims = 64 steps k=8, L=4/6, TB_circ.
    payload 8 uint64 = 64 B (exact), + fp16 scale = 66 B/row."""
    name='Had128+V2-Trellis-4bpw'; bytes_per_row=66; payload_bytes=64; payload_dtype='uint8'
    def __init__(self, L=4, n_lut=128, tb_mode=2, Kc=8, device='cuda:0', build_dir=None,
                 scale_mult=1.0, ls_refine=True):
        self.L=int(L); self.n_lut=int(n_lut); self.tb_mode=int(tb_mode); self.Kc=int(Kc)
        self.device=torch.device(device); self.scale_mult=float(scale_mult); self.ls_refine=bool(ls_refine)
        from welq.codebooks.col256 import make_emit, emit_to_half2_u32, emit_half2_to_torch
        from welq.quant.codec import get_viterbi_ext
        self.emit, self.lut = make_emit(8, self.L, self.n_lut)
        self.emit_u32_np=emit_to_half2_u32(self.emit)
        self.emit_t=emit_half2_to_torch(self.emit_u32_np, self.device)
        self.emit_f32_t=torch.from_numpy(self.emit).to(self.device)
        self.ext=get_viterbi_ext(build_dir)
        self.empty_w=torch.empty(0,dtype=torch.float32,device=self.device)
        self.empty_s=torch.empty(0,dtype=torch.int32,device=self.device)
        self.H=had128_torch(self.device,torch.float32); self.Hn=had128_np()
        # numpy emit tables for CPU decode
        self.emit0=self.emit[:,0].astype(np.float32).copy(); self.emit1=self.emit[:,1].astype(np.float32).copy()
        self.next_state=((np.arange(self.emit.shape[0],dtype=np.int64)>>8)&((1<<self.L)-1)).astype(np.int32)
        # fast pair LUT for L<=8 (state for L<K depends only on previous symbol's top L bits)
        self._pair = None
        if self.L<=8:
            pb=np.arange(256,dtype=np.int64)[:,None]
            cb=np.arange(256,dtype=np.int64)[None,:]
            if self.L<8:
                st=(pb>>(8-self.L))
            else:
                st=pb & ((1<<self.L)-1)
            Wp=st | (cb<<self.L)
            self._pair0=self.emit[:,0][Wp].astype(np.float32).copy()
            self._pair1=self.emit[:,1][Wp].astype(np.float32).copy()
            self._pair=True
    @torch.no_grad()
    def _enc_dec(self, y_scaled):
        N=y_scaled.shape[0]
        words=torch.empty((N,8),dtype=torch.int64,device=self.device)
        starts=torch.zeros((N,),dtype=torch.int32,device=self.device) if self.tb_mode==1 else self.empty_s
        self.ext.launch_viterbi_mode(y_scaled.contiguous(),self.emit_t,self.empty_w,words,starts,
                                     8,0,self.L,64,self.tb_mode,self.Kc)
        P=torch.empty((N,128),dtype=torch.float32,device=self.device)
        self.ext.launch_decode_multi2(words,self.emit_t,P,starts,8,0,self.L,64,self.tb_mode)
        return words,P,starts
    @torch.no_grad()
    def encode_rows(self, x_rows, chunk=32768):
        x=x_rows.to(self.device,torch.float32)
        N=x.shape[0]; y=x@self.H
        rms=y.square().mean(-1).sqrt().clamp_min(1e-12)
        s=(rms*self.scale_mult).to(torch.float16).float()
        words_l=[]; Pn_l=[]; s_l=[]
        for a in range(0,N,chunk):
            b=min(N,a+chunk); sa=s[a:b]
            words,P,_=self._enc_dec(y[a:b]/sa[:,None])
            if self.ls_refine:
                snew=((y[a:b]*P).sum(-1)/P.square().sum(-1).clamp_min(1e-12)).clamp_min(1e-12).to(torch.float16).float()
                # one refine encode using LS scale
                words2,P2,_=self._enc_dec(y[a:b]/snew[:,None])
                snew2=((y[a:b]*P2).sum(-1)/P2.square().sum(-1).clamp_min(1e-12)).clamp_min(1e-12).to(torch.float16)
                words=words2; snew=snew2
            else:
                snew=snew.to(torch.float16) if False else sa.to(torch.float16)
            words_l.append(words.cpu()); s_l.append(snew.cpu())
        words=torch.cat(words_l,0).contiguous()
        codes=words.view(torch.uint8).reshape(N,64).contiguous()
        return dict(codes=codes, scale_f16=torch.cat(s_l,0).contiguous(), words=words)
    @torch.no_grad()
    def encode_rows_fast_scale(self, x_rows, chunk=32768):
        """Single encode with initial RMS*scale_mult and post-hoc LS scale (no re-encode)."""
        x=x_rows.to(self.device,torch.float32); N=x.shape[0]; y=x@self.H
        rms=y.square().mean(-1).sqrt().clamp_min(1e-12)
        s=(rms*self.scale_mult).to(torch.float16).float()
        words_l=[]; s_l=[]
        for a in range(0,N,chunk):
            b=min(N,a+chunk); sa=s[a:b]
            words,P,_=self._enc_dec(y[a:b]/sa[:,None])
            if self.ls_refine:
                sn=((y[a:b]*P).sum(-1)/P.square().sum(-1).clamp_min(1e-12)).clamp_min(1e-12).to(torch.float16)
            else: sn=sa.to(torch.float16)
            words_l.append(words.cpu()); s_l.append(sn.cpu())
        words=torch.cat(words_l,0).contiguous()
        return dict(codes=words.view(torch.uint8).reshape(N,64).contiguous(), scale_f16=torch.cat(s_l,0).contiguous(), words=words)
    @torch.no_grad()
    def decode_packed(self, codes, scale_f16, chunk=65536):
        N=codes.shape[0]; dev=self.device
        out=[]
        # reconstruct words from bytes: view int64 requires alignment/contiguity
        w_all=codes.cpu().contiguous().view(torch.int64).reshape(N,8) if codes.dtype==torch.uint8 else codes.to(torch.int64)
        for a in range(0,N,chunk):
            b=min(N,a+chunk)
            words=w_all[a:b].to(dev,torch.int64).contiguous()
            P=torch.empty((b-a,128),dtype=torch.float32,device=dev)
            self.ext.launch_decode_multi2(words,self.emit_t,P,self.empty_s,8,0,self.L,64,self.tb_mode)
            s=scale_f16[a:b].to(dev,torch.float32)
            out.append(((P*s[:,None])@self.H).to(torch.bfloat16).cpu())
            del P
        return torch.cat(out,0)
    def quant_dequant_rows(self, x_rows):
        p=self.encode_rows_fast_scale(x_rows); return self.decode_packed(p['codes'],p['scale_f16'])
    def decode_row_cpu(self, row_bytes, scale_u16):
        b=np.frombuffer(np.asarray(row_bytes,dtype=np.uint8).tobytes(),dtype=np.uint8)
        s=np.array([scale_u16],dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        if self._pair and self.tb_mode==2:
            nb=b.reshape(64).astype(np.int64)
            prev=np.empty(64,dtype=np.int64); prev[0]=nb[63]; prev[1:]=nb[:63]
            y=np.empty(128,dtype=np.float32)
            y[0::2]=self._pair0[prev,nb]
            y[1::2]=self._pair1[prev,nb]
            return (y*s) @ self.Hn
        w=np.frombuffer(b.tobytes(),dtype=np.uint64).copy()
        state=0
        if self.tb_mode==2:
            shift=512-self.L; wi=shift>>6; off=shift&63; state=int((w[wi]>>np.uint64(off)) & np.uint64((1<<self.L)-1))
        y=np.empty(128,dtype=np.float32)
        e0=self.emit0; e1=self.emit1; nxt=self.next_state; L=self.L
        for t in range(64):
            bit=t*8; wi=bit>>6; off=bit&63
            val=int(w[wi]>>np.uint64(off)) if off==0 else int((w[wi]>>np.uint64(off)) & np.uint64((1<<(64-off))-1))
            if off and wi+1<8: val |= int(w[wi+1]) << (64-off)
            nb=val & 0xFF
            W=state | (nb<<L)
            y[2*t]=e0[W]; y[2*t+1]=e1[W]
            state=int(nxt[W])
        return (y*s) @ self.Hn
