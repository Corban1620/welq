"""Verify fused hc_prep_addinj (dense epilogue addinj + HC norm/down/inj) vs reference sequence."""
import sys, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
@torch.no_grad()
def main():
    e=Qwen4Engine(V125,verbose=False); ext=e.ext; dev=e.device; sg=e.signs
    lay=e.layers[0]; hc=lay['mlp_hc']; oproj=lay['oproj']
    torch.manual_seed(3)
    f=lambda n: torch.empty(n,device=dev)
    h0=f(8192); h0.normal_(0,0.1)
    h_ref=h0.clone(); h_out=f(8192)
    part=f(2048*16); part.normal_()
    inj_attn=f(4); inj_attn.normal_()
    normed0=f(8192); w0=f(256); inj_mlp0=f(4)
    normed1=f(8192); w1=f(256); inj_mlp1=f(4)
    # reference path
    ext.dense_epi_addinj(part, oproj['su'], sg[2048], h_ref, inj_attn, 2048, oproj['sk'])
    ext.hc_norm_inj(h_ref, hc['norm'], e.empty_f32, normed0, inj_mlp0, e.eps, e.empty_f32)
    ext.hc_down_split(normed0, hc['down'], w0, inj_mlp0, 256, 8192)
    # fused path
    ext.hc_norm_down_fused(h0, hc['norm'], hc['down'], normed1, w1, inj_mlp1,
                           h_out, 1, part, oproj['su'], sg[2048], inj_attn, 1, e.eps)
    torch.cuda.synchronize()
    for nm,a,b in [('h',h_ref,h_out),('normed',normed0,normed1),('w',w0,w1),('inj',inj_mlp0,inj_mlp1)]:
        d=(a-b).abs()
        print(nm,'max',float(d.max()),'rel',float(d.norm()/(b.norm()+1e-30)))
    # timing: old sequence of two kernels (epi_addinj + hc_norm_down_fused) vs fused addinj
    st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
    def refseq():
        ext.dense_epi_addinj(part, oproj['su'], sg[2048], h_ref, inj_attn, 2048, oproj['sk'])
        ext.hc_norm_down_fused(h_ref, hc['norm'], hc['down'], normed0, w0, inj_mlp0,
                               e.empty_f32, 0, e.empty_f32, e.empty_f32, e.empty_f32, e.empty_f32, 1, e.eps)
    def fused():
        ext.hc_norm_down_fused(h0, hc['norm'], hc['down'], normed1, w1, inj_mlp1,
                               h_out, 1, part, oproj['su'], sg[2048], inj_attn, 1, e.eps)
    for _ in range(20): refseq(); fused()
    torch.cuda.synchronize()
    for nm,fn in [('ref2',refseq),('fused',fused)]:
        st.record()
        for _ in range(200): fn()
        en.record(); torch.cuda.synchronize()
        print(nm,'ms/call',st.elapsed_time(en)/200)
if __name__=='__main__': main()
