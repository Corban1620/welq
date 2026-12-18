"""exp126 microbenchmark: verify existing hc_forward_fused_kernel against 4-kernel HC path."""
import sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'

@torch.no_grad()
def main():
    e = Qwen4Engine(V125, verbose=False)
    ext = e.ext; dev = e.device
    # non-trivial h
    torch.manual_seed(0)
    e.h.normal_(0, 0.1)
    hc = e.layers[0]['attn_hc']; din = e.signs[2048]
    f = lambda n: torch.empty(n, dtype=torch.float32, device=dev)
    normed0=f(8192); w0=f(256); up0=f(8192); mixed0=f(2048); xrot0=f(2048); inj0=f(4)
    normed1=f(8192); w1=f(256); up1=f(8192); mixed1=f(2048); xrot1=f(2048); inj1=f(4)
    # reference sequence exactly as _hc_prep
    ext.hc_norm_inj(e.h, hc['norm'], e.empty_f32, normed0, inj0, e.eps, e.empty_f32)
    ext.hc_down_split(normed0, hc['down'], w0, inj0, 256, 8192)
    ext.gemv_bf16(w0, hc['up'], up0, 8192, 256, 0, 0)
    ext.hc_mix_prewht(normed0, up0, din, mixed0, xrot0)
    torch.cuda.synchronize()
    e.hc_bar_count.zero_(); e.hc_bar_gen.zero_()
    ext.hc_prep_fused(e.h, hc['norm'], hc['down'], hc['up'], din,
                         normed1, w1, up1, mixed1, xrot1, inj1,
                         e.hc_npart, e.hc_bar_count, e.hc_bar_gen, 1, e.eps)
    torch.cuda.synchronize()
    for nm, a, b in [('normed', normed0, normed0), ('w', w0, w1), ('up', up0, up1),
                     ('mixed', mixed0, mixed1), ('xrot', xrot0, xrot1), ('inj', inj0, inj1)]:
        d = (a - b).abs()
        print(nm, 'max', d.max().item(), 'refmax', a.abs().max().item())
    # timings warmed
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    def ref_path():
        ext.hc_norm_inj(e.h, hc['norm'], e.empty_f32, normed0, inj0, e.eps, e.empty_f32)
        ext.hc_down_split(normed0, hc['down'], w0, inj0, 256, 8192)
        ext.gemv_bf16(w0, hc['up'], up0, 8192, 256, 0, 0)
        ext.hc_mix_prewht(normed0, up0, din, mixed0, xrot0)
    def fused_path():
        ext.hc_prep_fused(e.h, hc['norm'], hc['down'], hc['up'], din,
                             normed1, w1, up1, mixed1, xrot1, inj1,
                             e.hc_npart, e.hc_bar_count, e.hc_bar_gen, 1, e.eps)
    for _ in range(20):
        ref_path(); fused_path()
    torch.cuda.synchronize()
    for nm, fn in [('ref4', ref_path), ('fused', fused_path)]:
        st.record()
        for _ in range(200): fn()
        en.record(); torch.cuda.synchronize()
        print(nm, 'ms/call', st.elapsed_time(en)/200)

if __name__ == '__main__':
    main()
