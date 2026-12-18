import sys, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
@torch.no_grad()
def main():
    e=Qwen4Engine(V125,verbose=False); ext=e.ext; dev=e.device
    hc=e.layers[0]['attn_hc']; h=e.h; h.normal_(0,0.1)
    f=lambda n: torch.empty(n,device=dev)
    normed=f(8192); w=f(256); inj=f(4)
    ref_n=torch.empty_like(normed); ref_w=torch.empty_like(w); ref_i=torch.empty_like(inj)
    ext.hc_norm_down_fused(h,hc['norm'],hc['down'],ref_n,ref_w,ref_i,1,e.eps)
    torch.cuda.synchronize()
    for v in range(7):
        ext.hc_norm_down_fused_v(h,hc['norm'],hc['down'],normed,w,inj,1,e.eps,v)
        torch.cuda.synchronize()
        print('variant',v,'normed',float((normed-ref_n).abs().max()),'w',float((w-ref_w).abs().max()),'inj',float((inj-ref_i).abs().max()))
    st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
    for v in (0,6,7):
        for _ in range(50): ext.hc_norm_down_fused_v(h,hc['norm'],hc['down'],normed,w,inj,1,e.eps,v)
        torch.cuda.synchronize(); st.record()
        for _ in range(300): ext.hc_norm_down_fused_v(h,hc['norm'],hc['down'],normed,w,inj,1,e.eps,v)
        en.record(); torch.cuda.synchronize()
        print('variant',v,'us',round(st.elapsed_time(en)*1000/300,2))
    # gemv up variants
    up=hc['up']; up_out=f(8192); x=w
    for ub in (0,4,3):
        ext.gemv_bf16(x,up,up_out,8192,256,ub,0); torch.cuda.synchronize()
        for _ in range(50): ext.gemv_bf16(x,up,up_out,8192,256,ub,0)
        torch.cuda.synchronize(); st.record()
        for _ in range(300): ext.gemv_bf16(x,up,up_out,8192,256,ub,0)
        en.record(); torch.cuda.synchronize()
        print('gemv up mode',ub,'us',round(st.elapsed_time(en)*1000/300,2),'max',float(up_out.abs().max()))
if __name__=='__main__': main()
