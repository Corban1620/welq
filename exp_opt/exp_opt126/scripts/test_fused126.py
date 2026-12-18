import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
@torch.no_grad()
def main():
 e=Qwen4Engine(V125,verbose=False); ext=e.ext; dev=e.device; sg=e.signs
 lay=e.layers[0]; hc=lay['attn_hc']
 torch.manual_seed(7); e.h.normal_(); e.mixed.normal_()
 f=lambda n: torch.empty(n,device=dev)
 # test hc_norm_down_fused
 normed0=f(8192); w0=f(256); inj0=f(4); normed1=f(8192); w1=f(256); inj1=f(4)
 ext.hc_norm_inj(e.h,hc['norm'],e.empty_f32,normed0,inj0,e.eps,e.empty_f32)
 ext.hc_down_split(normed0,hc['down'],w0,inj0,256,8192)
 ext.hc_norm_down_fused(e.h,hc['norm'],hc['down'],normed1,w1,inj1,1,e.eps)
 torch.cuda.synchronize()
 for nm,a,b in [('normed',normed0,normed1),('w',w0,w1),('inj',inj0,inj1)]:
  d=(a-b).abs(); print('HC',nm,'max',float(d.max()),'rel',float(d.norm()/(b.norm()+1e-30)))
 # test mlp_shared_epi_act
 M=512; sk=16
 pg=f(M); pu=f(M); yg=f(M); yu=f(M); xa0=f(M); xa1=f(M)
 # random partials
 pg.normal_(); pu.normal_()
 g=lay['shared_gate']; u=lay['shared_up']
 ext.dense_epi2(pg,g['su'],sg[512],yg,512,sk,pu,u['su'],sg[512],yu,512,sk)
 ext.act_prewht512(yg,yu,sg[512],xa0)
 ext.mlp_shared_epi_act(pg,g['su'],pu,u['su'],sg[512],sg[512],xa1,sk,sk)
 torch.cuda.synchronize()
 d=(xa0-xa1).abs(); print('MLP xrot_act max',float(d.max()),'rel',float(d.norm()/(xa1.norm()+1e-30)))
 # test gdn_conv_ba
 C=8192; N=2048
 x=f(C); x.normal_(); conv_w=lay['conv_w']; st0=torch.zeros_like(lay['conv_state']); st1=torch.zeros_like(lay['conv_state'])
 out0=f(C); out1=f(C); ba0=f(64); ba1=f(64); mixed=f(N); mixed.normal_()
 ext.gemv_bf16(mixed,lay['ba_w'],ba0,64,2048,1,0)
 ext.gdn_conv(x,conv_w,st0,out0,C)
 ext.gdn_conv_ba(x,conv_w,st1,out1,mixed,lay['ba_w'],ba1,C)
 torch.cuda.synchronize()
 for nm,a,b in [('ba',ba0,ba1),('conv',out0,out1),('state',st0,st1)]:
  d=(a-b).abs(); print('GDN',nm,'max',float(d.max()),'rel',float(d.norm()/(b.norm()+1e-30)))
if __name__=='__main__': main()
