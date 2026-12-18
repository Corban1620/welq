import sys,time,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
@torch.no_grad()
def main():
 e=Qwen4Engine(V125,verbose=False); ext=e.ext; dev=e.device
 lay=e.layers[0]; ex=lay['experts']; sg=e.signs
 torch.manual_seed(123)
 e.xrot_mixed.normal_(); e.router_gate_out.normal_()
 y_old=torch.empty_like(e.y_gu); yp_old=torch.empty_like(e.y_part)
 ids_old=torch.empty_like(e.top8_ids); wts_old=torch.empty_like(e.top8_w)
 y_new=torch.empty_like(e.y_gu); yp_new=torch.empty_like(e.y_part)
 xr=torch.empty_like(e.xr_down)
 ext.router_topk(e.router_logits,ids_old,wts_old)
 ext.moe_gateup_mixed(ex['gu_packed'],ex['gu_off'],ex['gu_su'],ex['gu_sv'],sg[1024],e.xrot_mixed,ids_old,ex['rate_of'],y_old,e.lut7,e.lut10,e.tb_mode)
 ext.moe_down_mixed(ex['dn_packed'],ex['dn_off'],ex['dn_su'],ex['dn_sv'],sg[2048],y_old,sg[512],ids_old,wts_old,ex['rate_of'],yp_old,e.lut7,e.lut10,e.tb_mode)
 # new
 e.router_gate_out  # same logits
 ext.moe_gateup_split(ex['gu_packed'],ex['gu_off'],ex['gu_sv'],e.xrot_mixed,e.router_logits,ids_new:=torch.empty_like(ids_old),wts_new:=torch.empty_like(wts_old),ex['rate_of'],e.y_gu_part,e.lut7,e.lut10,e.tb_mode)
 ext.moe_gateup_epi_prep(e.y_gu_part,ex['gu_su'],ex['dn_sv'],sg[1024],sg[512],ids_new,y_new,xr)
 ext.moe_down_fast(ex['dn_packed'],ex['dn_off'],ex['dn_su'],sg[2048],xr,ids_new,wts_new,ex['rate_of'],yp_new,e.lut7,e.lut10,e.tb_mode)
 torch.cuda.synchronize()
 for nm,a,b in [('ids',ids_old.float(),ids_new.float()),('wts',wts_old,wts_new),('y_gu',y_old,y_new),('y_part',yp_old,yp_new)]:
  d=(a-b).abs(); print(nm,'max',d.max().item(),'rel',float(d.norm()/(b.norm()+1e-30)),'maxval',float(b.abs().max()))
 print('ids old',ids_old.tolist(),'new',ids_new.tolist())
 # benchmark
 def bench(fn,n=100):
  for _ in range(10): fn()
  torch.cuda.synchronize(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
  st.record()
  for _ in range(n): fn()
  en.record(); torch.cuda.synchronize(); return st.elapsed_time(en)*1000/n
 def f_old_g(): ext.moe_gateup_mixed(ex['gu_packed'],ex['gu_off'],ex['gu_su'],ex['gu_sv'],sg[1024],e.xrot_mixed,ids_old,ex['rate_of'],y_old,e.lut7,e.lut10,e.tb_mode)
 def f_old_d(): ext.moe_down_mixed(ex['dn_packed'],ex['dn_off'],ex['dn_su'],ex['dn_sv'],sg[2048],y_old,sg[512],ids_old,wts_old,ex['rate_of'],yp_old,e.lut7,e.lut10,e.tb_mode)
 def f_old_t(): ext.router_topk(e.router_logits,ids_old,wts_old)
 def f_new_g(): ext.moe_gateup_split(ex['gu_packed'],ex['gu_off'],ex['gu_sv'],e.xrot_mixed,e.router_logits,ids_new,wts_new,ex['rate_of'],e.y_gu_part,e.lut7,e.lut10,e.tb_mode)
 def f_new_e(): ext.moe_gateup_epi_prep(e.y_gu_part,ex['gu_su'],ex['dn_sv'],sg[1024],sg[512],ids_new,y_new,xr)
 def f_new_d(): ext.moe_down_fast(ex['dn_packed'],ex['dn_off'],ex['dn_su'],sg[2048],xr,ids_new,wts_new,ex['rate_of'],yp_new,e.lut7,e.lut10,e.tb_mode)
 print('times us: old topk',round(bench(f_old_t),2),'old gate',round(bench(f_old_g),2),'old down',round(bench(f_old_d),2))
 print('times us: new gate+topk',round(bench(f_new_g),2),'epi_prep',round(bench(f_new_e),2),'down',round(bench(f_new_d),2))
if __name__=='__main__': main()
