import sys, torch, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
@torch.no_grad()
def main():
    e=Qwen4Engine(V125,verbose=False); ext=e.ext; dev=e.device; sg=e.signs
    # host gather test
    e.reset_state(); e.pre_step(12345); torch.cuda.synchronize()
    offs=e._engram_offs_np.copy(); rowsnap=np.array(e.h_rows_np).reshape(16,66)
    ok=True
    for i in range(16):
        exp=e.engram_table[offs[i]*66:(offs[i]+1)*66]
        if not np.array_equal(rowsnap[i],exp): ok=False; print('row mismatch',i)
    print('host gather exact',ok,'offs',offs[:4])
    lay=next(l for l in e.layers if l['L']==0); ex=lay['experts']
    f=lambda n: torch.empty(n,device=dev)
    p0=f(512*16); p1=f(512*16); p0.normal_(); p1.normal_()
    xa_ref=f(512); ygu_ref=f(2*8*1024); ids_ref=torch.empty(8,dtype=torch.int32,device=dev); wt_ref=f(8)
    xa_new=f(512); ygu_new=f(2*8*1024); ids_new=torch.empty(8,dtype=torch.int32,device=dev); wt_new=f(8)
    xrot=f(2048); xrot.normal_(); rl=f(256); rl.normal_()
    ext.mlp_shared_epi_act(p0,lay['shared_gate']['su'],p1,lay['shared_up']['su'],sg[512],sg[512],xa_ref,8,8)
    ext.moe_gateup_split(ex['gu_packed'],ex['gu_off'],ex['gu_sv'],xrot,rl,ids_ref,wt_ref,ex['rate_of'],
                         ygu_ref,e.lut7,e.lut10,e.tb_mode)
    ext.mlp_moe_gateup_split(p0,lay['shared_gate']['su'],p1,lay['shared_up']['su'],sg[512],sg[512],xa_new,8,8,
                             ex['gu_packed'],ex['gu_off'],ex['gu_sv'],xrot,rl,ids_new,wt_new,ex['rate_of'],
                             ygu_new,e.lut7,e.lut10,e.tb_mode)
    torch.cuda.synchronize()
    print('xrot max',float((xa_ref-xa_new).abs().max()),'ygu max',float((ygu_ref-ygu_new).abs().max()),
          'ids eq',bool((ids_ref==ids_new).all()),'wts max',float((wt_ref-wt_new).abs().max()))
    # dense_multi2_shared_router correctness incl router row 256
    pk0=lay['shared_gate']; pk1=lay['shared_up']
    part0=f(512*16); part1=f(512*16); rout=f(257)
    ext.dense_multi2_shared_router(pk0['packed'],pk0['su'],pk0['sv'],sg[512],part0,
        pk1['packed'],pk1['su'],pk1['sv'],sg[512],part1,xrot,e.lut10,2048,xrot,lay['router_gate_w'],rout,e.tb_mode,8)
    ref=(e.layers[0]['router_gate_w'].view(torch.bfloat16).float() @ xrot)
    torch.cuda.synchronize()
    print('router max',float((rout-ref).abs().max()),'rel',float((rout-ref).norm()/ref.norm()),'row256',float((rout[256]-ref[256]).abs()))
    # router row 256 check via dense_multi2_shared_router? use engine-like call with zero partial weights? skip
if __name__=='__main__': main()
