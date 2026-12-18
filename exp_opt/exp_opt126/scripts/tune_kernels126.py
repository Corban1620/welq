"""exp126 microbenchmark: sweep dense splitK / launch configs + MoE kernel timing on v125."""
import sys, time, json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'

@torch.no_grad()
def main():
    e = Qwen4Engine(V125, verbose=False); ext = e.ext; dev = e.device
    gdn = e.layers[0]
    qsa = next(l for l in e.layers if l['type'] == 'qsa')
    f = lambda *sh: torch.randn(*sh, device=dev, dtype=torch.float32)
    # Buffers
    xrot2048 = f(2048); xrot4096 = f(4096); xrot512 = f(512)
    big = f(8192*16 + 4096*16 + 8192*16 + 512*16)
    def bench(fn, n=100):
        for _ in range(10): fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(n): fn()
        en.record(); torch.cuda.synchronize()
        return st.elapsed_time(en)*1000.0/n
    print('--- GDN qkv+z dense_multi2 (+epi2) sk sweep ---', flush=True)
    for sk in (1,4,8,16):
        M0,N0,M1,N1 = 8192,2048,4096,2048
        qkv=gdn['qkv']; z=gdn['z']; sg=e.signs
        y0=torch.empty(M0,device=dev); y1=torch.empty(M1,device=dev)
        p0=e.part_views['qkv'] if sk<=8 else torch.empty(M0*sk,device=dev)
        p1=e.part_views['z'] if sk<=8 else torch.empty(M1*sk,device=dev)
        def fn():
            ext.dense_multi2(qkv['packed'],qkv['su'],xrot2048,qkv['sv'],sg[8192],y0,p0,M0,
                             z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,N0,sk,e.lut10,e.tb_mode)
            ext.dense_epi2(p0,qkv['su'],sg[8192],y0,M0,sk,p1,z['su'],sg[4096],y1,M1,sk)
        print(f'  sk={sk:2d} {bench(fn):7.2f} us', flush=True)
    print('--- QSA q/k/v multi3 (+epi3) sk sweep ---', flush=True)
    for sk in (1,4,8,16):
        q=qsa['q_proj']; k=qsa['k_proj']; v=qsa['v_proj']; sg=e.signs
        y0=torch.empty(8192,device=dev); y1=torch.empty(512,device=dev); y2=torch.empty(512,device=dev)
        p0=torch.empty(8192*sk,device=dev); p1=torch.empty(512*sk,device=dev); p2=torch.empty(512*sk,device=dev)
        def fn():
            ext.dense_multi3(q['packed'],q['su'],xrot2048,q['sv'],sg[8192],y0,p0,8192,
                             k['packed'],k['su'],k['sv'],sg[512],y1,p1,512,
                             v['packed'],v['su'],v['sv'],sg[512],y2,p2,512,2048,sk,e.lut10,e.tb_mode)
            ext.dense_epi3(p0,q['su'],sg[8192],y0,8192,sk,p1,k['su'],sg[512],y1,512,sk,p2,v['su'],sg[512],y2,512,sk)
        print(f'  sk={sk:2d} {bench(fn):7.2f} us', flush=True)
    print('--- o_proj dense_kernel (+epi_addinj) sk sweep ---', flush=True)
    for sk in (1,4,8,16):
        o=qsa['o_proj']; sg=e.signs; y=torch.empty(2048,device=dev); p=torch.empty(2048*sk,device=dev); hh=f(8192); inj=f(4)
        def fn():
            ext.dense_kernel(o['packed'],o['su'],xrot4096,o['sv'],sg[2048],y,p,2048,4096,sk,e.lut10,e.tb_mode)
            ext.dense_epi_addinj(p,o['su'],sg[2048],hh,inj,2048,sk)
        print(f'  sk={sk:2d} {bench(fn):7.2f} us', flush=True)
    print('--- shared gate/up dense_multi2 (+epi2) sk sweep ---', flush=True)
    for sk in (1,4,8,16):
        g=gdn['shared_gate']; u=gdn['shared_up']; sg=e.signs; y0=torch.empty(512,device=dev); y1=torch.empty(512,device=dev)
        p0=torch.empty(512*sk,device=dev); p1=torch.empty(512*sk,device=dev)
        def fn():
            ext.dense_multi2(g['packed'],g['su'],xrot2048,g['sv'],sg[512],y0,p0,512,
                             u['packed'],u['su'],u['sv'],sg[512],y1,p1,512,2048,sk,e.lut10,e.tb_mode)
            ext.dense_epi2(p0,g['su'],sg[512],y0,512,sk,p1,u['su'],sg[512],y1,512,sk)
        print(f'  sk={sk:2d} {bench(fn):7.2f} us', flush=True)
    print('--- shared_down dense_kernel (+combine) sk sweep ---', flush=True)
    for sk in (1,4,8,16):
        sd=gdn['shared_down']; sg=e.signs; y=torch.empty(2048,device=dev); p=torch.empty(2048*sk,device=dev); hh=f(8192); inj=f(4)
        yp=f(8*2048); gl=f(1)
        def fn():
            ext.dense_kernel(sd['packed'],sd['su'],xrot512,sd['sv'],sg[2048],y,p,2048,512,sk,e.lut10,e.tb_mode)
            ext.moe_shared_epi_combine(p,sd['su'],sg[2048],yp,gl,hh,inj,2048,sk)
        print(f'  sk={sk:2d} {bench(fn):7.2f} us', flush=True)
    # MoE current kernel timing on real layer
    print('--- MoE current kernels ---', flush=True)
    ex=gdn['experts']; sg=e.signs
    def fn_gate():
        ext.moe_gateup_mixed(ex['gu_packed'],ex['gu_off'],ex['gu_su'],ex['gu_sv'],sg[1024],
                             e.xrot_mixed,e.top8_ids,ex['rate_of'],e.y_gu,e.lut7,e.lut10,e.tb_mode)
    def fn_down():
        ext.moe_down_mixed(ex['dn_packed'],ex['dn_off'],ex['dn_su'],ex['dn_sv'],sg[2048],
                           e.y_gu,sg[512],e.top8_ids,e.top8_w,ex['rate_of'],e.y_part,e.lut7,e.lut10,e.tb_mode)
    print('  gateup us', round(bench(fn_gate,60),2), 'down us', round(bench(fn_down,60),2), flush=True)

if __name__ == '__main__':
    main()
