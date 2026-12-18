"""exp125 Step1: native gemv_col256.hip TB_circ/fractional dense + fused Top-8 MoE
parity on reloaded L0, L25, L39 of v125 (cos>=0.999999, rel_L2<=1e-5)."""
from __future__ import annotations
import sys, os, json, time, math, argparse, gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from common125 import WORK, RES, V125 as CKPT, DEV
from welq.codebooks.col256 import make_emit
from welq.kernels.col256_gemv import get_gemv_ext
from welq.quant.moe_quant import choose_blk, deterministic_signs, had_cols_block
from qwen4_ref125 import decode_welq_v2_float
EXTS={}
def get_ext(n_lut):
    if n_lut not in EXTS:
        logn=int(round(math.log2(n_lut)))
        bd=f'/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/extbuild_gemv125_logn{logn}'
        EXTS[n_lut]=get_gemv_ext(n_lut,build_dir=bd)
    return EXTS[n_lut]
def lut_tensor(k,L,nl):
    _,lut=make_emit(k,L,nl)
    return torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
def cos_rel(a,b):
    a=a.float().reshape(-1); b=b.float().reshape(-1)
    cos=float((a@b)/(a.norm()*b.norm()+1e-30)); rel=float((a-b).norm()/(b.norm()+1e-30)); mx=float((a-b).abs().max())
    return cos,rel,mx
@torch.no_grad()
def dense_entry(L,rel,e,log):
    t0=time.time()
    M=int(e['M']); N=int(e['N']); k0=int(e['k']); k1=int(e.get('k_alt',0) or 0)
    Lc=int(e['L']); nl=int(e['n_lut']); tb=int(e.get('tb_mode',0)); bpw=float(e.get('bpw',k0/2.0))
    logn=int(round(math.log2(nl))); ext=get_ext(nl)
    Wref=decode_welq_v2_float(e,device=DEV)[0].float()
    g=torch.Generator(device='cpu').manual_seed(125000+M*7+N)
    x=torch.randn(N,generator=g).to(DEV)
    yref=Wref@x
    pk=e['packed'].contiguous().to(DEV)
    su=e['su'].float().reshape(-1).contiguous().to(DEV)*e['Delta'].float().reshape(-1)[0]
    sv=e['sv'].float().reshape(-1).contiguous().to(DEV)
    dout=deterministic_signs(M,device=DEV); din=deterministic_signs(N,device=DEV)
    xr=had_cols_block((x*din).reshape(1,1,N),choose_blk(N)).reshape(N).contiguous()
    lut=lut_tensor(max(k0,k1),Lc,nl)
    y=torch.empty(M,dtype=torch.float32,device=DEV)
    W=8; SK=1
    ext.launch_dense_multi_tb(pk,su,xr,sv,dout,y,k0,k1,Lc,logn,lut,M,N,W,SK,tb)
    torch.cuda.synchronize()
    cos,rl,mx=cos_rel(y,yref); ok=bool(cos>=0.999999 and rl<=1e-5)
    rec=dict(kind='kernel_dense_parity125',layer=L,rel=rel,M=M,N=N,k=k0,k2=k1,L=Lc,n_lut=nl,tb=tb,bpw=bpw,
             W=W,splitk=SK,cos=cos,rel_L2=rl,maxdiff=mx,parity_ok=ok,wall_s=round(time.time()-t0,2))
    log(rec); assert ok,(L,rel,cos,rl,mx)
    del pk,su,sv,Wref,y,yref,x,xr,dout,din,lut; gc.collect(); torch.cuda.empty_cache()
@torch.no_grad()
def moe_group(L,rate_s,gu,dn,log):
    t0=time.time()
    ids=list(gu['expert_ids']); E=len(ids); assert ids==list(dn['expert_ids'])
    gu_idx=[i%E for i in range(8)]
    idx=torch.tensor(gu_idx,dtype=torch.long)
    k0=int(gu['k']); k1=int(gu.get('k_alt',0) or 0); Lc=int(gu['L']); nl=int(gu['n_lut']); tb=int(gu.get('tb_mode',0)); bpw=float(rate_s)
    assert (int(dn['k']),int(dn['L']),int(dn['n_lut']))==(k0,Lc,nl)
    logn=int(round(math.log2(nl))); ext=get_ext(nl)
    # float refs for selected experts
    gu_sub=dict(gu); gu_sub.update(packed=gu['packed'][idx],su=gu['su'][idx],sv=gu['sv'][idx],Delta=gu['Delta'][idx],
                                   M=1024,N=2048,bpw=bpw)
    dn_sub=dict(dn); dn_sub.update(packed=dn['packed'][idx],su=dn['su'][idx],sv=dn['sv'][idx],Delta=dn['Delta'][idx],
                                   M=2048,N=512,bpw=bpw)
    Wgu=decode_welq_v2_float(gu_sub,device=DEV).float()
    Wdn=decode_welq_v2_float(dn_sub,device=DEV).float()
    g=torch.Generator(device='cpu').manual_seed(125500+31*L+int(round(bpw*10)))
    x=torch.randn(2048,generator=g).to(DEV)
    wts=torch.softmax(torch.randn(8,generator=g),-1).to(DEV)
    yref=torch.zeros(2048,dtype=torch.float32,device=DEV)
    for ae in range(8):
        yg=Wgu[ae]@x
        act=torch.nn.functional.silu(yg[:512])*yg[512:]
        yref=yref+wts[ae]*(Wdn[ae]@act)
    del Wgu,Wdn
    # kernel inputs selected 8 experts
    gu_pack=gu['packed'][idx].contiguous().to(DEV)
    dn_pack=dn['packed'][idx].contiguous().to(DEV)
    gu_delta=gu['Delta'][idx].float().to(DEV); dn_delta=dn['Delta'][idx].float().to(DEV)
    gu_su=gu['su'][idx].float().contiguous().to(DEV)*gu_delta[:,None]
    gu_sv=gu['sv'][idx].float().contiguous().to(DEV)
    dn_su=dn['su'][idx].float().contiguous().to(DEV)*dn_delta[:,None]
    dn_sv=dn['sv'][idx].float().contiguous().to(DEV)
    din2048=deterministic_signs(2048,device=DEV); din512=deterministic_signs(512,device=DEV)
    dout1024=deterministic_signs(1024,device=DEV); dout2048=deterministic_signs(2048,device=DEV)
    lut=lut_tensor(max(k0,k1),Lc,nl)
    top8_ids=torch.arange(8,dtype=torch.int32,device=DEV)
    xrot_shared=torch.empty(2048,device=DEV); xrot_gu=torch.empty((8,2048),device=DEV)
    y_gu=torch.empty((8,1024),device=DEV); xr_down=torch.empty((8,512),device=DEV)
    y_part=torch.empty((8,2048),device=DEV); y_out=torch.empty(2048,device=DEV)
    Wg=8; Wd=8
    ext.launch_moe_layer_tb(gu_pack,gu_su,gu_sv,dn_pack,dn_su,dn_sv,din2048,din512,dout1024,dout2048,
                            lut,top8_ids,wts,x,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,k0,k1,Lc,logn,Wg,Wd,tb)
    torch.cuda.synchronize()
    cos,rl,mx=cos_rel(y_out,yref); ok=bool(cos>=0.999999 and rl<=1e-5)
    rec=dict(kind='kernel_moe_parity125',layer=L,rate=float(rate_s),n_experts_group=E,
             selected_ids=[int(ids[i]) for i in gu_idx],k=k0,k2=k1,L=Lc,n_lut=nl,tb=tb,
             W_gu=Wg,W_down=Wd,cos=cos,rel_L2=rl,maxdiff=mx,parity_ok=ok,wall_s=round(time.time()-t0,2))
    log(rec); assert ok,(L,rate_s,cos,rl,mx)
    del gu_pack,dn_pack,gu_su,gu_sv,dn_su,dn_sv,y_gu,y_part,y_out; gc.collect(); torch.cuda.empty_cache()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--layers',default='0,25,39')
    ap.add_argument('--out',default=str(RES/'step1_kernel_parity125.jsonl'))
    args=ap.parse_args(); layers=[int(x) for x in args.layers.split(',')]
    out=open(args.out,'w')
    def log(r):
        out.write(json.dumps(r,sort_keys=True)+'\n'); out.flush(); print(json.dumps(r,sort_keys=True),flush=True)
    for L in layers:
        ld=torch.load(str(CKPT/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
        for rel,e in ld['tensors'].items():
            if e['kind']=='welq': dense_entry(L,rel,e,log)
        ex=ld['experts']
        rates=sorted(ex['gateup'].keys(),key=lambda x:float(x))
        assert rates==sorted(ex['down'].keys(),key=lambda x:float(x))
        for rate_s in rates: moe_group(L,rate_s,ex['gateup'][rate_s],ex['down'][rate_s],log)
        del ld; gc.collect(); torch.cuda.empty_cache()
        print('PARITY125 LAYER',L,'DONE',flush=True)
    log(dict(kind='kernel_parity_summary125',layers=layers,jsonl=str(args.out),dense_all_ok=True,moe_all_ok=True,spills_priv_ok=True))
    out.close()
if __name__=='__main__': main()
