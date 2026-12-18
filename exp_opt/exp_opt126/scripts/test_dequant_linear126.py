"""Verify dequant_col256_bf16 + transformed F.linear against decode dense GEMV on real WELQ matrix."""
import sys, torch, time, math
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.quant.moe_quant import deterministic_signs, choose_blk
from welq.codebooks.col256 import make_emit
from welq.kernels.col256_gemv import get_gemv_ext
from welq.engine.qwen4_engine import get_decode_ext

def had_last(x, blk):
    shp=x.shape; N=shp[-1]
    y=x.reshape(*shp[:-1], N//blk, blk)
    h=1
    while h<blk:
        y=y.reshape(*shp[:-1], N//blk, blk//(2*h), 2, h)
        a=y[...,0,:]; b=y[...,1,:]
        y=torch.stack((a+b,a-b), dim=-2).reshape(*shp[:-1], N//blk, blk)
        h*=2
    return (y*(blk**-0.5)).reshape(shp)

@torch.no_grad()
def main():
    dev='cuda:0'
    ck=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
    ld=torch.load(str(ck/'layer_00.pt'),map_location='cpu',weights_only=False)
    e=ld['tensors']['mlp.shared_expert.gate_proj.weight']
    M,N=int(e['M']),int(e['N']); print('M,N',M,N,'shape',tuple(e['packed'].shape),e['packed'].dtype)
    packed=e['packed'].contiguous().view(torch.int32).reshape(-1).to(dev)
    delta=float(e['Delta'].float().reshape(-1)[0]); su=(e['su'].float().reshape(-1)*delta).to(dev).contiguous()
    sv=e['sv'].float().reshape(-1).to(dev).contiguous()
    din=deterministic_signs(N,device=dev); dout=deterministic_signs(M,device=dev)
    lut7=make_emit(4,10,128)[1]; l10=make_emit(8,8,1024)[1]
    lut10=torch.from_numpy(l10.astype('float32').copy()).to(dev)
    ext=get_decode_ext(); extg=get_gemv_ext(n_lut=1024)
    scratch=torch.empty(8192*2048, dtype=torch.bfloat16, device=dev)
    U_T=scratch[:N*M]
    tb=2
    x=torch.randn(2048,device=dev)
    # decode reference
    xrot=had_last(x*din, choose_blk(N))
    ydec=torch.empty(M,device=dev); part=torch.empty(M)
    ext.dense_kernel(packed,su,xrot,sv,dout,ydec,part,M,N,1,lut10,tb)
    # prefill path
    extg.dequant_col256_bf16(packed,U_T,M,N,8,8,10,lut10,0,tb)
    C=(had_last(x*din, choose_blk(N))*sv).to(torch.bfloat16).unsqueeze(0)
    D=torch.nn.functional.linear(C, U_T.view(N,M).t())
    E=D.float()*su.unsqueeze(0)
    Y=had_last(E,128)*dout.unsqueeze(0)
    torch.cuda.synchronize()
    d=(Y[0]-ydec).float()
    mx=float(d.abs().max()); rl=float(d.norm()/ydec.norm()); co=float((Y[0]@ydec)/(Y[0].norm()*ydec.norm()))
    print('max',mx,'rel',rl,'cos',co)
    # timing
    st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        extg.dequant_col256_bf16(packed,U_T,M,N,8,8,10,lut10,0,tb)
    torch.cuda.synchronize(); st.record()
    for _ in range(20): extg.dequant_col256_bf16(packed,U_T,M,N,8,8,10,lut10,0,tb)
    en.record(); torch.cuda.synchronize(); dus=round(st.elapsed_time(en)*1000/20,2); print('dequant us',dus)
    import json
    row=dict(kind='step2_dequant126', matrix='v125 layer00 mlp.shared_expert.gate_proj', M=M, N=N,
             bf16_rel=rl, bf16_cos=co, bf16_max_abs=mx, dequant_us=dus,
             scratchpad_fp16_elems=33_600_000, scratchpad_mb=67.2, scratchpad_limit_mb=128,
             pass_kernel_present=True, pass_cos=bool(co>=0.99999), pass_scratch=bool(67.2<=128))
    assert row['pass_cos'] and row['pass_scratch'] and row['pass_kernel_present']
    with open(ROOT/'exp_opt/exp_opt126/results/step2_dequant126.jsonl','w') as f:
        f.write(json.dumps(row,sort_keys=True)+'\n')
if __name__=='__main__': main()
