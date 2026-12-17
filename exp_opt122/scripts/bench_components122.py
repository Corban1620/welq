import time, torch
from welq.engine.qwen4_engine import Qwen4Engine, V121
e=Qwen4Engine(V121,verbose=False)
ext=e.ext; dev=e.device
# collect dense matrices by shape
buckets={}
for lay in e.layers:
    names=[]
    if lay['type']=='gdn': names += ['qkv','z','oproj']
    else: names += ['q_proj','k_proj','v_proj','o_proj']
    names += ['shared_gate','shared_up','shared_down']
    for nm in names:
        dm=lay[nm]; buckets.setdefault((dm['M'],dm['N'],nm),[]).append(dm)
# make xrot/y buffers per shape
st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
# warm
for key,dms in buckets.items():
    M,N,nm=key; x=torch.randn(N,device=dev); y=torch.empty(M,device=dev)
    dm=dms[0]
    ext.dense_linear(dm['packed'],dm['su'],x,dm['sv'],e.signs[M],y,e.partials,M,N,dm['sk'],e.lut10)
torch.cuda.synchronize()
print('DENSE per-shape sweep (ms per token across all layers of that matrix type):')
for key,dms in buckets.items():
    M,N,nm=key; x=torch.randn(N,device=dev); y=torch.empty(M,device=dev)
    line=[]
    for sk in (1,4,8,16):
        if sk==1 and (M,N) in [(8192,2048)]: pass
        torch.cuda.synchronize(); st.record()
        for _ in range(5):
            for dm in dms:
                ext.dense_linear(dm['packed'],dm['su'],x,dm['sv'],e.signs[M],y,e.partials,M,N,sk,e.lut10)
        en.record(); torch.cuda.synchronize()
        line.append(round(st.elapsed_time(en)/5,3))
    print(nm,M,N,'count',len(dms),'sk1/4/8/16 ms',line,flush=True)
# raw gemv benchmark: HC down all 80 matrices modes
downs=[]; ups=[]
for lay in e.layers:
    downs += [lay['attn_hc']['down'], lay['mlp_hc']['down']]
    ups += [lay['attn_hc']['up'], lay['mlp_hc']['up']]
downs.append(e.fixed['down']); ups.append(e.fixed['up'])
xin=torch.randn(8192,device=dev); wout=torch.empty(256,device=dev); wout2=torch.empty(8192,device=dev)
for mode in (1,2):
    for _ in range(2): 
        for w in downs: ext.gemv_bf16(xin,w,wout,256,8192,mode,1)
    torch.cuda.synchronize(); st.record()
    for _ in range(5):
        for w in downs: ext.gemv_bf16(xin,w,wout,256,8192,mode,1)
    en.record(); torch.cuda.synchronize(); print('hc_down mode',mode,'ms/token',round(st.elapsed_time(en)/5,3),flush=True)
xin2=torch.randn(256,device=dev)
for _ in range(2):
    for w in ups: ext.gemv_bf16(xin2,w,wout2,8192,256,0,0)
torch.cuda.synchronize(); st.record()
for _ in range(5):
    for w in ups: ext.gemv_bf16(xin2,w,wout2,8192,256,0,0)
en.record(); torch.cuda.synchronize(); print('hc_up warprow ms/token',round(st.elapsed_time(en)/5,3),flush=True)
