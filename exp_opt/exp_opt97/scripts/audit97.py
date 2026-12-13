"""exp97 Step0: toolchain versions, L1 shell hit-rate, BF16 cold-cache baselines, EXL3 kernel check."""
import sys,os,json,time,gc,torch,subprocess
sys.path[:0]=['../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from fastcore.pack import unpack8_fast
from pathlib import Path
WORK=Path('../exp_opt97/work'); RES=Path('../exp_opt97/results')
def median(v):
    v=sorted(v); return v[len(v)//2]
def main():
    t00=time.time()
    vers=dict(torch=torch.__version__,hip=getattr(torch.version,'hip',None))
    try:
        import triton; vers['triton']=triton.__version__
    except Exception as e: vers['triton']=f'unavailable {e}'
    try: vers['hipcc']=subprocess.run(['hipcc','--version'],capture_output=True,text=True).stdout.splitlines()[0]
    except Exception as e: vers['hipcc']=str(e)
    ri=subprocess.run(['rocminfo'],capture_output=True,text=True).stdout
    vers['device']=[l.strip() for l in ri.splitlines() if 'Marketing Name' in l and 'Radeon' in l]
    vers['gfx']=[l.strip() for l in ri.splitlines() if 'gfx' in l.lower()][:2]
    vers['torch_device']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print('VERSIONS',vers,flush=True)
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    lf=open(RES/'audit97.jsonl','a')
    lf.write(json.dumps(dict(kind='versions',**vers))+chr(10)); lf.flush()
    tot_le9=0; tot=0
    for proj,g in [('q','self_attn'),('k','self_attn'),('v','self_attn'),('o','self_attn'),('gate','mlp'),('up','mlp'),('down','mlp')]:
        key=f'model.layers.1.{g}.{proj}_proj'
        pu=ckpt['matrices'][key]['packed_u64']
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw,k=unpack8_fast(hi,lo)
        le9=int((k<=9).sum()); n=int(k.size); tot_le9+=le9; tot+=n
        rec=dict(kind='shells',key=key,n_codes=n,frac_k_le9=le9/n,mean_k=float(k.mean()),max_k=int(k.max()))
        lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
    lf.write(json.dumps(dict(kind='shells_total_L1',frac_k_le9=tot_le9/tot,n_codes=tot))+chr(10)); lf.flush()
    print('L1 overall k<=9 frac %.6f'%(tot_le9/tot),flush=True)
    del ckpt; gc.collect()
    import glob as _g
    sos=_g.glob('../exp_opt1/vendor/**/*.so',recursive=True)
    lf.write(json.dumps(dict(kind='exl3_kernel',so_files=sos[:5],available=len(sos)>0))+chr(10)); lf.flush()
    print('EXL3 .so files:',sos[:3],flush=True)
    shapes={'q_o':(4096,4096),'k_v':(1024,4096),'gate_up':(12288,4096),'down':(4096,12288)}
    for sname,(M,N) in shapes.items():
        wb=M*N*2
        ncopy=max(2,int(260e6//wb)+1)
        pool=[torch.randn(M,N,device='cuda:0',dtype=torch.bfloat16) for _ in range(ncopy)]
        x=torch.randn(1,N,device='cuda:0',dtype=torch.bfloat16)
        for i in range(10): torch.nn.functional.linear(x,pool[i%ncopy])
        torch.cuda.synchronize()
        times=[]; iters=60
        for it in range(iters):
            W=pool[it%ncopy]
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); y=torch.nn.functional.linear(x,W); e.record(); e.synchronize()
            times.append(s.elapsed_time(e)*1000)
            del y
        med=median(times)
        rec=dict(kind='bf16_baseline',shape=sname,M=M,N=N,ncopy=ncopy,pool_MB=round(ncopy*wb/1e6),median_us=round(med,1),
                 eff_GBs=round(wb/(med*1e-6)/1e9,1),pct_peak=round(wb/(med*1e-6)/640e9*100,1))
        lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
        del pool,x; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('AUDIT97 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
