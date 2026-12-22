from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import os,sys,time,json,argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt142/scripts')]
import numpy as np, torch
import common142 as C
def ev_ms(fn,n=20,warm=3):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
 for _ in range(n): fn()
 e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)/n
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--tag',default='a'); args=ap.parse_args()
 torch.set_grad_enabled(False); dev=torch.device('cuda:0')
 from welq.engine.muse_engine import MuseEngine
 eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True)
 out=C.RES/f'micro_dense142_{args.tag}.jsonl'
 if out.exists(): out.unlink()
 # find representative matrices by name/rate
 def get(nm,rate):
  for lay in eng.layers:
   dm=lay['mat'][nm]
   if abs(dm['bpw']-rate)<1e-6: return dm,lay
  raise KeyError((nm,rate))
 x=torch.randn(max(19968,6656),dtype=torch.float32,device=dev)
 for nm,rate in [('q',2.5),('agate',2.5),('mdown',2.5),('mgate',2.5),('mup',2.0),('q',3.0),('mdown',3.0),('o',3.0),('o',4.0),('k',4.0),('v',4.0)]:
  dm,lay=get(nm,rate); buf=torch.empty(dm['M'],dtype=torch.float32,device=dev)
  # baseline current _linear
  base=eng._linear(x[:dm['N']],dm,buf).clone(); tbase=ev_ms(lambda: eng._linear(x[:dm['N']],dm,buf),n=20)
  wb=dm['packed'].numel()*dm['packed'].element_size()
  C.append(out,dict(kind='dense_base',name=nm,rate=rate,M=dm['M'],N=dm['N'],direct=bool(dm['direct']),k=dm['k'],k2=dm['k_alt'],
                    sk=dm['sk'],grid=dm['grid'],bytes=int(wb),ms=round(tbase,4),gb_s=round(wb/tbase/1e6,1)))
  print(nm,rate,'base',round(tbase,3),'ms',round(wb/tbase/1e6,1),'GB/s sk',dm['sk'],'grid',dm['grid'],flush=True)
  ext=eng.gemv[dm['logn']]
  if dm.get('direct'):
   res=[]
   for sk in (8,16,24,32,48,64):
    for gmul in (1,2):
     gn=max(1,((dm['M']//256)*sk+7)//8)*gmul
     if sk*gn and gn>4096: continue
     try:
      def go():
       obj=torch.empty(1,device=dev) if False else None
       ext.launch_dense_lds64(dm['packed'],dm['su'],x[:dm['N']],dm['sv'],dm['dout'],buf,
          eng.partials_direct, dm['tab'],dm['k'],dm['L'],dm['M'],dm['N'],1,sk,gn)
      go(); torch.cuda.synchronize(); d=(buf-base).abs().max().item()
      t=ev_ms(go,n=15,warm=2)
      res.append((t,sk,gn,d))
     except Exception as e: print('err',e)
   res.sort()
   for t,sk,gn,d in res[:6]:
    C.append(out,dict(kind='dense_sweep_direct',name=nm,rate=rate,M=dm['M'],N=dm['N'],sk=sk,grid=gn,ms=round(t,4),gb_s=round(wb/t/1e6,1),maxdiff=d))
   print('  best',[(round(t,3),sk,gn,round(d,5)) for t,sk,gn,d in res[:5]],flush=True)
  if dm['k_alt']==0 and not dm.get('direct') and dm['k']==8:
   # 4.0 lut4k fused epilogue sweep
   res=[]
   for sk in (16,32,64,128):
    for gn in (8,16,32,64,96,128):
     try:
      def go(): ext.launch_dense_lut4k(dm['packed'],dm['su'],x[:dm['N']],dm['sv'],dm['dout'],buf,eng.partials_direct,dm['lut'],dm['k'],dm['L'],dm['M'],dm['N'],sk,gn)
      go(); torch.cuda.synchronize(); d=(buf-base).abs().max().item()
      t=ev_ms(go,n=15,warm=2); res.append((t,sk,gn,d))
     except Exception as e: pass
   res.sort()
   for t,sk,gn,d in res[:6]: C.append(out,dict(kind='dense_sweep_lut4k',name=nm,rate=rate,M=dm['M'],N=dm['N'],sk=sk,grid=gn,ms=round(t,4),gb_s=round(wb/t/1e6,1),maxdiff=d))
   print('  lut4k best',[(round(t,3),sk,gn,round(d,5)) for t,sk,gn,d in res[:6]],flush=True)
 print('MICRO_DENSE DONE')
if __name__=='__main__': main()
