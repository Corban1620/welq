from __future__ import annotations
import os,sys,time,json,argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt142/scripts')]
import numpy as np, torch
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
def gpu_ms_graph(g,n=50):
 s=torch.cuda.Event(True); e=torch.cuda.Event(True); torch.cuda.synchronize()
 s.record()
 for _ in range(n): g.replay()
 e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/n
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--tag',default='base'); ap.add_argument('--no-draft',action='store_true'); ap.add_argument('--qsplit',type=int,default=1); ap.add_argument('--psplit',type=int,default=1); args=ap.parse_args()
 torch.set_grad_enabled(False); dev=torch.device('cuda:0')
 from welq.engine.muse_engine import MuseEngine
 from welq.engine.muse_dflash2 import MuseDFlash2
 out=C.RES/f'bench_full142_{args.tag}.jsonl'
 if out.exists(): out.unlink()
 eng=MuseEngine(str(C.CKPT),max_ctx=8448,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
 for lay in eng.layers: lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
 eng.reset_state(); eng.capture_graph(); eng.reset_state()
 # warm up GPU clocks
 for _ in range(150): eng.graph.replay()
 torch.cuda.synchronize()
 for ctx in (128,2048,8192):
  eng.pos.fill_(ctx); eng.tok.fill_(200000)
  for _ in range(5): eng.graph.replay()
  g=gpu_ms_graph(eng.graph,n=60)
  # live wall: pre_step+replay+argmax
  tw=[]
  for _ in range(30):
   eng.pos.fill_(ctx); t0=time.perf_counter(); eng.pre_step(200000); eng.graph.replay(); a=int(eng.get_argmax()); tw.append((time.perf_counter()-t0)*1000)
  wall=float(np.median(tw))
  rec=dict(kind='bench_k0_142',tag=args.tag,ctx=ctx,gpu_ms=round(g,4),wall_ms=round(wall,4),
           tok_s_gpu=round(1000/g,2),tok_s_live=round(1000/wall,2))
  C.append(out,rec); print('[k0]',ctx,'gpu',round(g,3),'wall',round(wall,3),'tok',rec['tok_s_gpu'],rec['tok_s_live'],flush=True)
 # MR8/MR16
 eng.ensure_mr(); eng.capture_mr_graphs((8,)); torch.cuda.synchronize()
 for MR in (8,):
  for ctx in (128,2048):
   eng._mr_pos_cpu[0]=ctx-1; eng.mr_pos.copy_(eng._mr_pos_cpu); eng.mr_pos_val=ctx-1
   for _ in range(3): eng.mr_graphs[MR].replay()
   g=gpu_ms_graph(eng.mr_graphs[MR],n=30)
   C.append(out,dict(kind='bench_mr_142',tag=args.tag,MR=MR,ctx=ctx,gpu_ms=round(g,4),tok_s=round(1000*MR/g,2)))
   print('[mr]',MR,ctx,round(g,3),'ms',round(1000*MR/g,2),'tok/s',flush=True)
 if not args.no_draft:
  df=MuseDFlash2(eng,assistant_path=str(C.ASSIST),build_dir=str(C.VBUILD),verbose=False)
  for ctx in (128,2048):
   for lay in eng.layers: lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
   for lay in df.layers: lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
   win=df.window; df.ctx_pos.fill_(-10**9); positions=torch.arange(max(0,ctx-win),ctx,dtype=torch.long,device=dev)
   df.ctx_pos.index_copy_(0,torch.remainder(positions,win),positions); df.pos=ctx; df.taps_count=ctx
   for _ in range(3): d,c=df.draft(200000,ctx)
   torch.cuda.synchronize()
   s=torch.cuda.Event(True); e=torch.cuda.Event(True); n=50
   t0=time.perf_counter(); s.record()
   for _ in range(n): d,c=df.draft(200000,ctx)
   e.record(); torch.cuda.synchronize(); dt=(time.perf_counter()-t0)*1000/n; g=s.elapsed_time(e)/n
   C.append(out,dict(kind='bench_draft_142',tag=args.tag,ctx=ctx,gpu_ms=round(g,4),wall_ms=round(dt,4),draft_ids=d,c0=round(float(c[0]),6)))
   print('[draft]',ctx,'gpu',round(g,3),'wall',round(dt,3),flush=True)
 print('BENCH_FULL142 DONE',args.tag,flush=True)
if __name__=='__main__': main()
