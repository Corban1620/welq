import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import os,sys,torch
sys.path[:0]=['/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3','/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt142/scripts']
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
torch.set_grad_enabled(False); dev=torch.device('cuda:0')
from welq.engine.muse_engine import MuseEngine
ref=torch.load(str(C.WORK/'ref142.pt'),weights_only=False)
eng=MuseEngine(str(C.CKPT),max_ctx=2048,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=False)
ids=ref['k0_p0_ids'][:20]
cfg=eng.cfg; H=eng.H; ext=eng.ext
eng.reset_state()
for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
attn_old=torch.empty(4096,dtype=torch.float32,device=dev)
for step,tok in enumerate(ids):
 eng.pre_step(tok); torch.cuda.synchronize()
 xcur=eng.b_h; xnext=eng.b_h2
 last = (step==len(ids)-1)
 ext.muse_rmsnorm(xcur,eng.final_norm,xcur,H,cfg.rms_norm_eps,2)
 maxrel=[0.0,0.0]
 for L in range(52):
  lay=eng.layers[L]; m=lay['mat']; nrm=lay['norms']
  ext.muse_norm_had512(xcur,nrm['input_ln'],eng.signs[H],eng.b_xrot,H,cfg.rms_norm_eps)
  eng._linear(eng.b_xrot,m['q'],eng.b_q); eng._linear(eng.b_xrot,m['k'],eng.b_k)
  eng._linear(eng.b_xrot,m['v'],eng.b_v); eng._linear(eng.b_xrot,m['agate'],eng.b_gate)
  ext.muse_kv_write(eng.b_k,eng.b_v,eng.inv_freq,lay['kc'],lay['vc'],lay['ks'],lay['vs'],eng.pos,1 if lay['local'] else 0,0,2048 if lay['local'] else eng.max_ctx,cfg.rms_norm_eps)
  ext.muse_attn_split(eng.b_q,eng.b_gate,lay['kc'],lay['vc'],lay['ks'],lay['vs'],eng.inv_freq,attn_old,eng.attn_pacc,eng.attn_pml,eng.pos,1 if lay['local'] else 0,0,cfg.rms_norm_eps,cfg.qk_scale_factor)
  out_use=attn_old
  if last:
   eng.ext_wmma.muse_attn_wmma_launch(eng.b_q,eng.b_gate,lay['kc'],lay['vc'],eng.inv_freq,eng.b_attn,eng.attn_pacc,eng.attn_pml,eng.attn_qh,eng.attn_qlo,eng.pos,1 if lay['local'] else 0,0,cfg.rms_norm_eps,cfg.qk_scale_factor,eng.max_ctx,0,0)
   torch.cuda.synchronize()
   rel=((attn_old-eng.b_attn).norm()/attn_old.norm()).item()
   if rel>maxrel[1]: maxrel=[(rel,L),maxrel[1]]
  ext.muse_had2048(out_use,eng.signs[4096],eng.b_xrot,4096)
  eng._linear(eng.b_xrot,m['o'],eng.b_o)
  ext.muse_postnorm_add_prenorm_had512(eng.b_o,nrm['post_attn_ln'],xcur,nrm['pre_ffn_ln'],eng.signs[H],xnext,eng.b_xrot,H,cfg.post_norm_eps,cfg.rms_norm_eps)
  eng._linear(eng.b_xrot,m['mgate'],eng.b_mg); eng._linear(eng.b_xrot,m['mup'],eng.b_mu)
  ext.muse_silu_had512(eng.b_mg,eng.b_mu,eng.signs[eng.inter],eng.b_xrot,eng.inter)
  eng._linear(eng.b_xrot,m['mdown'],eng.b_md)
  ext.muse_postnorm_add(eng.b_md,nrm['post_ffn_ln'],xnext,H,cfg.post_norm_eps)
  xcur,xnext=xnext,xcur
  if last and L in (0,1,2,3): pass
 if last:
  print('last step pos',eng.pos.item(),'max attn rel',maxrel,flush=True)
 eng.pos.add_(1)
