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
ids=ref['k0_p0_ids']
# prep first token
eng.reset_state()
for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
eng.pre_step(ids[0]); torch.cuda.synchronize()
cfg=eng.cfg; H=eng.H; ext=eng.ext
attn_old=torch.empty(4096,dtype=torch.float32,device=dev)
ext.muse_rmsnorm(eng.b_h,eng.final_norm,eng.b_h,H,cfg.rms_norm_eps,2)
for L in (0,3,1,2):
 lay=eng.layers[L]; m=lay['mat']; nrm=lay['norms']
 # recompute xcur? skip; use current b_h as xcur for layer L only? Better do full sequential old forward up to L
# do full manual loop layer by layer, comparing both at each layer
xcur=eng.b_h
# reset to post-embed norm (eng.b_h currently final_norm applied! redo)
eng.pre_step(ids[0]); ext.muse_rmsnorm(xcur,eng.final_norm,xcur,H,cfg.rms_norm_eps,2)
xnext=eng.b_h2
for L in range(52):
 lay=eng.layers[L]; m=lay['mat']; nrm=lay['norms']
 ext.muse_norm_had512(xcur,nrm['input_ln'],eng.signs[H],eng.b_xrot,H,cfg.rms_norm_eps)
 eng._linear(eng.b_xrot,m['q'],eng.b_q)
 eng._linear(eng.b_xrot,m['k'],eng.b_k)
 eng._linear(eng.b_xrot,m['v'],eng.b_v)
 eng._linear(eng.b_xrot,m['agate'],eng.b_gate)
 ext.muse_kv_write(eng.b_k,eng.b_v,eng.inv_freq,lay['kc'],lay['vc'],lay['ks'],lay['vs'],eng.pos,1 if lay['local'] else 0,0,2048 if lay['local'] else eng.max_ctx,cfg.rms_norm_eps)
 # old attention
 ext.muse_attn_split(eng.b_q,eng.b_gate,lay['kc'],lay['vc'],lay['ks'],lay['vs'],eng.inv_freq,attn_old,eng.attn_pacc,eng.attn_pml,eng.pos,1 if lay['local'] else 0,0,cfg.rms_norm_eps,cfg.qk_scale_factor)
 torch.cuda.synchronize(); old=attn_old.clone()
 # new attention
 eng.ext_wmma.muse_attn_wmma_launch(eng.b_q,eng.b_gate,lay['kc'],lay['vc'],eng.inv_freq,eng.b_attn,eng.attn_pacc,eng.attn_pml,eng.attn_qh,eng.attn_qlo,eng.pos,1 if lay['local'] else 0,0,cfg.rms_norm_eps,cfg.qk_scale_factor,eng.max_ctx,1,1)
 torch.cuda.synchronize(); new=eng.b_attn.clone()
 d=(old-new).abs(); rel=d.norm().item()/old.norm().item(); cos=torch.nn.functional.cosine_similarity(old[None],new[None]).item()
 # per head rel
 hr=[]
 for h in range(32):
  o=old[h*128:(h+1)*128]; n=new[h*128:(h+1)*128]
  hr.append(((o-n).norm()/o.norm()).item())
 print('L',L,'local',lay['local'],'attn rel',f'{rel:.2e}','cos',f'{cos:.8f}','maxdiff',f'{d.max().item():.2e}','maxheadrel',f'{max(hr):.2e}','head0rel',f'{hr[0]:.2e}',flush=True)
 # continue with new attention output for rest to test? use new to progress
 ext.muse_had2048(eng.b_attn,eng.signs[4096],eng.b_xrot,4096)
 eng._linear(eng.b_xrot,m['o'],eng.b_o)
 ext.muse_postnorm_add_prenorm_had512(eng.b_o,nrm['post_attn_ln'],xcur,nrm['pre_ffn_ln'],eng.signs[H],xnext,eng.b_xrot,H,cfg.post_norm_eps,cfg.rms_norm_eps)
 eng._linear(eng.b_xrot,m['mgate'],eng.b_mg); eng._linear(eng.b_xrot,m['mup'],eng.b_mu)
 ext.muse_silu_had512(eng.b_mg,eng.b_mu,eng.signs[eng.inter],eng.b_xrot,eng.inter)
 eng._linear(eng.b_xrot,m['mdown'],eng.b_md)
 ext.muse_postnorm_add(eng.b_md,nrm['post_ffn_ln'],xnext,H,cfg.post_norm_eps)
 xcur,xnext=xnext,xcur
 if L>=6: break
