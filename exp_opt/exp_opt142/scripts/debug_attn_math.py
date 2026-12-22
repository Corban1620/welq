import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import os,sys,torch,math
sys.path[:0]=['/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3','/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt142/scripts']
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
torch.set_grad_enabled(False); dev=torch.device('cuda:0')
from welq.engine.muse_engine import MuseEngine
ref=torch.load(str(C.WORK/'ref142.pt'),weights_only=False)
eng=MuseEngine(str(C.CKPT),max_ctx=2048,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=False)
ids=ref['k0_p0_ids'][:21]; cfg=eng.cfg; H=eng.H; ext=eng.ext
eng.reset_state()
for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
attn_old=torch.empty(4096,dtype=torch.float32,device=dev)
# run manual full forward for 20 tokens with old path
for step,tok in enumerate(ids[:20]):
 eng.pre_step(tok); torch.cuda.synchronize(); xcur=eng.b_h; xnext=eng.b_h2
 ext.muse_rmsnorm(xcur,eng.final_norm,xcur,H,cfg.rms_norm_eps,2)
 for L in range(52):
  lay=eng.layers[L]; m=lay['mat']; nrm=lay['norms']
  ext.muse_norm_had512(xcur,nrm['input_ln'],eng.signs[H],eng.b_xrot,H,cfg.rms_norm_eps)
  eng._linear(eng.b_xrot,m['q'],eng.b_q); eng._linear(eng.b_xrot,m['k'],eng.b_k)
  eng._linear(eng.b_xrot,m['v'],eng.b_v); eng._linear(eng.b_xrot,m['agate'],eng.b_gate)
  ext.muse_kv_write(eng.b_k,eng.b_v,eng.inv_freq,lay['kc'],lay['vc'],lay['ks'],lay['vs'],eng.pos,1 if lay['local'] else 0,0,2048 if lay['local'] else eng.max_ctx,cfg.rms_norm_eps)
  # save qraw/gate for layer0 at final token
  if step==19 and L==0:
   qraw=eng.b_q.clone(); gate=eng.b_gate.clone(); kc=lay['kc'].clone(); vc=lay['vc'].clone(); pos=eng.pos.clone()
  ext.muse_attn_split(eng.b_q,eng.b_gate,lay['kc'],lay['vc'],lay['ks'],lay['vs'],eng.inv_freq,attn_old,eng.attn_pacc,eng.attn_pml,eng.pos,1 if lay['local'] else 0,0,cfg.rms_norm_eps,cfg.qk_scale_factor)
  ext.muse_had2048(attn_old,eng.signs[4096],eng.b_xrot,4096)
  eng._linear(eng.b_xrot,m['o'],eng.b_o)
  ext.muse_postnorm_add_prenorm_had512(eng.b_o,nrm['post_attn_ln'],xcur,nrm['pre_ffn_ln'],eng.signs[H],xnext,eng.b_xrot,H,cfg.post_norm_eps,cfg.rms_norm_eps)
  eng._linear(eng.b_xrot,m['mgate'],eng.b_mg); eng._linear(eng.b_xrot,m['mup'],eng.b_mu)
  ext.muse_silu_had512(eng.b_mg,eng.b_mu,eng.signs[eng.inter],eng.b_xrot,eng.inter)
  eng._linear(eng.b_xrot,m['mdown'],eng.b_md)
  ext.muse_postnorm_add(eng.b_md,nrm['post_ffn_ln'],xnext,H,cfg.post_norm_eps)
  xcur,xnext=xnext,xcur
 if step==19:
  # now at token20 inputs qraw/gate/cache captured from before attention? we saved before attn; run old and new on layer0 at pos19
  pass
 eng.pos.add_(1)
# We captured layer0 at token index19 pos=19; compare now standalone
# recompute old output for that layer using captured kc/vc/pos
ks=torch.zeros(2,dtype=torch.uint16,device=dev); vs=torch.zeros(2,dtype=torch.uint16,device=dev)
ext.muse_attn_split(qraw,gate,kc,vc,ks,vs,eng.inv_freq,attn_old,eng.attn_pacc,eng.attn_pml,pos,1,0,cfg.rms_norm_eps,cfg.qk_scale_factor)
eng.ext_wmma.muse_attn_wmma_launch(qraw,gate,kc,vc,eng.inv_freq,eng.b_attn,eng.attn_pacc,eng.attn_pml,eng.attn_qh,eng.attn_qlo,pos,1,0,cfg.rms_norm_eps,cfg.qk_scale_factor,eng.max_ctx,0,0)
torch.cuda.synchronize()
print('old/new rel',((attn_old-eng.b_attn).norm()/attn_old.norm()).item(),'max', (attn_old-eng.b_attn).abs().max().item())
# torch fp32 reference from captured qraw etc
q=qraw.view(32,128).float(); g=gate.view(32,128).float()
# norm q + rope local pos
inv=1.0/(500000.0**(torch.arange(0,128,2,device=dev,dtype=torch.float32)/128))
freq=pos.float()*inv
# old RoPE pairs halves
qnorm=q*torch.rsqrt((q*q).mean(-1,keepdim=True)+cfg.rms_norm_eps)*cfg.qk_scale_factor
q1=qnorm[:,:64]; q2=qnorm[:,64:]
c=freq.cos(); s=freq.sin()
qr=torch.cat([q1*c-q2*s, q2*c+q1*s],dim=-1)
# cache bf16 -> float in same layout [n,2,128]; local ring size 2048, nsel=20 positions0..19 slots0..19
nsel=20
n=kc.shape[0]
slots=torch.arange(0,nsel,device=dev)
# current token pos19 -> ii 0 tok19 slot19; ii19 tok0 slot0; keys set tokens0..19 in natural order; order irrelevant
K=kc[:nsel].view(torch.bfloat16).float().reshape(nsel,2,128); V=vc[:nsel].view(torch.bfloat16).float().reshape(nsel,2,128)
# attention for each q head with its kv head
outs=[]
for kh in range(2):
  qh=qr[kh*16:(kh+1)*16] # [16,128]
  Kk=K[:,kh,:]; Vv=V[:,kh,:]
  scores=(qh@Kk.t())*0.08838834764831845
  p=torch.softmax(scores,dim=-1)
  o=p@Vv
  outs.append(o)
oref=(torch.cat(outs,dim=0).reshape(4096))/(1.0+torch.exp(-g.reshape(4096)))
# compare old kernel and new kernel to oref
print('old vs torch ref rel',((attn_old-oref).norm()/oref.norm()).item(),'max',(attn_old-oref).abs().max().item())
print('new vs torch ref rel',((eng.b_attn-oref).norm()/oref.norm()).item(),'max',(eng.b_attn-oref).abs().max().item())
print('new qh vs qr rel', ((eng.attn_qh.float().view(32,128)-qr).norm()/qr.norm()).item())
# compare using qh float (fp16) in ref
o2=[]
qhalf=eng.attn_qh.float().view(32,128)
for kh in range(2):
 qh_=qhalf[kh*16:(kh+1)*16]; scores=(qh_@K[:,kh,:].t())*0.08838834764831845
 o2.append(torch.softmax(scores,-1)@V[:,kh,:])
oref2=torch.cat(o2,0).reshape(4096)/(1.0+torch.exp(-g.reshape(4096)))
print('new vs ref(qh fp16, V fp32) rel',((eng.b_attn-oref2).norm()/oref2.norm()).item())
# V half error
Vhalf=V.half().float(); K2=K
o3=[]
for kh in range(2):
 qh_=qhalf[kh*16:(kh+1)*16]; scores=(qh_@K2[:,kh,:].t())*0.08838834764831845
 o3.append(torch.softmax(scores,-1)@Vhalf[:,kh,:])
oref3=torch.cat(o3,0).reshape(4096)/(1.0+torch.exp(-g.reshape(4096)))
print('new vs ref(qh fp16, V fp16) rel',((eng.b_attn-oref3).norm()/oref3.norm()).item())
print('V half rel',((Vhalf-V).norm()/V.norm()).item(),'K half rel',((K.half().float()-K).norm()/K.norm()).item())
