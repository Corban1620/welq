import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; sg=e.signs
lay=next(l for l in e.layers if l['type']=='qsa')
sk=16
x=torch.randn(2048,device=dev); mixed=torch.randn(2048,device=dev)
p0=torch.randn(8192*sk,device=dev); p1=torch.randn(512*sk,device=dev); p2=torch.randn(512*sk,device=dev)
q0=torch.empty(8192,device=dev); k0=torch.empty(512,device=dev); v0=torch.empty(512,device=dev); qk0=torch.empty(640,device=dev)
q1=torch.empty_like(q0); k1=torch.empty_like(k0); v1=torch.empty_like(v0); qk1=torch.empty_like(qk0)
# old projections
ext.dense_multi3(lay['q_proj']['packed'],lay['q_proj']['su'],x,lay['q_proj']['sv'],sg[8192],q0,p0,8192,
                 lay['k_proj']['packed'],lay['k_proj']['su'],lay['k_proj']['sv'],sg[512],k0,p1,512,
                 lay['v_proj']['packed'],lay['v_proj']['su'],lay['v_proj']['sv'],sg[512],v0,p2,512,2048,sk,e.lut10,e.tb_mode)
ext.dense_epi3(p0,lay['q_proj']['su'],sg[8192],q0,8192,sk,p1,lay['k_proj']['su'],sg[512],k0,512,sk,p2,lay['v_proj']['su'],sg[512],v0,512,sk)
ext.gemv_int8(mixed,lay['idx_q'],lay['idx_scale'],qk0,640,2048)
# new
ext.dense_multi3(lay['q_proj']['packed'],lay['q_proj']['su'],x,lay['q_proj']['sv'],sg[8192],q1,p0,8192,
                 lay['k_proj']['packed'],lay['k_proj']['su'],lay['k_proj']['sv'],sg[512],k1,p1,512,
                 lay['v_proj']['packed'],lay['v_proj']['su'],lay['v_proj']['sv'],sg[512],v1,p2,512,2048,sk,e.lut10,e.tb_mode)
ext.qsa_epi3_idx(p0,lay['q_proj']['su'],sg[8192],q1,sk,p1,lay['k_proj']['su'],sg[512],k1,sk,p2,lay['v_proj']['su'],sg[512],v1,sk,mixed,lay['idx_q'],lay['idx_scale'],qk1)
torch.cuda.synchronize()
for nm,a,b in [('q',q0,q1),('k',k0,k1),('v',v0,v1),('qk',qk0,qk1)]:
 d=(a-b).abs(); print(nm,'max',float(d.max()),'rel',float(d.norm()/(b.norm()+1e-30)))
# test post fused against old prep+idxnorm for one or more pos including group completion
for pos in (5,11):
 e.pos.fill_(pos)
 # init caches/tail/gk zeros
 kc0=torch.zeros_like(lay['kcache']); vc0=torch.zeros_like(lay['vcache']); ks=torch.zeros_like(lay['kscale']); vs=torch.zeros_like(lay['vscale'])
 kc1=torch.zeros_like(kc0); vc1=torch.zeros_like(vc0)
 qbuf0=torch.empty(4096,device=dev); gate0=torch.empty(4096,device=dev); qbuf1=torch.empty_like(qbuf0); gate1=torch.empty_like(gate0)
 qk=torch.randn(640,device=dev)
 qidx0=torch.empty(512,device=dev); qidx1=torch.empty_like(qidx0)
 tail0=torch.zeros(4,128,device=dev); tail1=torch.zeros_like(tail0); gk0=torch.zeros(lay['group_keys'].shape,device=dev); gk1=torch.zeros_like(gk0)
 ext.qsa_prep_fused(q0,lay['q_norm_w'],k0,v0,lay['k_norm_w'],e.cos_tab,e.sin_tab,e.pos,kc0,vc0,ks,vs,mixed,lay['idx_q'],lay['idx_scale'],qbuf0,gate0,qk0,1e-6,e.kv_mode)
 ext.qsa_indexer_norm(qk,lay['idx_qln'],lay['idx_kln'],e.cos_tab,e.sin_tab,e.pos,qidx0,tail0,gk0,1e-6)
 ext.qsa_post_fused(q1,lay['q_norm_w'],k1,v1,lay['k_norm_w'],e.cos_tab,e.sin_tab,e.pos,kc1,vc1,ks,vs,qbuf1,gate1,qk,lay['idx_qln'],lay['idx_kln'],qidx1,tail1,gk1,1e-6,e.kv_mode)
 torch.cuda.synchronize()
 for nm,a,b in [('qbuf',qbuf0,qbuf1),('gate',gate0,gate1),('kc',kc0,kc1),('vc',vc0,vc1),('qidx',qidx0,qidx1),('tail',tail0,tail1),('gk',gk0,gk1)]:
  d=(a-b).abs(); print('pos',pos,nm,'max',float(d.max()))
