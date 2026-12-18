import os,sys,math
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt122/scripts')]
import torch
from test_kernels122 import get_ext, cmp, DEV, add_record

def rope_ref(x,cos,sin,pos):
 # x [...,head_dim] transform first64
 xr=x[..., :64].clone()
 c=cos[pos] # [64]
 s=sin[pos]
 first=xr[..., :32]; second=xr[..., 32:]
 out=x.clone()
 out[..., :32]=first*c[:32]-second*s[:32]
 out[..., 32:64]=second*c[32:]+first*s[32:]
 return out

def main():
 ext=get_ext(); print('ext',flush=True)
 g=torch.Generator(device='cpu').manual_seed(7)
 maxlen=2200
 cos=torch.randn(maxlen,64,generator=g).to(DEV); sin=torch.randn(maxlen,64,generator=g).to(DEV)
 pos=torch.tensor([1234],dtype=torch.int32,device=DEV)
 qp=torch.randn(8192,generator=g).to(DEV); qw=torch.randn(256,generator=g).to(torch.bfloat16).to(DEV)
 qbuf=torch.empty(16,256,device=DEV); gate=torch.empty(16,256,device=DEV)
 ext.qsa_q_norm_rope(qp,qw,cos,sin,pos,qbuf,gate,1e-6)
 q4=qp.view(16,512); qr=q4[:,:256]; gr=q4[:,256:]
 rstd=(qr.pow(2).mean(-1,keepdim=True)+1e-6).rsqrt(); qn=qr*rstd*(1+qw.float())
 qref=rope_ref(qn,cos,sin,1234)
 cmp(qbuf,qref,'qsa q_norm_rope'); cmp(gate,gr,'qsa gate')
 kp=torch.randn(512,generator=g).to(DEV); vp=torch.randn(512,generator=g).to(DEV); kw=torch.randn(256,generator=g).to(torch.bfloat16).to(DEV)
 kc=torch.zeros(maxlen,2,256,device=DEV); vc=torch.zeros(maxlen,2,256,device=DEV)
 ext.qsa_kv_norm_rope_cache(kp,vp,kw,cos,sin,pos,kc,vc,maxlen,1e-6)
 kr=kp.view(2,256); rstd=(kr.pow(2).mean(-1,keepdim=True)+1e-6).rsqrt(); kn=kr*rstd*(1+kw.float())
 kref=rope_ref(kn,cos,sin,1234)
 cmp(kc[1234],kref,'qsa kv k'); cmp(vc[1234],vp.view(2,256),'qsa kv v')
 # indexer
 qk_out=torch.randn(640,generator=g).to(DEV); qln=torch.randn(128,generator=g).to(torch.bfloat16).to(DEV)
 qidx=torch.empty(4,128,device=DEV)
 ext.qsa_indexer_q(qk_out,qln,cos,sin,pos,qidx,1e-6)
 qi=qk_out[:512].view(4,128); rstd=(qi.pow(2).mean(-1,keepdim=True)+1e-6).rsqrt(); qin=qi*rstd*(1+qln.float())
 qiref=rope_ref(qin,cos,sin,1234)
 cmp(qidx,qiref,'qsa indexer q')
 kln=torch.randn(128,generator=g).to(torch.bfloat16).to(DEV)
 tail=torch.zeros(4,128,device=DEV); gk=torch.zeros(600,128,device=DEV)
 # test k update sequential positions 0..8 and compare group0/1 keys
 kraw_all=torch.randn(9,128,generator=g).to(DEV)
 for t in range(9):
  qk_t=torch.zeros(640,device=DEV); qk_t[512:]=kraw_all[t]
  pos[0]=t
  ext.qsa_indexer_k_update(qk_t,kln,cos,sin,pos,tail,gk,1e-6)
 # group0 mean k0..3 rope at pos0; group1 mean k4..7 rope at pos4
 for gg in (0,1):
  mean=kraw_all[gg*4:(gg+1)*4].mean(0)
  rstd=(mean.pow(2).mean()+1e-6).rsqrt(); kn=mean*rstd*(1+kln.float())
  kref=rope_ref(kn[None,:],cos,sin,gg*4)[0]
  cmp(gk[gg],kref,f'qsa group key g{gg}')
 # select and attention sparse test
 maxg=600; Gmax=maxlen//4+2
 qidx2=torch.randn(4,128,generator=g).to(DEV)
 gkeys=torch.randn(Gmax,128,generator=g).to(DEV)
 scores=torch.empty(4096,device=DEV); sel=torch.empty(2051,dtype=torch.int32,device=DEV)
 # make qk/vc for maxlen dense random
 qbuf2=torch.randn(16,256,generator=g).to(DEV)
 kc2=torch.randn(maxlen,2,256,generator=g).to(DEV)*0.1
 vc2=torch.randn(maxlen,2,256,generator=g).to(DEV)*0.1
 pacc=torch.empty(16*32*256,device=DEV); pm=torch.empty(16*32,device=DEV); pl=torch.empty(16*32,device=DEV)
 out=torch.empty(16*256,device=DEV)
 for ptest in (2059,2060,2047,128):
  pos[0]=ptest
  G=(ptest+1)//4; tailn=(ptest+1)&3
  if G>512:
   ext.qsa_select(qidx2,gkeys,scores,pos,sel,maxg)
   sc_ref=(torch.relu(qidx2[None,:,:]@gkeys[:G].T.unsqueeze(0)).sum(1)/math.sqrt(128))**0  # placeholder
   dots=(qidx2.float()@gkeys[:G].T.float()) # [4,G]
   sc_ref=torch.relu(dots).sum(0)/math.sqrt(128)
   cmp(scores[:G],sc_ref,'scores')
   topi=torch.topk(sc_ref,512).indices
   set_ref=set()
   for gg in topi.tolist():
    for kk in range(4): set_ref.add(gg*4+kk)
   for kk in range(tailn): set_ref.add(G*4+kk)
   sel_n=2048+tailn
   set_eng=set(sel[:sel_n].tolist())
   setmatch=bool(set_ref==set_eng)
   print('pos',ptest,'G',G,'tail',tailn,'set match',setmatch,'onlyref',list(set_ref-set_eng)[:5],'onlyeng',list(set_eng-set_ref)[:5])
   add_record(f'qsa_select_set_pos{ptest}', cos=1.0 if setmatch else 0.0, rel=0.0, max_abs=0.0, passed=setmatch, detail=f'G={G} tail={tailn} exact selected set')
   assert setmatch
  else:
   sel_n=ptest+1
  ext.qsa_attn_pass1(qbuf2,kc2,vc2,sel,pos,pacc,pm,pl)
  ext.qsa_attn_pass2(pacc,pm,pl,out)
  # reference attention over selected tokens
  if G>512:
   toks=sel[:sel_n].long()
  else:
   toks=torch.arange(sel_n,device=DEV)
  qh=qbuf2.view(16,256)
  nsel=toks.numel()
  ref=torch.empty(16,256,device=DEV)
  for h in range(16):
   kh=h//8; K=kc2[toks,kh,:]; V=vc2[toks,kh,:]
   sc=(K@qh[h])*0.0625
   pr=torch.softmax(sc.float(),0)
   ref[h]=pr@V
  cmp(out,ref.reshape(-1),f'qsa attn pos {ptest}')
 print('QSA DONE')
if __name__=='__main__': main()
