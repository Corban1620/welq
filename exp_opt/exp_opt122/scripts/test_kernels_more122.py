import os,sys,json,time,math,gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts'),str(ROOT/'exp_opt/exp_opt122/scripts')]
import numpy as np, torch, torch.nn.functional as F
from test_kernels122 import get_ext, cmp, DEV, add_record
from packed118 import decode_welq_packed_float
from welq.codebooks.col256 import make_emit
from welq.quant.moe_quant import deterministic_signs, choose_blk

def lut_t(n,lut7=True):
 if lut7:
  _,l=make_emit(4,10,128)
 else:
  _,l=make_emit(4,10,1024)
 return torch.from_numpy(np.ascontiguousarray(l).astype(np.float32).copy()).to(DEV)

def main():
 ext=get_ext(); print('ext',flush=True)
 g=torch.Generator(device='cpu').manual_seed(2)

 # ---- GDN recurrent kernel test ----
 qkv=torch.randn(8192,generator=g).to(DEV); z=torch.randn(4096,generator=g).to(DEV)
 b=torch.randn(32,generator=g).to(DEV); a=torch.randn(32,generator=g).to(DEV)
 A_log=torch.randn(32,generator=g).to(torch.bfloat16).to(DEV)
 dt_bias=torch.randn(32,generator=g).to(torch.bfloat16).to(DEV)
 nw=torch.randn(128,generator=g).to(torch.bfloat16).to(DEV)
 state=torch.randn(32,128,128,generator=g).to(DEV)*0.1
 st_ref=state.clone(); out=torch.empty(4096,device=DEV)
 ext.gdn_recurrent(qkv,z,b,a,A_log,dt_bias,nw,state,out,1e-6)
 # ref per h
 qall=qkv[:2048].view(16,128); kall=qkv[2048:4096].view(16,128); vall=qkv[4096:].view(32,128)
 zz=z.view(32,128); oref=torch.empty(32,128,device=DEV)
 for h in range(32):
  kh=h//2
  q=qall[kh]; k=kall[kh]; v=vall[h]
  q=q*torch.rsqrt((q*q).sum()+1e-6); k=k*torch.rsqrt((k*k).sum()+1e-6); q=q/math.sqrt(128.0)
  beta=torch.sigmoid(b[h]); gg=-A_log[h].float().exp()*F.softplus(a[h].float()+dt_bias[h].float()); dec=gg.exp()
  S=st_ref[h]*dec
  kv=(S*k[:,None]).sum(0)
  delta=(v-kv)*beta
  S=S+k[:,None]*delta[None,:]
  st_ref[h]=S
  o=(S*q[:,None]).sum(0)
  var=(o*o).mean(); on=o*torch.rsqrt(var+1e-6); on=on*nw[h*0+0:0+1].new_zeros(0) if False else on
  on=on*nw.float()*torch.sigmoid(zz[h])
  oref[h]=on
 cmp(out,oref.reshape(-1),'gdn_recurrent')
 cmp(state,st_ref,'gdn_state')

 # ---- HC mix / add inj ----
 normed=torch.randn(8192,generator=g).to(DEV); up=torch.randn(8192,generator=g).to(DEV); mixed=torch.empty(2048,device=DEV)
 ext.hc_mix(normed,up,mixed)
 ref=(torch.sigmoid(up.view(4,2048))*normed.view(4,2048)).mean(0)
 cmp(mixed,ref,'hc_mix')
 h=torch.randn(8192,generator=g).to(DEV); sub=torch.randn(2048,generator=g).to(DEV); inj=torch.randn(4,generator=g).to(DEV); h2=h.clone()
 ext.hc_add_inj(h2,sub,inj)
 ref=h+(sub[None,:]*inj[:,None]).reshape(-1)
 cmp(h2,ref,'hc_add_inj')

 # ---- Router ----
 logits=torch.randn(256,generator=g).to(DEV); ids=torch.empty(8,dtype=torch.int32,device=DEV); wts=torch.empty(8,device=DEV)
 ext.router_topk(logits,ids,wts)
 p=torch.softmax(logits.float(),-1); topv,topi=torch.topk(p,8); topv=topv/topv.sum()
 idsmatch=bool((ids.long()==topi.long()).all())
 print('router ids match',idsmatch,'ids',ids.tolist(),'ref',topi.tolist())
 add_record('router_topk_ids', cos=1.0 if idsmatch else 0.0, rel=0.0, max_abs=0.0, passed=idsmatch, detail='ids exact')
 cmp(wts,topv,'router_wts')
 assert idsmatch

 # ---- PLE short conv kernel test over T tokens ----
 C=8192; W=torch.randn(C,1,4,generator=g).to(torch.bfloat16).to(DEV); wflat=W.view(C,4).contiguous()
 Ttok=7; xs=[torch.randn(C,generator=g).to(DEV)*0.1 for _ in range(Ttok)]
 gs=[torch.randn(C,generator=g).to(DEV)*0.1 for _ in range(Ttok)]
 state=torch.zeros(9*C,device=DEV); h=torch.zeros(C,device=DEV)
 outs=[]
 for t in range(Ttok):
  ext.ple_short_conv(gs[t],xs[t],wflat,state,h,C)
  seq=torch.stack([g if i==t else g*0 for i,g in enumerate(gs)],0)
 # reference full conv on stack xs [T,C] -> transpose [1,C,T]
 X=torch.stack(xs,0).T.contiguous().unsqueeze(0) # [1,C,T]
 Y=F.conv1d(X.float(),W.float(),bias=None,padding=9,groups=C,dilation=3)[:,:,:Ttok] # [1,C,T]
 Y=F.silu(Y)
 Xs=torch.stack(xs,0); Gs=torch.stack(gs,0)
 ref=(Gs.sum(0) + Y[0].sum(1))
 cmp(h,ref.reshape(-1),'ple_short_conv accum')
 state_ref=np.zeros((9,C),dtype=np.float32)
 # check state final = last 9 inputs zeros padded
 sref=torch.zeros(9,C,device=DEV)
 seq=list(reversed(xs))+[torch.zeros(C,device=DEV)]*(9-Ttok)
 for j in range(9): sref[j]=seq[8-j] if (8-j)<Ttok else 0
 # easier: state row j is x[t-9+j] at t=Ttok-1 = xs[Ttok-9+j] if >=0
 for j in range(9):
  idx=Ttok-9+j
  sref[j]= xs[idx] if idx>=0 else torch.zeros(C,device=DEV)
 cmp(state,sref.reshape(-1),'ple_short_conv state')

 # ---- Engram decode test on actual rows ----
 from welq.quant.engram_codec import NF4Codec, had128_matrix
 lutp=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/engram_nf4_lut.bin'
 levels=torch.from_numpy(np.fromfile(str(lutp),dtype='<f2').copy()).float().to(DEV)
 mm=np.memmap(str(ROOT/'exp_opt/exp_opt118/work_repo/engram_had128_nf4.bin'),dtype=np.uint8,mode='r',shape=(160003584,66))
 ids_sel=np.array([12345, 9876543, 55555, 100000000, 160000000, 42, 777, 88888, 999999, 20000000, 101, 202, 303, 404, 505, 606],dtype=np.int64)
 rows=torch.from_numpy(np.asarray(mm[ids_sel])).to(DEV).contiguous()
 H=had128_matrix(DEV,torch.float32)
 out=torch.empty(16*128,device=DEV)
 ext.engram_decode(rows,levels,H,out)
 nf4=NF4Codec(levels.cpu().float(),device=DEV)
 codes=torch.from_numpy(np.ascontiguousarray(rows[:, :64].cpu().numpy())).to(DEV)
 sb=torch.from_numpy(np.ascontiguousarray(rows[:, 64:66].cpu().numpy())).view(torch.float16).reshape(-1).to(DEV)
 ref=nf4.decode_packed(codes,sb).float().reshape(-1)
 cmp(out,ref,'engram_decode')

 # ---- INT6 lm_head kernel test on first Vt rows ----
 Vt=4096; HF=2816
 lm_path=ROOT/'exp_opt/exp_opt118/work_repo/lm_head_int6.bin'; meta=json.load(open(ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/lm_head_meta.json'))
 raw=np.memmap(str(lm_path),dtype=np.uint8,mode='r')
 payload=torch.from_numpy(np.asarray(raw[:Vt*1536]).reshape(Vt,1536).copy()).to(DEV)
 scales=torch.from_numpy(np.asarray(raw[meta['scales_offset']:meta['scales_offset']+Vt*2]).copy()).view(torch.float16).to(DEV)
 xx=torch.randn(2048,generator=g).to(DEV)
 # prewht H@x
 H2048=torch.ones((1,1),device=DEV)
 while H2048.shape[0]<2048: H2048=torch.cat([torch.cat([H2048,H2048],0),torch.cat([H2048,-H2048],0)],1)
 H2048=H2048*(2048**-0.5)
 xrot=torch.empty(2048,device=DEV); ext.prewht(xx,torch.empty(0,device=DEV),xrot,2048,2048)
 logits=torch.empty(Vt,device=DEV); ext.lmhead_int6_fast(payload,scales,xrot,logits,Vt,64)
 # ref deq bf16 = (q*sf).to(bf16)
 p=payload.cpu().numpy(); sc=scales.float()
 # decode q
 b=np.asarray(p).reshape(Vt,2048//4,3); b0=b[:,:,0].astype(np.int64); b1=b[:,:,1].astype(np.int64); b2=b[:,:,2].astype(np.int64)
 c0=b0&63; c1=((b0>>6)&3)|((b1&15)<<2); c2=((b1>>4)&15)|((b2&3)<<4); c3=(b2>>2)&63
 q=np.stack([c0,c1,c2,c3],-1).reshape(Vt,2048)-32
 deq=(torch.from_numpy(q).float().to(DEV)*sc[:,None]).to(torch.bfloat16).float()
 ref=deq@xrot
 cmp(logits,ref,'lmhead_int6_fast')

 # ---- MoE mixed kernel test on layer0 selected experts ----
 ld=torch.load(str(ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/layer_00.pt'),map_location='cpu',weights_only=False)
 ex=ld['experts']; rates=['2.0','2.5','3.0']; rate_map={}
 gu_off=[0]*256; dn_off=[0]*256; gu_k=[0]*256; gu_L=[0]*256; gu_nl=[0]*256; dn_k=[0]*256; dn_L=[0]*256; dn_nl=[0]*256
 gu_parts=[]; dn_parts=[]; gu_su=torch.empty(256,1024); gu_sv=torch.empty(256,2048); dn_su=torch.empty(256,2048); dn_sv=torch.empty(256,512)
 rate_of=torch.full((256,),-1,dtype=torch.int8)
 wo=0; cur=0
 for r,rate in enumerate(rates):
  grp=ex['gateup'][rate]; ids=list(grp['expert_ids']); E=len(ids); k=int(grp['k']); L=int(grp['L']); nl=int(grp['n_lut'])
  for i,eid in enumerate(ids):
   rate_of[eid]=r; gu_off[eid]=cur; gu_k[eid]=k; gu_L[eid]=L; gu_nl[eid]=nl
   arr=grp['packed'][i].reshape(-1).to(torch.int32) # shape nt,ncg,32,k
   gu_parts.append(arr); cur+=arr.numel()
   gu_su[eid]=(grp['su'][i].float()*float(grp['Delta'][i]))
   gu_sv[eid]=grp['sv'][i].float()
 wo=0
 for r,rate in enumerate(rates):
  grp=ex['down'][rate]; ids=list(grp['expert_ids']); E=len(ids); k=int(grp['k']); L=int(grp['L']); nl=int(grp['n_lut'])
  for i,eid in enumerate(ids):
   dn_off[eid]=wo; dn_k[eid]=k; dn_L[eid]=L; dn_nl[eid]=nl
   arr=grp['packed'][i].reshape(-1).to(torch.int32)
   dn_parts.append(arr); wo+=arr.numel()
   dn_su[eid]=grp['su'][i].float()*float(grp['Delta'][i])
   dn_sv[eid]=grp['sv'][i].float()
 print('flat words',cur,wo,flush=True)
 gp=torch.cat(gu_parts).to(torch.int32).to(DEV); dp=torch.cat(dn_parts).to(torch.int32).to(DEV)
 gu_off_t=torch.tensor(gu_off,dtype=torch.int32,device=DEV); dn_off_t=torch.tensor(dn_off,dtype=torch.int32,device=DEV)
 rate_t=rate_of.to(DEV)
 gu_su_t=gu_su.to(DEV); gu_sv_t=gu_sv.to(DEV); dn_su_t=dn_su.to(DEV); dn_sv_t=dn_sv.to(DEV)
 lut7=lut_t(0,True); lut10=lut_t(0,False)
 dout1024=deterministic_signs(1024,device=DEV); dout2048=deterministic_signs(2048,device=DEV); din512=deterministic_signs(512,device=DEV)
 # choose mixed top8 experts: pick 4 rate0,3 rate1,1 rate2
 ids_list=[0,1,2,3,2,8,13,116]
 ids_list_t=torch.tensor(ids_list,dtype=torch.int32,device=DEV)
 wts_r=torch.softmax(torch.randn(8,generator=g).to(DEV),-1)
 xm=torch.randn(2048,generator=g).to(DEV)*0.1
 xrotm=torch.empty(2048,device=DEV); din2048=deterministic_signs(2048,device=DEV)
 ext.prewht(xm,din2048,xrotm,2048,2048)
 ygu=torch.empty(8,1024,device=DEV)
 ext.moe_gateup_mixed(gp,gu_off_t,gu_su_t,gu_sv_t,dout1024,xrotm,ids_list_t,rate_t,ygu,lut7,lut10)
 yp=torch.empty(8,2048,device=DEV)
 ext.moe_down_mixed(dp,dn_off_t,dn_su_t,dn_sv_t,dout2048,ygu,din512,ids_list_t,wts_r,rate_t,yp,lut7,lut10)
 yo=torch.empty(2048,device=DEV); ext.moe_reduce8(yp,yo,2048)
 # ref: decode selected experts exact float
 ref=torch.zeros(2048,device=DEV)
 rate_gu={'2.0':ex['gateup']['2.0'],'2.5':ex['gateup']['2.5'],'3.0':ex['gateup']['3.0']}
 for ae,eid in enumerate(ids_list):
  # find group/local
  for rate in rates:
   grp=ex['gateup'][rate]; ia=list(grp['expert_ids'])
   if eid in ia: ig=ia.index(eid); gu=grp; break
  for rate in rates:
   grp=ex['down'][rate]; ia=list(grp['expert_ids'])
   if eid in ia: idn=ia.index(eid); dn=grp; break
  Wgu=decode_welq_packed_float(gu['packed'][ig:ig+1],gu['su'][ig:ig+1],gu['sv'][ig:ig+1],gu['Delta'][ig:ig+1],1024,2048,int(gu['k']),int(gu['L']),int(gu['n_lut']),device=DEV)[0].float()
  Wdn=decode_welq_packed_float(dn['packed'][idn:idn+1],dn['su'][idn:idn+1],dn['sv'][idn:idn+1],dn['Delta'][idn:idn+1],2048,512,int(dn['k']),int(dn['L']),int(dn['n_lut']),device=DEV)[0].float()
  yg=Wgu@xm; act=F.silu(yg[:512])*yg[512:]; yd=Wdn@act
  ref+=wts_r[ae]*yd
 cmp(yo,ref,'moe mixed')
 print('DONE MORE TESTS')

if __name__=='__main__': main()
