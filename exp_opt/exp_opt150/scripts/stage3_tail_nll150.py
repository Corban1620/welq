"""exp150 extended Stage3 tail polish (3.0): zero-leakage cal_sc_muse final_norm NLL.

Optimizes the BF16 final_norm weights with Adam on true-token NLL over calibration
windows only: 16 cached zero-leakage cal windows (w0-2 train, w3 val) plus 44
additional cal windows (anchors/spread; train first 1023 tokens each) and the tail
w35 train / w37 val windows. Requires the calibration hidden caches produced during
Step0/Stage3 diagnostics (cal16_hidden_30.pt, cal_more_hidden_30.pt,
tail150_hidden_30.pt) and initializes from the prior tail-polish candidate
(fn_big30_saved.pt). Selected by held-out val KL on cal w3 + tail w37; zero eval/WT2
data are used. 32 steps lr=1e-3, best step 30; 3.0 WT2 PPL improves ~0.023.
"""
import os,sys,json,time,gc,argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF']=''; os.environ['MALLOC_ARENA_MAX']='1'
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt150/scripts')]
import numpy as np, torch, torch.nn.functional as F
import common150 as C
from welq.models.muse_glimmer import MuseConfig, final_norm, dequant_hwres_head
from welq.io.checkpoint import load_struct_safetensors
dev=torch.device('cuda:0'); CKPT=C.CKPT_30

@torch.no_grad()
def val_kl(Xv,mv,g_bf,Whead,cfg,mmap,chunk=64):
    mult=cfg.output_multiplier; cap=cfg.final_logit_softcapping; tot=0.; n=0
    for x,m in zip(Xv,mv):
        if m['split']!='val': continue
        T=x.shape[0]-1; mm,off=mmap[m['key']]
        for a in range(0,T,chunk):
            b=min(T,a+chunk)
            h=final_norm(x[a:b].to(dev),g_bf,cfg).to(torch.bfloat16)
            lg=F.linear(h,Whead).float(); lg=torch.tanh(lg*mult/cap)*cap; ql=torch.log_softmax(lg,-1)
            tl=torch.from_numpy(np.asarray(mm[off+a:off+b])).float().to(dev); tl=tl-torch.logsumexp(tl,1,keepdim=True)
            tot+=float((tl.exp()*(tl-ql)).sum().item()); n+=b-a; del h,lg,ql,tl
    return tot/max(1,n),n

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=10); ap.add_argument('--lr',type=float,default=5e-4); ap.add_argument('--chunk',type=int,default=64); ap.add_argument('--extra-tok',type=int,default=1023); ap.add_argument('--init',default=str(C.WORK/'fn_big30_saved.pt'))
    args=ap.parse_args(); cfg=MuseConfig.from_dict(json.load(open(C.WORK/'meta'/'muse_config.json')))
    cal=np.load(C.CAL_NPZ)['tokens']
    Xcal=torch.load(str(C.WORK/'cal16_hidden_30.pt'),map_location='cpu',weights_only=False)
    Xmore=torch.load(str(C.WORK/'cal_more_hidden_30.pt'),map_location='cpu',weights_only=False)
    th2=torch.load(str(C.WORK/'cal_more_teacher_final_hidden.pt'),map_location='cpu',weights_only=False); mkeys=th2['keys']
    tht=torch.load(str(C.WORK/'tail150_hidden_30.pt'),map_location='cpu',weights_only=False); Xtail=tht['hidden']; hmeta=tht['meta']
    old_keys=[(b,w) for b in range(4) for w in range(4)]
    train=[]; val=[]
    for wi,(b,w) in enumerate(old_keys):
        rec=dict(x=Xcal[wi],T=2047,tgt=torch.tensor(cal[b,w,1:2048].astype(np.int64),device=dev))
        (val if w==3 else train).append(rec)
    for xi,m in enumerate(hmeta):
        b=m['bucket']; T=Xtail[xi].shape[0]-1
        rec=dict(x=Xtail[xi],T=T,tgt=torch.tensor(cal[b,35,1:T+1].astype(np.int64),device=dev))
        (train if m['split']=='train' else val).append(rec)
    for i,(b,w) in enumerate(mkeys):
        T=args.extra_tok
        train.append(dict(x=Xmore[i],T=T,tgt=torch.tensor(cal[b,w,1:T+1].astype(np.int64),device=dev)))
    # validation KL teacher memmaps
    mm_cal=np.load(str(C.TEACHER/'cal16_logprobs.npy'),mmap_mode='r')
    tc=json.load(open(C.TEACHER/'CACHE_MANIFEST.json'))
    mm_va=np.load(C.TEACHER/'tail_val_logprobs.npy',mmap_mode='r'); va_off={int(o['bucket']):int(o['offset']) for o in tc['tail_val_offsets']}
    vmap={}; vlist=[]; mv=[]
    for wi,(b,w) in enumerate(old_keys):
        if w==3: vlist.append(Xcal[wi]); mv.append(dict(split='val',key=('cal',wi))); vmap[('cal',wi)]=(mm_cal,wi*2047)
    for xi,m in enumerate(hmeta):
        if m['split']=='val':
            vlist.append(Xtail[xi]); mv.append(dict(split='val',key=('tail',m['bucket']))); vmap[('tail',m['bucket'])]=(mm_va,va_off[m['bucket']])
    ho=load_struct_safetensors(C.WORK/'head150'/'lm_head_hwres_int4.safetensors'); Whead=dequant_hwres_head(ho,device=dev,chunk=4096,out_dtype=torch.bfloat16).contiguous(); del ho
    nl=load_struct_safetensors(CKPT/'non_layer.safetensors'); g0f=nl['final_norm'].to(dev,dtype=torch.float32).clone()
    ini=torch.load(args.init,map_location='cpu',weights_only=False)['final_norm'].to(dev,dtype=torch.float32); g=ini.clone()
    v0,nv=val_kl(vlist,mv,g.to(torch.bfloat16),Whead,cfg,vmap,args.chunk)
    ntr=sum(r['T'] for r in train); print('[nll_fn] train tok',ntr,'val',nv,'base valKL',v0,flush=True)
    Wf=Whead.float(); mult=cfg.output_multiplier; cap=cfg.final_logit_softcapping
    b1,b2,eps=.9,.999,1e-8; m1=torch.zeros_like(g); v2=torch.zeros_like(g)
    best=v0; best_g=g.to(torch.bfloat16).clone(); hist=[]
    for step in range(args.steps):
        ts=time.time(); grad=torch.zeros_like(g); ntok=0
        for r in train:
            x=r['x']; T=r['T']; tg=r['tgt']; ntok+=T
            for a in range(0,T,args.chunk):
                e=min(T,a+args.chunk)
                xb=x[a:e].to(dev).float(); xr=xb*torch.rsqrt(xb.pow(2).mean(-1,keepdim=True)+cfg.rms_norm_eps)
                h=(xr*g).to(torch.bfloat16)
                lin=F.linear(h,Whead).float(); th=torch.tanh(lin*mult/cap); lg=th*cap; ql=torch.log_softmax(lg,-1)
                p=ql.exp(); p[torch.arange(e-a,device=dev),tg[a:e]]-=1.0
                diff=p*(1-th*th)*(mult/float(ntr))
                gh=torch.matmul(diff,Wf); grad+=(gh*xr).sum(0)
                del xb,xr,h,lin,th,lg,ql,p,diff,gh
        grad+=1e-5*(g-g0f)
        m1.mul_(b1).add_(grad,alpha=1-b1); v2.mul_(b2).addcmul_(grad,grad,value=1-b2)
        mh=m1/(1-b1**(step+1)); vh=v2/(1-b2**(step+1))
        g=g0f+((g-g0f)-args.lr*mh/(vh.sqrt()+eps)).clamp(-0.08,0.08)
        if (step+1)%2==0 or step==0 or step==args.steps-1:
            gb=g.to(torch.bfloat16).to(dev).contiguous(); vv,_=val_kl(vlist,mv,gb,Whead,cfg,vmap,args.chunk)
            print(f'[nll_fn] step {step+1}/{args.steps} valKL {vv:.6f} grad {float(grad.abs().mean()):.2e} delta {float((g-g0f).abs().mean()):.4f} wall {time.time()-ts:.1f}',flush=True)
            hist.append(dict(step=step+1,val_kl=vv,gmean=float((g-g0f).abs().mean())))
            if vv<best: best=vv; best_g=gb.clone(); bstep=step+1
            del gb; gc.collect(); torch.cuda.empty_cache()
    out=C.WORK/'fn_nll30_saved.pt'; torch.save(dict(final_norm=best_g.cpu(),best_val_kl=best,base_val_kl=v0,hist=hist,train_tokens=ntr),str(out))
    print('[nll_fn] SAVED',out,'best',best,'base',v0,flush=True)
if __name__=='__main__': main()
