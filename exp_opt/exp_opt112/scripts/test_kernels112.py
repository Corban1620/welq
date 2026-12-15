"""exp112 PartB kernel parity/timing: Split-KV GQA BF16 attention + per-row INT8 lm_head."""
import sys,os,json,time,math,argparse,torch
sys.path[:0]=['../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt86/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
RES=Path('../exp_opt112/results')
def cos(a,b):
    a=a.float().flatten(); b=b.float().flatten(); return float((a@b)/(a.norm()*b.norm()+1e-30))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--part',default='all'); args=ap.parse_args()
    from welq_engine112 import get_ext
    ext=get_ext(); dev=torch.device('cuda:0')
    lf=open(RES/'kernels112.jsonl','a')
    def log(r): lf.write(json.dumps(r)+'\n'); lf.flush(); print(r,flush=True)
    if args.part in ('all','qk'):
        # qk rope parity: qkv, qnorm/knorm and fp32 reference global RMSNorm+RoPE
        torch.manual_seed(1)
        qkv=torch.randn(6144,device=dev)
        qnorm=1.0+0.1*torch.randn(128,device=dev); knorm=1.0+0.1*torch.randn(128,device=dev)
        invfreq=(1.0/(1000000.0**(torch.arange(0,128,2,dtype=torch.float32,device=dev)/128.0)))
        pos=37
        kc=torch.zeros((128,8,128),dtype=torch.bfloat16,device=dev); vc=torch.zeros_like(kc); pos_buf=torch.tensor([pos],dtype=torch.int32,device=dev)
        qkv_c=qkv.clone()
        ext.qk_rope_kv(qkv, qnorm, knorm, invfreq, kc, vc, pos_buf, 1e-6)
        # reference
        def norm_rope(x, w, p):
            rstd=(x.pow(2).mean()+1e-6).rsqrt(); y=x*rstd*w
            i=torch.arange(64,device=dev); cs=torch.cos(p*invfreq); sn=torch.sin(p*invfreq)
            out=torch.empty_like(y)
            out[:64]=y[:64]*cs - y[64:]*sn
            out[64:]=y[64:]*cs + y[:64]*sn
            return out
        qr=torch.stack([norm_rope(qkv_c[h*128:(h+1)*128],qnorm,pos) for h in range(32)])
        kr=torch.stack([norm_rope(qkv_c[4096+h*128:4096+(h+1)*128],knorm,pos) for h in range(8)])
        vr=qkv_c[5120:6144].reshape(8,128)
        qo=qkv[:4096].reshape(32,128)
        cosq=cos(qo,qr); mxq=float((qo-qr).abs().max())
        kref=kr.to(torch.bfloat16); vref=vr.to(torch.bfloat16)
        kd=float((kc[pos].float()-kref.float()).abs().max()); vd=float((vc[pos].float()-vref.float()).abs().max())
        kbit=int((kc[pos].view(torch.int16)!=kref.view(torch.int16)).sum())
        log(dict(kind='qk_parity',cos_q=cosq,maxdiff_q=mxq,kcache_maxdiff=kd,vcache_maxdiff=vd,k_bf16_bitdiff=kbit,
                 pass_=bool(cosq>=0.999999 and mxq<=2e-3 and vd==0.0 and kd<=0.01 and kbit<=20)))
        del qkv,kc,vc,qkv_c,qr,kr
    if args.part in ('all','attn'):
        for ctx in (128,2048,8192):
            torch.manual_seed(100+ctx)
            Ns=(ctx+63)//64
            Ns=max(8,Ns)
            q=torch.randn((32,128),device=dev)
            kc=torch.randn((ctx,8,128),device=dev).to(torch.bfloat16)
            vc=torch.randn((ctx,8,128),device=dev).to(torch.bfloat16)
            pos_buf=torch.tensor([ctx-1],dtype=torch.int32,device=dev)
            out=torch.zeros((32,128),device=dev)
            po=torch.zeros((Ns,32,128),device=dev); pm=torch.full((Ns,32),-1e30,device=dev); pl=torch.zeros((Ns,32),device=dev)
            scale=128.0**-0.5
            ext.attn(q,kc,vc,out,po,pm,pl,pos_buf,Ns,scale)
            torch.cuda.synchronize()
            # fp32 reference over bf16 cache
            qf=q.float(); ref=torch.empty_like(qf)
            for kvh in range(8):
                K=kc[:,kvh,:].float(); V=vc[:,kvh,:].float()
                for w in range(4):
                    gh=kvh*4+w
                    s=(K@qf[gh])*scale
                    p=torch.softmax(s,dim=0)
                    ref[gh]=p@V
            @torch.no_grad()
            def bench():
                ext.attn(q,kc,vc,out,po,pm,pl,pos_buf,Ns,scale)
            for _ in range(10): bench()
            torch.cuda.synchronize()
            nrep=100 if ctx<=2048 else 30
            st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
            st.record()
            for _ in range(nrep): bench()
            en.record(); en.synchronize()
            ms=st.elapsed_time(en)/nrep
            c=cos(out,ref); mx=float((out-ref).abs().max())
            byts=ctx*8*128*2*2
            gbs=(byts/(ms*1e-3))/1e9
            rec=dict(kind='attn_parity',ctx=ctx,cos=c,maxdiff=mx,pass_=bool(c>=0.999999 and mx<=2e-3),
                     ms=round(ms,4),gbps=round(gbs,1),gate_ms={128:0.45,2048:1.25,8192:None}[ctx],
                     pass_speed=(bool(ms<=0.45) if ctx==128 else bool(ms<=1.25) if ctx==2048 else None))
            log(rec)
            del q,kc,vc,out,po,pm,pl,ref; torch.cuda.empty_cache()
    if args.part in ('all','lmhead'):
        torch.manual_seed(7)
        V=4096; H=4096
        xb=torch.randn(1,H,device=dev).to(torch.bfloat16)
        W=torch.randn(V,H,device=dev).to(torch.bfloat16)
        sc=(W.float().abs().amax(dim=1)/127.0).clamp_min(1e-12).to(torch.float16)
        q=torch.round(W.float()/sc.float().unsqueeze(1)).clamp_(-127,127).to(torch.int8)
        out=torch.zeros(V,device=dev)
        ext.lmhead_int8(xb,q,sc,out,V,H)
        torch.cuda.synchronize()
        ref=(xb.float()@(q.float()*sc.float().unsqueeze(1)).T)[0]
        c=cos(out,ref); mx=float((out-ref).abs().max())
        log(dict(kind='lmhead_parity_small',vocab=V,cos=c,maxdiff=mx,pass_=bool(c>=0.999999 and mx<=1e-2)))
        # full vocab speed + parity against bf16 torch mm on sampled rows via full ref? compute full ref int8 dequant matmul (2.5GFLOP) acceptable
        V=151936
        W=torch.randn(V,H,device=dev).to(torch.bfloat16)
        sc=(W.float().abs().amax(dim=1)/127.0).clamp_min(1e-12).to(torch.float16)
        q=torch.round(W.float()/sc.float().unsqueeze(1)).clamp_(-127,127).to(torch.int8)
        out=torch.zeros(V,device=dev)
        ext.lmhead_int8(xb,q,sc,out,V,H)
        torch.cuda.synchronize()
        # exact reference full dequant fp32 matmul row chunks to keep memory
        ref=torch.empty(V,device=dev)
        for r0 in range(0,V,16384):
            r1=min(V,r0+16384)
            ref[r0:r1]=(q[r0:r1].float()*sc[r0:r1].float().unsqueeze(1))@xb[0].float()
        c=cos(out,ref); mx=float((out-ref).abs().max())
        log(dict(kind='lmhead_parity_full',vocab=V,hidden=H,cos=c,maxdiff=mx,pass_=bool(c>=0.999999 and mx<=1e-2)))
        @torch.no_grad()
        def bench(): ext.lmhead_int8(xb,q,sc,out,V,H)
        for _ in range(20): bench()
        torch.cuda.synchronize()
        nrep=200
        st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(nrep): bench()
        en.record(); en.synchronize()
        ms=st.elapsed_time(en)/nrep
        byts=V*H*1+V*2
        gbs=(byts/(ms*1e-3))/1e9
        log(dict(kind='lmhead_bench',ms=round(ms,4),gbps=round(gbs,1),bytes=byts,
                 pass_speed=bool(gbs>=500.0 and ms<=1.25),gate_ms=1.25,gate_gbps=500))
        del W,q,sc,out,ref,xb; torch.cuda.empty_cache()
    lf.close(); print('TEST_KERNELS112 DONE',flush=True)
if __name__=='__main__': main()
