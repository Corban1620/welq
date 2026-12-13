"""exp94 Step0: EXL3 per-matrix bpw audit + P3_base L6-11 v forensic (dLAM, propagated errors) + up 4-band Lambada swaps."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct,statistics
sys.path[:0]=['../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core92 import top8_of, sq_full_bulk
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt94/work'); RES=Path('../exp_opt94/results')
P3=Path('../exp_opt93/work/patch_P3_dir'); EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
EXL3F=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
def bpw_audit():
    rows=[]
    with safe_open(str(EXL3F),framework='pt') as f:
        keys=sorted(set(k.rsplit('.',1)[0] for k in f.keys() if k.endswith('.suh')))
        for key in keys:
            if 'proj' not in key: continue
            nb=0
            for suf in ('.trellis','.mul1','.suh','.svh'):
                try:
                    t=f.get_tensor(key+suf); nb+=t.numel()*t.element_size()
                except Exception: pass
            W=get_w(SRC,key); M,N=W.shape
            rows.append(dict(key=key,kind=key.split('.')[-1].replace('_proj',''),layer=int(key.split('.')[2]),bytes=nb,params=M*N,bpw=nb*8/(M*N)))
    return rows
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True)
    # 1) bpw audit
    rows=bpw_audit()
    lf=open(RES/'exl3_bpw94.jsonl','a')
    for r in rows: lf.write(json.dumps(r)+chr(10))
    lf.close()
    summ={}
    for kind in ['q','k','v','o','gate','up','down']:
        rs=[r for r in rows if r['kind']==kind]
        summ[kind]=dict(min=round(min(x['bpw'] for x in rs),4),mean=round(statistics.mean(x['bpw'] for x in rs),4),max=round(max(x['bpw'] for x in rs),4))
    for band,lo,hi in [('L0_5',0,5),('L6_11',6,11),('L12_23',12,23),('L24_35',24,35)]:
        rs=[r for r in rows if lo<=r['layer']<=hi]
        summ[band]=dict(mean=round(statistics.mean(x['bpw'] for x in rs),4))
    summ['L6_11_v']=[round(r['bpw'],4) for r in sorted([x for x in rows if x['kind']=='v' and 6<=x['layer']<=11],key=lambda x:x['layer'])]
    summ['overall_bpw']=round(sum(r['bytes'] for r in rows)*8/sum(r['params'] for r in rows),4)
    json.dump(summ,open(RES/'exl3_bpw94_summary.json','w'),indent=2)
    print('BPW',summ,flush=True)
    # 2) forensic passes on Lambada windows
    from transformers import AutoModelForCausalLM
    wins=torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)
    layers=list(range(6,12))
    def run_pass(path):
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        mods=dict(model.named_modules())
        store={L:{'x':[],'y':[]} for L in layers}
        def mk(L):
            def hook(mod,inp,out):
                x=inp[0].detach()
                if x.ndim==3: x=x[0]
                store[L]['x'].append(x.cpu()); store[L]['y'].append(out.detach().cpu() if out.ndim==3 else out.detach().reshape(-1,out.shape[-1]).cpu())
            return hook
        hs=[mods[f'model.layers.{L}.self_attn.v_proj'].register_forward_hook(mk(L)) for L in layers]
        for w in wins:
            with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        for h in hs: h.remove()
        del model,mods; gc.collect(); torch.cuda.empty_cache()
        return store
    _fdone={json.loads(l)['key'] for l in open(RES/'forensic94.jsonl')} if (RES/'forensic94.jsonl').exists() else set()
    if len(_fdone)>=6:
        Xt=Xq=Xx=None
    else:
        Xt=run_pass(SRC)
        Xq=run_pass(P3)
        Xx=run_pass(EXL3HF)
    lf=open(RES/'forensic94.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'forensic94.jsonl')} if (RES/'forensic94.jsonl').exists() else set()
    for L in layers:
        key=f'model.layers.{L}.self_attn.v_proj'
        if key in done: continue
        Whf=get_w(SRC,key).float(); Wp=get_w(P3,key).float(); Wx=get_w(EXL3HF,key).float()
        H=sum((x.float().T@x.float()) for x in Xt[L]['x'])/20480
        H=((H+H.T)/2).contiguous()
        top=top8_of(H)
        sf,sb=sq_full_bulk(Whf,Wp,H,top); xf,xb=sq_full_bulk(Whf,Wx,H,top)
        # worst-head delta: per 128-row head SQNR diff (full gram)
        Hg=H.to(DEV); worst=9e9
        for h0 in range(0,1024,128):
            def head_sq(Wm):
                E=(Wm[h0:h0+128]-Whf[h0:h0+128]).to(DEV); Wg=Whf[h0:h0+128].to(DEV)
                Je=float(((E@Hg)*E).sum()); Jr=float(((Wg@Hg)*Wg).sum())
                return -10*math.log10(max(Je/max(Jr,1e-30),1e-30))
            worst=min(worst,head_sq(Wp)-head_sq(Wx))
        # propagated errors
        def fro_err(Ys,Xs,Wm):
            tot=0.0
            for y,x in zip(Ys,Xs):
                pred=(x.float().to(DEV)@Wm.to(DEV).T)
                tot+=float(((y.float().to(DEV)-pred)**2).sum())
            return math.sqrt(tot)
        Xt_all=Xt[L]['x']; Xq_all=Xq[L]['x']
        # Y outputs are [1024,1024] per window (already 2d? y stored as out[0] shape [1024,1024])
        Yq=[y.reshape(-1,1024) if y.ndim==3 else y for y in Xq[L]['y']]
        Yx=[y.reshape(-1,1024) if y.ndim==3 else y for y in Xx[L]['y']]
        e_p3=fro_err(Yq,Xt_all,Whf)
        e_x_own=fro_err(Yx,Xt_all,Whf)
        # identical X_q: Wx @ Xq vs W @ Xt
        tot=0.0
        for xq,xt in zip(Xq_all,Xt_all):
            pred=(xq.float().to(DEV)@Wx.to(DEV).T); tgt=(xt.float().to(DEV)@Whf.to(DEV).T)
            tot+=float(((pred-tgt)**2).sum())
        e_x_samexq=math.sqrt(tot)
        rec=dict(key=key,layer=L,delta_LAM=round(sf-xf,3),delta_LAM_bulk=round(sb-xb,3),worst_head_delta_LAM=round(worst,3),
                 rms_P3=round(float(((Wp-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),
                 rms_EXL3=round(float(((Wx-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),
                 prop_err_P3=round(e_p3,2),prop_err_EXL3_own=round(e_x_own,2),prop_ratio_own=round(e_p3/max(e_x_own,1e-30),4),
                 prop_err_EXL3_sameXq=round(e_x_samexq,2),prop_ratio_sameXq=round(e_p3/max(e_x_samexq,1e-30),4))
        lf.write(json.dumps(rec)+chr(10)); lf.flush()
        print(key,rec,'%.0fs'%(time.time()-t00),flush=True)
        del H,top,Whf,Wp,Wx,Hg; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    Xt=Xq=Xx=None; gc.collect()
    # 3) up 4-band swaps on Lambada from P3_base
    tl=torch.load('../exp_opt93/work/lambada_teacher_logits.pt',weights_only=False)
    vocab=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))['vocab_size']
    def eval_lam(path):
        model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; ks=0.0; ns=0.0; nt=0
        for i,w in enumerate(wins):
            with torch.inference_mode(): sl=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
            t=tl[i].float()
            lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(t,-1)
            tgt=w[0,1:].long()
            ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
            del sl,t,lp_s,lp_t; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
        return math.exp(ns/nt),ks/nt
    lf=open(RES/'upswaps94.jsonl','a')
    done2={json.loads(l)['run'] for l in open(RES/'upswaps94.jsonl')} if (RES/'upswaps94.jsonl').exists() else set()
    wm=json.load(open(P3/'model.safetensors.index.json'))['weight_map']
    wm_x=json.load(open(EXL3HF/'model.safetensors.index.json'))['weight_map']
    for band,lo,hi in [('L0_5',0,5),('L6_11',6,11),('L12_23',12,23),('L24_35',24,35)]:
        run=f'swap_up_{band}'
        if run in done2: continue
        SCRATCH=WORK/'swap_tmp'
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(P3,SCRATCH,copy_function=os.link)
        keys=[f'model.layers.{L}.mlp.up_proj' for L in range(lo,hi+1)]
        by={}
        for key in keys: by.setdefault(wm[key+'.weight'],[]).append(key)
        for shard,ks_ in by.items():
            sp=SCRATCH/shard; dst=str(sp)+'.new'
            r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
            assert r0.returncode==0, r0.stderr[-300:]
            os.replace(dst,sp)
            xshards={}
            for key in ks_: xshards.setdefault(wm_x[key+'.weight'],[]).append(key)
            xdata={}
            for xs,xks in xshards.items():
                with safe_open(str(EXL3HF/xs),framework='pt') as sf:
                    for key in xks: xdata[key]=sf.get_tensor(key+'.weight')
            with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
            base_off=8+hlen
            with open(sp,'r+b') as fh:
                for key in ks_:
                    Wt=xdata[key]
                    fh.seek(base_off+hdr[key+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
            del xdata; gc.collect()
        ppl,kld=eval_lam(SCRATCH)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        rec=dict(run=run,band=band,lam_ppl=ppl,lam_kld=kld)
        lf.write(json.dumps(rec)+chr(10)); lf.flush()
        print(run,round(ppl,3),round(kld,4),'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('STEP0_94 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
