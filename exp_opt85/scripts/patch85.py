"""exp85 Part C: top-2 v_proj recipes -> quantize 36 v, pack-verify, patch model_v83 copy, WT2 eval."""
import sys,os,json,math,time,gc,torch,shutil,subprocess
sys.path[:0]=['../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from sphere80 import build_k17sub, pack4_80, unpack4_80
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt85/work'); RES=Path('../exp_opt85/results')
V83=Path('../exp_opt83/work/model_v83'); SCRATCH=WORK/'patch_tmp'
PROD={4:0.9984*0.9906,8:0.9951*0.9906}
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
PROD4=0.9984*0.9906; PROD8=0.9951*0.9906
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bal_H(Hc,kind):
    Hg=Hc.float().to(DEV)
    if kind.startswith('ridge'):
        return (Hg+0.3*float(Hg.diagonal().mean())*torch.eye(Hg.shape[0],device=DEV)).cpu()
    p=0.5 if kind=='p05' else 0.75
    vals,vecs=torch.linalg.eigh(Hg)
    lam=vals.clamp_min(0); lp=lam**p
    scale=float(lam.sum()/lp.sum().clamp_min(1e-30))
    Hb=(vecs*(lp*scale)[None,:])@vecs.T
    return ((Hb+Hb.T)/2).cpu()
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    proto=[json.loads(l) for l in open(RES/'proto85.jsonl')]
    seen=set(); pr=[]
    for r in proto:
        k=(r['key'],r['run'])
        if k in seen: continue
        seen.add(k); pr.append(r)
    # geometry winner recompute (match diag85_step1 logic: max mean evl among geoms with all RMS<=0.335... there it was eligible-first; here max mean evl among T1 geoms with 6 records)
    from collections import defaultdict
    geoms=defaultdict(list)
    for r in pr:
        if r.get('proto')=='T1': geoms[(r['blk_in'],r['blk_out'])].append(r)
    win_geom=max(geoms.items(),key=lambda kv: sum(x['evl'] for x in kv[1])/len(kv[1]))[0] if geoms else (128,128)
    bi_w,bo_w=win_geom
    sel85=json.load(open(RES/'step1_85_selection.json')); bestH=sel85.get('bestH','cal256')
    def sig(r):
        run=r['run']
        if run.startswith('T1_'): return ('G4',r['blk_in'],r['blk_out'],'cal256','R0',False)
        if run=='T2_V_R0': return ('G4',bi_w,bo_w,'cal256','R0',False)
        if run=='T2_V_R1': return ('G4',bi_w,bo_w,'cal256','R1',False)
        if run.startswith('T2_Bal_'): return ('G4',bi_w,bo_w,run.split('Bal_')[1],'R0',False)
        if run=='T2_V_Unbiased': return ('G4',bi_w,bo_w,'cal256','R0',True)
        if run=='T3_Sphere8': return ('G8',bi_w,bo_w,bestH,'R0',False)
        return None
    groups=defaultdict(list)
    for r in pr:
        sg=sig(r)
        if sg: groups[sg].append(r)
    cands=[]
    for sg,rs in groups.items():
        if len(rs)<6: continue
        cands.append((sum(x['evl'] for x in rs)/len(rs),sum(x['bulk'] for x in rs)/len(rs),sg))
    if not cands: print('NO CANDIDATES'); return
    win_evl=max(cands,key=lambda x:x[0]); win_bulk=max(cands,key=lambda x:x[1])
    print('win_evl',win_evl,'win_bulk',win_bulk,flush=True)
    recipes=[]
    for w in [win_evl,win_bulk]:
        if w[2] not in recipes: recipes.append(w[2])
    print('recipes',recipes,flush=True)
    # capture Hcal256 for all 36 v if missing
    calfile=WORK/'grams85_cal256_allv.pt'
    if not calfile.exists():
        from transformers import AutoModelForCausalLM
        from datasets import load_dataset
        from transformers import AutoTokenizer
        meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
        eval_starts={tuple(w[:16]) for w in meta['token_ids']}
        tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
        text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
        ids=tok.encode(text,add_special_tokens=False)
        wins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
        assert not ({tuple(w[0,:16].tolist()) for w in wins}&eval_starts)
        vkeys=[f'model.layers.{L}.self_attn.v_proj' for L in range(36)]
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        grams={}
        def mk(k):
            def hook(mod,inp,out):
                x=inp[0].detach()
                if x.ndim==3: x=x[0]
                g=(x.float().T@x.float()).cpu()
                grams[k]=g if k not in grams else grams[k]+g
            return hook
        hs=[]
        for name,mod in model.named_modules():
            if name in vkeys: hs.append(mod.register_forward_hook(mk(name)))
        assert len(hs)==36
        for w in wins:
            with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        for h in hs: h.remove()
        del model; gc.collect(); torch.cuda.empty_cache()
        out={}
        for k in vkeys:
            H=(grams[k]/(256*1024)).float(); out[k]=((H+H.T)/2).contiguous()
            assert torch.isfinite(out[k]).all()
        torch.save(out,str(calfile)); print('captured cal256 all-v %.0fs'%(time.time()-t00),flush=True)
    cal256=torch.load(str(calfile),weights_only=False)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    coder17=LeaderCoder(17); coder32=None; tab32=None
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    REGCFG={'R0':(0.328,0.335,(0.45,0.20,0.08,0.03),1.04),'R1':(0.302,0.308,(1.00,0.50,0.25,0.15),1.00)}
    lf=open(RES/'patch85.jsonl','a')
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    for ri,sg in enumerate(recipes):
        Gname,bi,bo,Hsrc,reg,unbiased=sg
        G=8 if Gname=='G8' else 4; Kmax=32 if G==8 else 17; prod=PROD8 if G==8 else PROD4
        cap,rlim,gam,mult=REGCFG[reg]
        if G==8 and coder32 is None: coder32=LeaderCoder(32)
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(V83,SCRATCH,copy_function=os.link)
        wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
        by_shard={}
        stats=[]
        for L in range(36):
            key=f'model.layers.{L}.self_attn.v_proj'
            Whf=get_w(SRC,key).float(); M,N=Whf.shape
            Hc0=cal256[key]
            Hc=bal_H(Hc0,Hsrc) if Hsrc in ('p05','p075','ridge03') else Hc0
            ctx=build_ctx85(Whf,Hc,Cf,blk=bi,sinkhorn=True,dc_mode='off',blk_out=bo)
            hs=hscale(ctx)
            su_eff=(ctx['su']*crms*prod*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
            AL=ALLOWED if G==4 else None
            damp_star=None; chosen=None
            for damp in DAMPS:
                H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
                V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,AL)
                Wd=decode_U85(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
                r_=float(((Wd-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
                if damp_star is None and r_<=cap:
                    damp_star=damp; chosen=(V,kc); break
            if chosen is None:
                damp_star=DAMPS[-1]
                H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
                V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,AL); chosen=(V,kc)
            V,kc=chosen
            V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,bi,G,AL,Kmax=Kmax,gammas=gam,P=4,local_last=True,rms_limit=rlim,proactive=True,blk_out=bo)
            su_final=su_eff
            if unbiased:
                Hbal=bal_H(cal256[key],'p05')
                ctxb=build_ctx85(Whf,Hbal,Cf,blk=bi,sinkhorn=True,dc_mode='off',blk_out=bo)
                num=((ctxb['W_rot']@ctxb['H_rot'])*V2).sum(-1); den=((V2@ctxb['H_rot'])*V2).sum(-1)+1e-12
                su_new=(num/den).half().float()
                W0=decode_U85(V2,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
                W1=decode_U85(V2,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
                if sq_metrics(Whf,W1,Hc0)['sqnr']>sq_metrics(Whf,W0,Hc0)['sqnr']: su_final=su_new
            # pack verify
            if G==4:
                ks_np,rw_np=coder17.encode(V2.reshape(-1,8).cpu().numpy())
                ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
                assert (ks==kc2.cpu().numpy()).all()
                u=pack4_80(rw.reshape(-1,4),ks.reshape(-1,4),sub)
                rw2,k2=unpack4_80(u,sub['tab'],sub)
                assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all()
                Vrec=torch.from_numpy(coder17.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            else:
                ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
                ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
                assert (ks==kc2.cpu().numpy()).all()
                hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
                rw2,k2=unpack8_79(hi,lo,tab32)
                assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all()
                Vrec=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            biterr=float((Vrec.float()-V2.float()).abs().max()); assert biterr==0.0,(key,biterr)
            W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).to(torch.bfloat16)
            W_bcd=decode_U85(V2,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],bi,bo)
            parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
            stats.append(dict(key=key,damp_star=damp_star,parity=parity,bit_error=biterr,bcd_sec=bsec))
            by_shard.setdefault(wm[key+'.weight'],[]).append((key,W_unp.contiguous()))
            del ctx,V,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
        for shard,items in by_shard.items():
            sp=SCRATCH/shard
            with safe_open(str(sp),framework='pt') as sf: data={k:sf.get_tensor(k) for k in sf.keys()}
            for k,Wt in items: data[k+'.weight']=Wt
            tmp=str(sp)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,sp)
            del data; gc.collect()
        outj=RES/f'patch75_recipe{ri}.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
        if r.returncode!=0:
            print('EVAL FAIL recipe',ri,r.stderr[-500:],flush=True); shutil.rmtree(SCRATCH,ignore_errors=True); continue
        d=json.load(open(outj))
        rec=dict(recipe=ri,sig=list(sg),student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],per_window=d['per_window'],stats=stats,
                 max_parity=max(s['parity'] for s in stats))
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print('recipe',ri,sg,'PPL',round(rec['student_ppl'],3),'KLD',round(rec['kld'],4),'%.0fs'%(time.time()-t00),flush=True)
        shutil.rmtree(SCRATCH,ignore_errors=True)
    lf.close(); print('PATCH85 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
