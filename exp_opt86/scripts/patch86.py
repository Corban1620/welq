"""exp86 Part C: top v_proj recipes -> quantize 36 v, pack-verify, patch model_v83 copy, WT2 eval."""
import sys,os,json,math,time,gc,torch,shutil,subprocess
sys.path[:0]=['../exp_opt86/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed75 import signs
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from sphere80 import build_k17sub, pack4_80, unpack4_80
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt86/work'); RES=Path('../exp_opt86/results')
V83=Path('../exp_opt83/work/model_v83'); SCRATCH=WORK/'patch_tmp'
PROD={4:0.9984*0.9906,8:0.9951*0.9906}
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
REGCFG={'R0':(0.328,0.335,(0.45,0.20,0.08,0.03),1.04),'R1':(0.302,0.308,(1.00,0.50,0.25,0.15),1.00)}
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bal_H(Hc,kind):
    Hg=Hc.float().to(DEV)
    if kind.startswith('ridge'):
        return (Hg+0.3*float(Hg.diagonal().mean())*torch.eye(Hg.shape[0],device=DEV)).cpu()
    p=0.5 if kind=='p05' else (0.75 if kind=='p075' else 0.85)
    vals,vecs=torch.linalg.eigh(Hg); lam=vals.clamp_min(0); lp=lam**p
    scale=float(lam.sum()/lp.sum().clamp_min(1e-30))
    Hb=(vecs*(lp*scale)[None,:])@vecs.T
    return ((Hb+Hb.T)/2).cpu()
def mix_H(Hc,beta):
    return (Hc.float()+beta*float(Hc.float().diagonal().mean())*torch.eye(Hc.shape[0])).cpu()
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    proto=[json.loads(l) for l in open(RES/'proto86.jsonl')]
    seen=set(); pr=[]
    for r in proto:
        k=(r['key'],r['run'])
        if k in seen: continue
        seen.add(k); pr.append(r)
    sel86=json.load(open(RES/'step1_86_selection.json'))
    bi_w,bo_w=sel86['win_geom']; bestH=sel86['bestH']
    def sig_of(r):
        run=r['run']
        if run.startswith('T1_'):
            G=8 if '_S8_' in run else 4
            return (f'G{G}',r['blk_in'],r['blk_out'],'cal256','R0',False)
        if run=='T2_B0_R0': return None  # alias of T1 winner (deduped via sig equality below)
        if run=='T2_B1_R1': return ('G'+str(r.get('G',4)),bi_w,bo_w,'cal256','R1',False)
        if run.startswith('T2_Bal_'):
            parts=run.split('_'); return ('G'+str(r.get('G',4)),bi_w,bo_w,parts[2],parts[3],False)
        if run.startswith('T2_Mix_'): return ('G'+str(r.get('G',4)),bi_w,bo_w,'mix'+run.split('_b')[1] if '_b' in run else 'mix','R1',False)
        if run=='T2_V_Unbiased': return ('G'+str(r.get('G',4)),bi_w,bo_w,'cal256','R0',True)
        if run=='T3_Sphere8': return ('G8',bi_w,bo_w,bestH,'R0',False)
        return None
    from collections import defaultdict
    groups=defaultdict(list)
    for r in pr:
        sg=sig_of(r)
        if sg: groups[sg].append(r)
    # T2_B0_R0 alias: map to win geom sig explicitly
    win_sig=('G8' if sel86.get('win_sphere')=='G8' else 'G4',bi_w,bo_w,'cal256','R0',False)
    for r in pr:
        if r['run']=='T2_B0_R0': groups[win_sig].append(r)
    cands=[]
    for sg,rs in groups.items():
        if len(rs)<6: continue
        cands.append((sg,sum(x['evl'] for x in rs)/len(rs),sum(x['bulk'] for x in rs)/len(rs),sum(x['rms'] for x in rs)/len(rs)))
    win_evl=max(cands,key=lambda x:x[1]); 
    pool=[c for c in cands if c[3]<=0.308]
    win_bulk=max(pool,key=lambda x:x[2]) if pool else max(cands,key=lambda x:x[2])
    print('win_evl',win_evl,'win_bulk',win_bulk,flush=True)
    recipes=[]
    for w in [win_evl,win_bulk]:
        if w[0] not in recipes: recipes.append(w[0])
    # band-split candidate: winner_evl sig applied only to L24-35
    band_sig=('BAND_'+str(win_evl[0]),)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cal256=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    coder17=LeaderCoder(17); coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    lf=open(RES/'patch86.jsonl','a')
    done={json.loads(l)['sig'][0] if isinstance(json.loads(l)['sig'],list) else str(json.loads(l)['sig']) for l in open(RES/'patch86.jsonl')} if (RES/'patch86.jsonl').exists() else set()
    done_sigs=set()
    if (RES/'patch86.jsonl').exists():
        for l in open(RES/'patch86.jsonl'): done_sigs.add(tuple(json.loads(l)['sig']))
    def quantize_v(key,sig):
        Gname,bi,bo,Hsrc,reg,unbiased=sig
        G=8 if Gname=='G8' else 4; Kmax=32 if G==8 else 17; ALg=ALLOWED if G==4 else None
        cap,rlim,gam,mult=REGCFG[reg]
        Whf=get_w(SRC,key).float(); M,N=Whf.shape
        Hc0=cal256[key]
        if Hsrc=='cal256': Hc=Hc0
        elif Hsrc.startswith('mix'): Hc=mix_H(Hc0,float(Hsrc[3:]))
        else: Hc=bal_H(Hc0,Hsrc)
        ctx=build_ctx85(Whf,Hc,Cf,blk=bi,sinkhorn=True,dc_mode='off',blk_out=bo)
        hs=hscale(ctx)
        su_eff=(ctx['su']*crms*PROD[G]*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
        damp_star=None; chosen=None
        for damp in DAMPS:
            H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,ALg)
            Wd=decode_U85(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
            r_=float(((Wd-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
            if damp_star is None and r_<=cap:
                damp_star=damp; chosen=(V,kc); break
        if chosen is None:
            damp_star=DAMPS[-1]
            H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,ALg); chosen=(V,kc)
        V,kc=chosen
        V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,bi,G,ALg,Kmax=Kmax,gammas=gam,P=4,local_last=True,rms_limit=rlim,proactive=True,blk_out=bo)
        su_final=su_eff
        if unbiased:
            Hb=bal_H(cal256[key],'p05')
            ctxb=build_ctx85(Whf,Hb,Cf,blk=bi,sinkhorn=True,dc_mode='off',blk_out=bo)
            num=((ctxb['W_rot']@ctxb['H_rot'])*V2).sum(-1); den=((V2@ctxb['H_rot'])*V2).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W0=decode_U85(V2,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
            W1=decode_U85(V2,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
            if sq_metrics(Whf,W1,cal256[key])['sqnr']>sq_metrics(Whf,W0,cal256[key])['sqnr']: su_final=su_new
            del ctxb
        else:
            H_reg=ctx['H_rot']+gam[-1]*hs*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W0=decode_U85(V2,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
            W1=decode_U85(V2,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
            if sq_metrics(Whf,W1,cal256[key])['sqnr']>sq_metrics(Whf,W0,cal256[key])['sqnr'] and float(((W1-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())<=rlim: su_final=su_new
        # pack verify
        if G==4:
            ks_np,rw_np=coder17.encode(V2.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
            assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
            u=pack4_80(rw.reshape(-1,4),ks.reshape(-1,4),sub)
            rw2,k2=unpack4_80(u,sub['tab'],sub)
            assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all(), f'{key} roundtrip mismatch'
            Vrec=torch.from_numpy(coder17.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            packed=dict(u64=torch.from_numpy(u.reshape(M,N//32).astype(np.int64)),kind='Sphere4')
        else:
            ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
            assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
            hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
            rw2,k2=unpack8_79(hi,lo,tab32)
            assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key} roundtrip mismatch'
            Vrec=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            packed=dict(hi=torch.from_numpy(hi),lo=torch.from_numpy(lo),kind='Sphere8')
        biterr=float((Vrec.float()-V2.float()).abs().max()); assert biterr==0.0,(key,biterr)
        W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).to(torch.bfloat16)
        W_bcd=decode_U85(V2,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],bi,bo)
        parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
        return W_unp.cpu(),dict(damp_star=damp_star,parity=parity,bit_error=biterr,bcd_sec=bsec),packed
    jobs=[]
    for ri,sg in enumerate(recipes): jobs.append((f'recipe{ri}',sg,list(range(36))))
    jobs.append(('band_L24_35_only',win_evl[0],list(range(24,36))))
    for jobname,sg,layers in jobs:
        sigkey=(jobname,tuple(sg) if isinstance(sg,tuple) else sg)
        if sigkey in done_sigs: continue
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(V83,SCRATCH,copy_function=os.link)
        wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
        by={}; stats=[]
        for L in layers:
            key=f'model.layers.{L}.self_attn.v_proj'
            W_unp,st,packed=quantize_v(key,sg)
            stats.append(dict(key=key,**st))
            by.setdefault(wm[key+'.weight'],[]).append((key,W_unp))
        for shard,items in by.items():
            sp=SCRATCH/shard
            with safe_open(str(sp),framework='pt') as sf: data={k:sf.get_tensor(k) for k in sf.keys()}
            for k,Wt in items: data[k+'.weight']=Wt
            tmp=str(sp)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,sp)
            del data; gc.collect()
        outj=RES/f'patch_{jobname}.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        if r.returncode!=0:
            print('EVAL FAIL',jobname,r.stderr[-400:],flush=True); continue
        d=json.load(open(outj))
        rec=dict(job=jobname,sig=list(sg) if isinstance(sg,tuple) else sg,student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],
                 per_window=d['per_window'],stats=stats,max_parity=max(s['parity'] for s in stats))
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(jobname,'PPL',round(rec['student_ppl'],3),'KLD',round(rec['kld'],4),'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('PATCH86 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
