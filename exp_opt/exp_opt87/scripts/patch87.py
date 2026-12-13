"""exp87 Part B: V1-V4 + Had_out=I sanity. Sphere8 blk4096 cal256, per-layer p/reg/dc, strict pack-verify, patch model_v83 hardlink copy, paired WT2 eval."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,argparse
sys.path[:0]=['../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed75 import signs
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
import profile_exl3 as P41
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt87/work'); RES=Path('../exp_opt87/results')
V83=Path('../exp_opt83/work/model_v83'); SCRATCH=WORK/'patch_tmp'
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
PROD8=0.9951*0.9906
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
REGS={'R0':(0.328,0.335,(0.45,0.20,0.08,0.03),1.04),
      'R1V2':(0.302,0.308,(0.80,0.40,0.20,0.12),1.00)}
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bal_H(Hc,p):
    if p>=0.999: return Hc.float().clone()
    Hg=Hc.float().to(DEV)
    vals,vecs=torch.linalg.eigh(Hg); lam=vals.clamp_min(0); lp=lam**p
    scale=float(lam.sum()/lp.sum().clamp_min(1e-30))
    Hb=(vecs*(lp*scale)[None,:])@vecs.T
    return ((Hb+Hb.T)/2).cpu()
def cfg_for(job,L,pmap=None,lowreg='R0'):
    band_p=1.0 if L<12 else (0.85 if L<24 else 0.75)
    if job in ('V1','V2','V3'):
        if job=='V2' and L<12: return dict(p=1.0,reg='R1V2',dc=False,bo=128)
        if job=='V3' and L<12: return dict(p=1.0,reg='R0',dc=True,bo=128)
        return dict(p=band_p,reg='R0',dc=False,bo=128)
    if job=='V4':
        p=pmap[L]
        reg=lowreg if p>=0.99 else 'R0'
        return dict(p=p,reg=reg,dc=False,bo=128)
    if job.startswith('HadI_'):
        c=cfg_for(job[5:],L,pmap,lowreg); c=dict(c); c['bo']=0; return c
    raise ValueError(job)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--job',required=True); ap.add_argument('--lowreg',default='R0')
    args=ap.parse_args(); job=args.job
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    pmap=None; prule=None
    if job=='V4' or job=='HadI_V4':
        rows=[json.loads(l) for l in open(RES/'spectrum87.jsonl')]
        effs=sorted(r['eff_rank'] for r in rows if r['kind']=='attn_in')
        r_lo=effs[int(0.10*35)]; r_hi=effs[int(0.90*35)]
        import math as _m
        pmap={}
        for r in rows:
            if r['kind']!='attn_in': continue
            fr=( _m.log(r['eff_rank'])-_m.log(r_lo))/max(_m.log(r_hi)-_m.log(r_lo),1e-12)
            pmap[r['layer']]=round(min(1.0,max(0.75,1.0-0.25*fr)),4)
        prule=dict(r_lo=r_lo,r_hi=r_hi,lowreg=args.lowreg)
        print('V4 rule',prule,'p range',min(pmap.values()),max(pmap.values()),flush=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cal256=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    geval=torch.load(str(WORK/'grams87_eval.pt'),weights_only=False)
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    lf=open(RES/'patch87_layers.jsonl','a'); lfdone={(json.loads(l)['job'],json.loads(l)['layer']) for l in open(RES/'patch87_layers.jsonl')} if (RES/'patch87_layers.jsonl').exists() else set()
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(V83,SCRATCH,copy_function=os.link)
    wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
    by={}; stats=[]
    with safe_open(str(EXL3),framework='pt') as fx:
        for L in range(36):
            key=f'model.layers.{L}.self_attn.v_proj'
            if (job,L) in lfdone:
                # load cached unpacked weight saved per job/layer
                Wt=torch.load(str(WORK/f'{job}_L{L}_v.pt'),weights_only=False)['W']
                by.setdefault(wm[key+'.weight'],[]).append((key,Wt)); continue
            cfg=cfg_for(job,L,pmap,args.lowreg)
            cap,rlim,gam,mult=REGS[cfg['reg']]
            Whf=get_w(SRC,key).float(); M,N=Whf.shape
            Hc=bal_H(cal256[key],cfg['p'])
            dcm=('a15',8.0) if cfg['dc'] else 'off'
            ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode=dcm,blk_out=cfg['bo'])
            Dc_use=ctx['Dc'].half().float() if cfg['dc'] else ctx['Dc']
            hs=hscale(ctx)
            su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
            damp_star=None; chosen=None
            for damp in DAMPS:
                H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
                V,kc,ovf,esec=iter0_initB84(U,H_it,8,32,None)
                Wd=decode_U85(V,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,cfg['bo']).cpu()
                r_=float(((Wd-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
                if damp_star is None and r_<=cap:
                    damp_star=damp; chosen=(V,kc,ovf,esec); break
            if chosen is None:
                damp_star=DAMPS[-1]
                H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
                V,kc,ovf,esec=iter0_initB84(U,H_it,8,32,None); chosen=(V,kc,ovf,esec)
            V,kc,ovf,esec=chosen
            V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],Whf,4096,8,None,Kmax=32,gammas=gam,P=4,local_last=True,rms_limit=rlim,proactive=True,blk_out=cfg['bo'])
            # row-scale refit (same as exp86): accept if cal256 SQNR improves and RMS<=rlim
            su_final=su_eff
            H_reg=ctx['H_rot']+gam[-1]*hs*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W0=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,cfg['bo']).cpu()
            W1=decode_U85(V2,su_new,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,cfg['bo']).cpu()
            if sq_metrics(Whf,W1,cal256[key])['sqnr']>sq_metrics(Whf,W0,cal256[key])['sqnr'] and float(((W1-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())<=rlim: su_final=su_new
            # strict pack verify
            ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
            assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
            hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
            rw2,k2=unpack8_79(hi,lo,tab32)
            assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key} roundtrip mismatch'
            Vrec=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            biterr=float((Vrec.float()-V2.float()).abs().max()); assert biterr==0.0,(key,biterr)
            W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,cfg['bo']).to(torch.bfloat16)
            W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,cfg['bo'])
            parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
            # eval metrics vs EXL3
            He=geval[key]; Hg=He.to(DEV)
            vals,vecs=torch.linalg.eigh(Hg); topv=vecs[:,-8:].flip(1).contiguous(); topvals=vals[-8:].flip(0).contiguous()
            def sqb(W):
                Wg=W.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
                def J(E_,bulk=False):
                    Jf=float(((E_@Hg)*E_).sum())
                    if not bulk: return Jf
                    proj=E_@topv[:,:8]; return Jf-float(((proj**2)*topvals[:8][None,:]).sum())
                Jr=J(Wf); Jrb=J(Wf,True)
                return (-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)), -10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30)))
            sw,sbw=sqb(W_unp.float().cpu()); Wx=P41.dequant(fx,key).T.contiguous().float(); se,sbe=sqb(Wx)
            rms_w=float(((W_unp.float().cpu()-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
            nbytes=int(hi.nbytes+lo.nbytes+su_final.numel()*2+ctx['sv'].numel()*2+((4096*2) if cfg['dc'] else 0))
            rec=dict(job=job,key=key,layer=L,p=cfg['p'],reg=cfg['reg'],dc=cfg['dc'],blk_out=cfg['bo'],blk_in=4096,G=8,
                     damp_star=damp_star,iter0_s=esec,overflow=round(float(ovf),3) if ovf is not None else None,
                     welq_evl=round(sw,3),exl3_evl=round(se,3),delta_evl=round(sw-se,3),
                     welq_bulk=round(sbw,3),exl3_bulk=round(sbe,3),delta_bulk=round(sbw-sbe,3),
                     rms=round(rms_w,4),bcd_sec=bsec,bit_error=biterr,parity=parity,bpw_module=nbytes*8/(M*N))
            lf.write(json.dumps(rec)+'\n'); lf.flush(); stats.append(rec)
            torch.save(dict(W=W_unp.cpu()),str(WORK/f'{job}_L{L}_v.pt'))
            by.setdefault(wm[key+'.weight'],[]).append((key,W_unp.cpu()))
            if L%6==0: print(job,'L',L,'%.0fs'%(time.time()-t00),flush=True)
            del ctx,V,V2,Vrec,W_unp,W_bcd,W0,W1,Hg,vals,vecs,Hc; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    import struct as _st
    for shard,items in by.items():
        sp=SCRATCH/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        if r0.returncode!=0: shutil.copyfile(str(sp),dst)
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=_st.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                off=base+hdr[k+'.weight']['data_offsets'][0]
                fh.seek(off); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        del items; gc.collect()
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    outj=RES/f'patch_{job}.json'
    r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
    shutil.rmtree(SCRATCH,ignore_errors=True)
    assert r.returncode==0, r.stderr[-500:]
    d=json.load(open(outj))
    rows=[json.loads(l) for l in open(RES/'patch87_layers.jsonl') if json.loads(l)['job']==job]
    def bandmean(rows_,lo,hi,f): 
        rs=[x for x in rows_ if lo<=x['layer']<=hi]; return round(sum(x[f] for x in rs)/len(rs),3)
    summ={f'band{lo}_{hi-1}':dict(delta_evl=bandmean(rows,lo,hi,'delta_evl'),delta_bulk=bandmean(rows,lo,hi,'delta_bulk'),rms=bandmean(rows,lo,hi,'rms')) for lo,hi in [(0,12),(12,24),(24,36)]}
    rec2=dict(job=job,prule=prule,student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],per_window=d['per_window'],
              max_parity=max(x['parity'] for x in rows),max_biterr=max(x['bit_error'] for x in rows),
              mean_bpw_module=round(sum(x['bpw_module'] for x in rows)/len(rows),4),bands=summ)
    with open(RES/'patch87.jsonl','a') as f2: f2.write(json.dumps(rec2)+'\n')
    print(job,'PPL',round(rec2['student_ppl'],3),'KLD',round(rec2['kld'],4),'bands',summ,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
