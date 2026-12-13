"""exp86 Part B: Test1 Had_out geometry, Test2 cal256 regimes + H_bal/H_mix, Test3 Sphere8 (6 worst v)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt86/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed85 import build_ctx85, decode_U85
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from sphere80 import build_k17sub
from pathlib import Path
WORK=Path('../exp_opt86/work'); RES=Path('../exp_opt86/results')
PROD4=0.9984*0.9906; PROD8=0.9951*0.9906
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bulk_metrics(Whf,W,He,top):
    Hg=He.to(DEV); Wg=W.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
    def J(E_,bulk=False):
        Jf=float(((E_@Hg)*E_).sum())
        if not bulk: return Jf
        proj=E_@top[1][:,:8]
        return Jf-float(((proj**2)*top[0][:8][None,:]).sum())
    Jr=J(Wf); Jrb=J(Wf,True)
    sq_f=-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)); sq_b=-10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30))
    ag=float(((Wg@Hg)*Wg).sum()/max(float(((Wf@Hg)*Wf).sum()),1e-30))
    def sig_bulk(Wm):
        Jf=J(Wm,False); proj=Wm@top[1][:,:8]
        return Jf-float(((proj**2)*top[0][:8][None,:]).sum())
    ab=sig_bulk(Wg)/max(sig_bulk(Wf),1e-30)
    return sq_f,sq_b,ag,ab
def load86(key):
    f=Path('../exp_opt85/work/grams85_cal256_allv.pt')
    if f.exists() and key.endswith('v_proj'):
        g=torch.load(str(f),weights_only=False)
        if key in g: return g[key]
    return load_grams(key)[0]
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    bulk=[json.loads(l) for l in open('../exp_opt85/results/bulk85.jsonl')]
    vs=[r for r in bulk if r['kind']=='v_proj']
    lo12=sorted([r for r in vs if 12<=r['layer']<=23],key=lambda x:x['delta_bulk'])[:3]
    hi24=sorted([r for r in vs if 24<=r['layer']<=35],key=lambda x:x['delta_bulk'])[:3]
    MODS=[r['key'] for r in lo12+hi24]
    print('diag6 v',[(m.split('.')[2],round(r['delta_bulk'],3)) for m,r in zip(MODS,lo12+hi24)],flush=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cal256=torch.load(str(Path('../exp_opt85/work/grams85_cal256_allv.pt')),weights_only=False)
    geval=torch.load(str(Path('../exp_opt85/work/grams85_eval_v.pt')),weights_only=False)
    tops={}
    for key in MODS:
        Hg=geval[key].to(DEV); vals,vecs=torch.linalg.eigh(Hg)
        tops[key]=(vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous())
        del Hg; gc.collect(); torch.cuda.empty_cache()
    lf=open(RES/'proto86.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'proto86.jsonl')} if (RES/'proto86.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    def run_cfg(key,Hc,blk_in,blk_out,G,Kmax,ALLOWEDarg,prod,mult,cap,rlim,gam):
        Whf=get_w(SRC,key).float(); He=geval[key]
        ctx=build_ctx85(Whf,Hc,Cf,blk=blk_in,sinkhorn=True,dc_mode='off',blk_out=blk_out)
        hs=hscale(ctx)
        su_eff=(ctx['su']*crms*prod*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
        damp_star=None; chosen=None; scan=[]
        for damp in DAMPS:
            H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,ALLOWEDarg)
            Wd=decode_U85(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
            m=sq_metrics(Whf,Wd,He); scan.append((damp,round(m['rms'],4),round(float(ovf),3)))
            if damp_star is None and m['rms']<=cap:
                damp_star=damp; chosen=(V,kc,ovf,sec); break
        if chosen is None:
            damp_star=DAMPS[-1]
            H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,ALLOWEDarg); chosen=(V,kc,ovf,sec)
        V,kc,ovf,esec=chosen
        Wd0=decode_U85(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
        m_i0=dict(cal=sq_metrics(Whf,Wd0,Hc),evl=sq_metrics(Whf,Wd0,He))
        V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk_in,G,ALLOWEDarg,Kmax=Kmax,gammas=gam,P=4,local_last=True,rms_limit=rlim,proactive=True,blk_out=blk_out)
        Wd2=decode_U85(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk_in,blk_out).cpu()
        sq_f,sq_b,ag,ab=bulk_metrics(Whf,Wd2,He,tops[key])
        rec=dict(iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),damp_star=damp_star,damp_scan=scan,
                 evl=round(sq_f,3),bulk=round(sq_b,3),alpha_gain=round(ag,4),alpha_bulk=round(ab,4),
                 rms=round(float(((Wd2-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),
                 maxd=round(float((Wd2-Whf).abs().max()),3),bcd_sec=bsec,trig=trig,
                 mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback')))
        return rec,V2,kc2,ctx,su_eff
    GAM_P4A=(0.45,0.20,0.08,0.03)
    # Test1 geometry: (in,out) in [(4096,128)ctrl,(4096,0=I),(4096,1024)] x Sphere4; plus Sphere8 at (4096,128) and (4096,I)
    T1=[('T1_S4_4096_128',4096,128,4,17,ALLOWED,PROD4),('T1_S4_4096_I',4096,0,4,17,ALLOWED,PROD4),
        ('T1_S8_4096_128',4096,128,8,32,None,PROD8),('T1_S8_4096_I',4096,0,8,32,None,PROD8),
        ('T1_S4_4096_1024',4096,1024,4,17,ALLOWED,PROD4)]
    for key in MODS:
        for (run,bi,bo,G,Kmax,AL,prod) in T1:
            if (key,run) in done: continue
            r,V2,kc2,ctx,su_eff=run_cfg(key,cal256[key],bi,bo,G,Kmax,AL,prod,1.04,0.328,0.335,GAM_P4A)
            log(dict(key=key,run=run,proto='T1',blk_in=bi,blk_out=bo,G=G,**r))
            del V2,kc2,ctx; gc.collect(); torch.cuda.empty_cache()
    recs=[json.loads(l) for l in open(RES/'proto86.jsonl')]
    def mean_evl(run):
        rs=[r for r in recs if r['run']==run]
        if len(rs)<6: return (-9e9,False)
        return (sum(x['evl'] for x in rs)/len(rs), all(x['rms']<=0.335 for x in rs))
    geom_cands={}
    for run in ['T1_S4_4096_128','T1_S4_4096_I','T1_S8_4096_128','T1_S8_4096_I','T1_S4_4096_1024']:
        geom_cands[run]=mean_evl(run)
    win_run=max(geom_cands.items(),key=lambda kv:(kv[1][1],kv[1][0]))[0]
    _m={'T1_S4_4096_128':(4096,128,4,17,ALLOWED,PROD4),'T1_S4_4096_I':(4096,0,4,17,ALLOWED,PROD4),
        'T1_S8_4096_128':(4096,128,8,32,None,PROD8),'T1_S8_4096_I':(4096,0,8,32,None,PROD8),
        'T1_S4_4096_1024':(4096,1024,4,17,ALLOWED,PROD4)}
    bi_w,bo_w,G_w,K_w,AL_w,prod_w=_m[win_run]
    print('T1 winner',win_run,geom_cands,flush=True)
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
    for key in MODS:
        if (key,'T2_B0_R0') not in done:
            src=[r for r in recs if r['key']==key and r['run']==win_run]
            if src:
                r0=dict(src[0]); r0['run']='T2_B0_R0'; r0['proto']='T2'
                lf.write(json.dumps(r0)+'\n'); lf.flush()
        if (key,'T2_B1_R1') not in done:
            r,V2,kc2,ctx,su_eff=run_cfg(key,cal256[key],bi_w,bo_w,G_w,K_w,AL_w,prod_w,1.00,0.302,0.308,(1.00,0.50,0.25,0.15))
            log(dict(key=key,run='T2_B1_R1',proto='T2',blk_in=bi_w,blk_out=bo_w,G=G_w,**r))
            del V2,kc2,ctx; gc.collect(); torch.cuda.empty_cache()
        for bname in ['p05','p075','p085']:
            Hb=bal_H(cal256[key],bname)
            for tag,cap,rlim,gam,mult in [('R0',0.328,0.335,GAM_P4A,1.04),('R1',0.302,0.308,(1.00,0.50,0.25,0.15),1.00)]:
                run=f'T2_Bal_{bname}_{tag}'
                if (key,run) in done: continue
                r,V2,kc2,ctx,su_eff=run_cfg(key,Hb,bi_w,bo_w,G_w,K_w,AL_w,prod_w,mult,cap,rlim,gam)
                log(dict(key=key,run=run,proto='T2',blk_in=bi_w,blk_out=bo_w,G=G_w,**r))
                del V2,kc2,ctx; gc.collect(); torch.cuda.empty_cache()
            del Hb; gc.collect(); torch.cuda.empty_cache()
        for beta in [0.10,0.50,2.0]:
            run=f'T2_Mix_b{beta}'
            if (key,run) in done: continue
            r,V2,kc2,ctx,su_eff=run_cfg(key,mix_H(cal256[key],beta),bi_w,bo_w,G_w,K_w,AL_w,prod_w,1.00,0.302,0.308,(1.00,0.50,0.25,0.15))
            log(dict(key=key,run=run,proto='T2',blk_in=bi_w,blk_out=bo_w,G=G_w,**r))
            del V2,kc2,ctx; gc.collect(); torch.cuda.empty_cache()
        # V_Unbiased: R0 BCD then su refit on H_bal p05 without lambda term
        if (key,'T2_V_Unbiased') not in done:
            r0,V2,kc2,ctx,su_eff=run_cfg(key,cal256[key],bi_w,bo_w,G_w,K_w,AL_w,prod_w,1.04,0.328,0.335,GAM_P4A)
            Whf=get_w(SRC,key).float(); He=geval[key]
            Hb=bal_H(cal256[key],'p05')
            ctxb=build_ctx85(Whf,Hb,Cf,blk=bi_w,sinkhorn=True,dc_mode='off',blk_out=bo_w)
            num=((ctxb['W_rot']@ctxb['H_rot'])*V2).sum(-1); den=((V2@ctxb['H_rot'])*V2).sum(-1)+1e-12
            su_new=(num/den).half().float()
            Wd=decode_U85(V2,su_new,ctxb['sv'],ctxb['Dc'].half().float(),ctxb['din'],ctxb['dout'],bi_w,bo_w).cpu()
            sq_f,sq_b,ag,ab=bulk_metrics(Whf,Wd,He,tops[key])
            log(dict(key=key,run='T2_V_Unbiased',proto='T2',blk_in=bi_w,blk_out=bo_w,G=G_w,
                     evl=round(sq_f,3),bulk=round(sq_b,3),alpha_gain=round(ag,4),alpha_bulk=round(ab,4),
                     rms=round(float(((Wd-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),
                     maxd=round(float((Wd-Whf).abs().max()),3),bcd_sec=r0['bcd_sec']))
            del V2,kc2,ctx,ctxb,Hb; gc.collect(); torch.cuda.empty_cache()
    # Test3 Sphere8 at winner geom + best H (by bulk among T2 runs) + R0 config
    recs=[json.loads(l) for l in open(RES/'proto86.jsonl')]
    def mean_bulk(run):
        rs=[r for r in recs if r['run']==run]
        return sum(x['bulk'] for x in rs)/max(len(rs),1) if rs else -9e9
    bal_runs={'cal256':'T2_B0_R0','p05':'T2_Bal_p05_R0','p075':'T2_Bal_p075_R0','p085':'T2_Bal_p085_R0'}
    bestH=max(bal_runs.items(),key=lambda kv:mean_bulk(kv[1]))[0]
    print('T3 bestH',bestH,{k:round(mean_bulk(v),3) for k,v in bal_runs.items()},flush=True)
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
    tab32=dp_tables79(counts33)
    for key in MODS:
        run='T3_Sphere8'
        if (key,run) in done: continue
        Hc=cal256[key] if bestH=='cal256' else bal_H(cal256[key],bestH)
        r,V2,kc2,ctx,su_eff=run_cfg(key,Hc,bi_w,bo_w,8,32,None,PROD8,1.04,0.328,0.335,GAM_P4A)
        ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
        ks=ks_np.reshape(V2.shape[0],-1); rw=rw_np.reshape(V2.shape[0],-1)
        assert (ks==kc2.cpu().numpy()).all(), f'{key}: Sphere8 shell mismatch'
        hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
        rw2,k2=unpack8_79(hi,lo,tab32)
        assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key}: Sphere8 roundtrip mismatch'
        Vrec=coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(V2.shape)
        biterr=float(np.abs(Vrec-V2.cpu().numpy()).max())
        assert biterr==0.0, f'{key}: Sphere8 bit error {biterr}'
        r['bit_error']=biterr; r['bestH']=bestH
        log(dict(key=key,run=run,proto='T3',blk_in=bi_w,blk_out=bo_w,G=8,**r))
        del V2,kc2,ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    json.dump(dict(win_geom=[bi_w,bo_w],win_sphere=('G8' if G_w==8 else 'G4'),bestH=bestH,mods=MODS),open(RES/'step1_86_selection.json','w'),indent=2)
    print('STEP1-86 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
