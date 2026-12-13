"""exp81 Step 1 mini-ablation: P4-lock vs P5, paired shell-exchange, Variant A/B (blk4096/Dc) diag."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed80 import iter0_initB80, bcd_v80
from packed81 import exchange_pass
from sphere80 import build_k17sub
from pathlib import Path
WORK=Path('../exp_opt81/work'); RES=Path('../exp_opt81/results')
MODS=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.23.mlp.down_proj']
DIAG3={'model.layers.16.self_attn.o_proj','model.layers.23.mlp.down_proj','model.layers.35.mlp.down_proj'}
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
PROD80=0.9984*0.9906; MULT=1.04
BCDCFGS={'P4a':((0.45,0.20,0.08,0.03),4,True),'P4b':((0.55,0.25,0.10,0.04),4,True),'P5':((0.50,0.25,0.12,0.06,0.03),5,True)}
def load80(key):
    f=Path('../exp_opt80/work/grams80.pt')
    if f.exists():
        g=torch.load(str(f),weights_only=False)
        if key in g: return g[key]['Hcal'],g[key]['Heval']
    return load_grams(key)
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    lf=open(RES/'step1_81.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_81.jsonl')} if (RES/'step1_81.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    def run_pipeline(ctx,su_eff,U,damp,Whf,Hc,He,gam,P,loc,do_exch):
        hs=hscale(ctx)
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V,kc,ovf,esec=iter0_initB80(U,H_it,4,ALLOWED)
        Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
        m_i0=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
        V2,kc2,hist,trig,bsec,prof=bcd_v80(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,ctx['blk'],4,ALLOWED,gammas=gam,P=P,local_last=loc)
        Wd2=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
        m_bcd=dict(cal=sq_metrics(Whf,Wd2,Hc),evl=sq_metrics(Whf,Wd2,He))
        ex=None
        if do_exch:
            H_reg=ctx['H_rot']+gam[-1]*hs*ctx['M_rms']
            Vpre=V2.clone()
            V2,kc2,ex=exchange_pass(V2,kc2,U,H_reg,ALLOWED,4)
            if not ex['mono_ok']: V2=Vpre
            Wd3=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
            m_bcd=dict(cal=sq_metrics(Whf,Wd3,Hc),evl=sq_metrics(Whf,Wd3,He))
        return dict(iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),unpacked=m_bcd,bcd_sec=bsec,trig=trig,exchange=ex,
                    mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback')))
    for key in MODS:
        Hc,He=load80(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
        ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
        su_eff=(ctx['su']*crms*PROD80*MULT).half().float(); U=ctx['W_rot']/su_eff[:,None]
        # damp scan (blk128 Dc-off, mult)
        damp_star=None; scan=[]
        for damp in DAMPS:
            H_it=ctx['H_rot']+damp*hscale(ctx)*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB80(U,H_it,4,ALLOWED)
            Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
            m=sq_metrics(Whf,Wd,He); scan.append((damp,round(m['rms'],4)))
            if damp_star is None and m['rms']<=0.328: damp_star=damp
        if damp_star is None: damp_star=DAMPS[-1]
        for cfgname,(gam,P,loc) in BCDCFGS.items():
            for do_exch in [False,True]:
                run=f'{cfgname}_exch{int(do_exch)}'
                if (key,run) in done: continue
                r=run_pipeline(ctx,su_eff,U,damp_star,Whf,Hc,He,gam,P,loc,do_exch)
                log(dict(key=key,run=run,bcd=cfgname,exch_flag=do_exch,damp_star=damp_star,damp_scan=scan,**r))
        if key in DIAG3:
            # Variant A: blk4096 Dc off (P5 reference config)
            ctxA=build_ctx76(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off')
            suA=(ctxA['su']*crms*PROD80*MULT).half().float(); UA=ctxA['W_rot']/suA[:,None]
            gam,P,loc=BCDCFGS['P5']
            run='VarA_blk4096_P5'
            if (key,run) not in done:
                r=run_pipeline(ctxA,suA,UA,damp_star,Whf,Hc,He,gam,P,loc,False)
                log(dict(key=key,run=run,ablation='VarA',damp_star=damp_star,**r))
            # Variant B: blk4096 + Dc a08cap4 / a12cap6 at damp_star
            for dcname,dc in [('a08',('a08',4.0)),('a12',('a12',6.0))]:
                run=f'VarB_{dcname}_blk4096'
                if (key,run) in done: continue
                ctxB=build_ctx76(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode=dc)
                suB=(ctxB['su']*crms*PROD80*MULT).half().float(); UB=ctxB['W_rot']/suB[:,None]
                # iter0 only first for acceptance rule
                H_it=ctxB['H_rot']+damp_star*hscale(ctxB)*ctxB['M_rms']
                Vd,kcd,ovfd,secd=iter0_initB80(UB,H_it,4,ALLOWED)
                Wd=decode_U76(Vd,suB,ctxB['sv'],ctxB['Dc'].half().float(),ctxB['din'],ctxB['dout'],4096).cpu()
                m_i0d=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
                # off reference iter0 cal at same layout? use blk4096 off iter0 from VarA run if present
                recs=[json.loads(l) for l in open(RES/'step1_81.jsonl')]
                refA=[x for x in recs if x['key']==key and x['run']=='VarA_blk4096_P5']
                off_cal=refA[0]['iter0']['cal']['sqnr'] if refA else None
                accept=bool(off_cal is not None and m_i0d['cal']['sqnr']>off_cal and m_i0d['evl']['rms']<=0.328)
                if accept:
                    V2,kc2,hist,trig,bsec,prof=bcd_v80(UB,ctxB['W_rot'],ctxB['H_rot'],ctxB['M_rms'],hscale(ctxB),Vd,kcd,suB,ctxB['sv'],ctxB['Dc'],ctxB['din'],ctxB['dout'],Whf,4096,4,ALLOWED,gammas=gam,P=P,local_last=loc)
                    Wd2=decode_U76(V2,suB,ctxB['sv'],ctxB['Dc'].half().float(),ctxB['din'],ctxB['dout'],4096).cpu()
                    m2=dict(cal=sq_metrics(Whf,Wd2,Hc),evl=sq_metrics(Whf,Wd2,He))
                    log(dict(key=key,run=run,ablation='VarB',dc_accepted=True,damp_star=damp_star,iter0=m_i0d,iter0_s=secd,unpacked=m2,bcd_sec=bsec,trig=trig,mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback'))))
                else:
                    log(dict(key=key,run=run,ablation='VarB',dc_accepted=False,damp_star=damp_star,iter0=m_i0d,iter0_s=secd,unpacked=None,bcd_sec=0.0))
                del ctxB; gc.collect(); torch.cuda.empty_cache()
            del ctxA; gc.collect(); torch.cuda.empty_cache()
        del ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    recs=[json.loads(l) for l in open(RES/'step1_81.jsonl')]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in recs:
        if 'ablation' not in r and r.get('unpacked'): groups[(r['bcd'],r.get('exch_flag',False))].append(r)
    cands=[]
    for combo,rs in groups.items():
        if len(rs)<6: continue
        rms_ok=all(x['unpacked']['evl']['rms']<=0.335 for x in rs)
        sec_ok=all((x['bcd_sec']+(x['exchange']['sec'] if x.get('exchange') else 0))<=5.0 for x in rs)
        cands.append(((rms_ok and sec_ok),sum(x['unpacked']['evl']['sqnr'] for x in rs)/len(rs),combo))
    cands.sort(reverse=True)
    sel=None
    if cands: sel=dict(bcd=cands[0][2][0],exchange=bool(cands[0][2][1]),rms_ok=bool(cands[0][0]),mean_evl=round(cands[0][1],3))
    json.dump(dict(selection=sel,groups={str(c):round(v,3) for _,v,c in cands}),open(RES/'step1_81_selection.json','w'),indent=2)
    print('SELECTION',sel,flush=True); print('STEP1-81 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
