"""exp80 Part 3 mini-ablation: InitB-K17sub x delta_mult x BCD configs; L35 Dc diagnostic."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed80 import iter0_initB80, bcd_v80
from sphere80 import build_k17sub
from pathlib import Path
WORK=Path('../exp_opt80/work'); RES=Path('../exp_opt80/results')
MODS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
PROD80=0.9984*0.9906
BCDCFGS={'P4a':((0.45,0.20,0.08,0.03),4,True),'P4b':((0.60,0.30,0.15,0.08),4,True),'P5':((0.50,0.25,0.12,0.06,0.03),5,True)}
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    lf=open(RES/'step1_80.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_80.jsonl')} if (RES/'step1_80.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    def run_iter0(ctx,su_eff,U,damp,Whf,Hc,He):
        H_it=ctx['H_rot']+damp*hscale(ctx)*ctx['M_rms']
        V,kc,ovf,sec=iter0_initB80(U,H_it,4,ALLOWED)
        Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
        return V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
    for key in MODS:
        Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
        ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
        hs=hscale(ctx)
        su1=(ctx['su']*crms*PROD80).half().float(); U1=ctx['W_rot']/su1[:,None]
        damp_star=None; scan=[]
        for damp in DAMPS:
            V,kc,ovf,sec,m=run_iter0(ctx,su1,U1,damp,Whf,Hc,He)
            scan.append((damp,round(m['evl']['rms'],4),round(float(ovf),3)))
            if damp_star is None and m['evl']['rms']<=0.328: damp_star=damp
        if damp_star is None: damp_star=DAMPS[-1]
        for mult in [0.96,1.0,1.04]:
            su_eff=(ctx['su']*crms*PROD80*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
            V,kc,ovf,esec,m_i0=run_iter0(ctx,su_eff,U,damp_star,Whf,Hc,He)
            for cfgname,(gam,P,loc) in BCDCFGS.items():
                run=f'B_m{mult}_{cfgname}'
                if (key,run) in done: continue
                V2,kc2,hist,trig,bsec,prof=bcd_v80(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,ALLOWED,gammas=gam,P=P,local_last=loc)
                Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
                m2=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
                mono=all(h['mono_ok'] for h in hist if not h.get('fallback'))
                gsum=kc2.reshape(M,-1,4).sum(-1)
                log(dict(key=key,run=run,mult=mult,bcd=cfgname,damp_star=damp_star,damp_scan=scan,h_scale=round(hs,6),
                         iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),unpacked=m2,bcd_sec=bsec,trig=trig,mono_all=mono,
                         frac_K17=round(float((gsum==17).float().mean()),4),
                         hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist]))
        if key=='model.layers.35.mlp.down_proj':
            # Dc diagnostic at best-so-far combo for this module (max evl among its runs, RMS<=0.335 else max evl)
            recs=[json.loads(l) for l in open(RES/'step1_80.jsonl') if json.loads(l)['key']==key]
            cand=[r for r in recs if r['unpacked']['evl']['rms']<=0.335] or recs
            b=max(cand,key=lambda r:r['unpacked']['evl']['sqnr'])
            gam,P,loc=BCDCFGS[b['bcd']]; mult=b['mult']
            for dcname,dc,blk in [('a15_blk128',('a15',8.0),128),('a25_blk128',('a25',15.0),128),('a25_blk4096',('a25',15.0),4096)]:
                run=f'Dc_{dcname}'
                if (key,run) in done: continue
                ctxd=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=True,dc_mode=dc)
                hsd=hscale(ctxd)
                su_d=(ctxd['su']*crms*PROD80*mult).half().float(); U_d=ctxd['W_rot']/su_d[:,None]
                # iter0 at damp_star (from off scan) with Dc ctx
                H_it=ctxd['H_rot']+damp_star*hsd*ctxd['M_rms']
                Vd,kcd,ovfd,secd=iter0_initB80(U_d,H_it,4,ALLOWED)
                Wd=decode_U76(Vd,su_d,ctxd['sv'],ctxd['Dc'].half().float(),ctxd['din'],ctxd['dout'],blk).cpu()
                m_i0d=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
                V2,kc2,hist,trig,bsec,prof=bcd_v80(U_d,ctxd['W_rot'],ctxd['H_rot'],ctxd['M_rms'],hsd,Vd,kcd,su_d,ctxd['sv'],ctxd['Dc'],ctxd['din'],ctxd['dout'],Whf,blk,4,ALLOWED,gammas=gam,P=P,local_last=loc)
                Wd2=decode_U76(V2,su_d,ctxd['sv'],ctxd['Dc'].half().float(),ctxd['din'],ctxd['dout'],blk).cpu()
                m2=dict(cal=sq_metrics(Whf,Wd2,Hc),evl=sq_metrics(Whf,Wd2,He))
                log(dict(key=key,run=run,ablation='DcDiag',mult=mult,bcd=b['bcd'],damp_star=damp_star,h_scale=round(hsd,6),
                         iter0=m_i0d,iter0_s=secd,unpacked=m2,bcd_sec=bsec,trig=trig,mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback'))))
                del ctxd; gc.collect(); torch.cuda.empty_cache()
        del ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    recs=[json.loads(l) for l in open(RES/'step1_80.jsonl')]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in recs:
        if 'ablation' not in r: groups[(r['mult'],r['bcd'])].append(r)
    cands=[]
    for combo,rs in groups.items():
        if len(rs)<5: continue
        rms_ok=all(x['unpacked']['evl']['rms']<=0.335 for x in rs)
        cands.append((rms_ok,sum(x['unpacked']['evl']['sqnr'] for x in rs)/len(rs),combo))
    cands.sort(reverse=True)
    sel=None
    if cands: sel=dict(mult=cands[0][2][0],bcd=cands[0][2][1],rms_ok=bool(cands[0][0]),mean_evl=round(cands[0][1],3))
    json.dump(dict(selection=sel,groups={str(c):round(v,3) for _,v,c in cands}),open(RES/'step1_80_selection.json','w'),indent=2)
    print('SELECTION',sel,flush=True); print('STEP1-80 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
