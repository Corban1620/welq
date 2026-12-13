"""exp78 Part 3 mini-ablation: Sphere4 vs Sphere8 x delta_mult x gamma schedule, adaptive damp per module."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed78 import iter0_cs_ldlq, bcd_v78
from pathlib import Path
WORK=Path('../exp_opt78/work'); RES=Path('../exp_opt78/results')
MODS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
DAMPS=[0.02,0.05,0.10,0.25,0.50]
SCHED={'S1':(0.60,0.30,0.15,0.08),'A':(0.40,0.20,0.10,0.05)}
PROD={4:1.023*0.9906,8:1.0053*0.9906}
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    lf=open(RES/'step1_78.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_78.jsonl')} if (RES/'step1_78.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    for key in MODS:
        Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
        ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
        for G,Kmax in [(4,16),(8,32)]:
            su_eff=(ctx['su']*crms*PROD[G]).half().float()
            U=ctx['W_rot']/su_eff[:,None]
            # adaptive damp scan at mult=1.0
            damp_star=None; scan=[]
            for damp in DAMPS:
                H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
                V,kc,ovf,sec=iter0_cs_ldlq(U,H_it,G,Kmax)
                Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
                m=sq_metrics(Whf,Wd,He); scan.append((damp,m['rms'],round(ovf,3)))
                if damp_star is None and m['rms']<=0.325: damp_star=damp
            if damp_star is None: damp_star=DAMPS[-1]
            for mult in [0.95,1.0,1.05,1.12]:
                su_m=(ctx['su']*crms*PROD[G]*mult).half().float()
                U_m=ctx['W_rot']/su_m[:,None]
                H_it=ctx['H_rot']+damp_star*ctx['dmean']*ctx['M_rms']
                V,kc,ovf,esec=iter0_cs_ldlq(U_m,H_it,G,Kmax)
                Wd=decode_U76(V,su_m,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
                m_i0=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
                for sname,gam in SCHED.items():
                    run=f'G{G}_m{mult}_{sname}'
                    if (key,run) in done: continue
                    V2,kc2,hist,trig,bsec=bcd_v78(U_m,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],None,None,V,kc,su_m,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,G,Kmax,gammas=gam,P=4)
                    Wd2=decode_U76(V2,su_m,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
                    m2=dict(cal=sq_metrics(Whf,Wd2,Hc),evl=sq_metrics(Whf,Wd2,He))
                    mono=all(h['mono_ok'] for h in hist)
                    log(dict(key=key,run=run,G=G,mult=mult,schedule=sname,damp_star=damp_star,damp_scan=scan,
                             iter0=m_i0,iter0_s=esec,overflow=ovf,unpacked=m2,bcd_sec=bsec,trig=trig,mono_all=mono,
                             hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist]))
        del ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    recs=[json.loads(l) for l in open(RES/'step1_78.jsonl')]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in recs: groups[(r['G'],r['mult'],r['schedule'])].append(r)
    cands=[]
    for combo,rs in groups.items():
        if len(rs)<5: continue
        rms_ok=all(x['unpacked']['evl']['rms']<=0.335 for x in rs)
        cands.append((rms_ok,sum(x['unpacked']['evl']['sqnr'] for x in rs)/len(rs),combo))
    cands.sort(reverse=True)
    sel=None
    if cands: sel=dict(G=cands[0][2][0],mult=cands[0][2][1],schedule=cands[0][2][2],rms_ok=bool(cands[0][0]),mean_evl=round(cands[0][1],3))
    json.dump(dict(selection=sel,groups={str(c):round(v,3) for _,v,c in cands}),open(RES/'step1_78_selection.json','w'),indent=2)
    print('SELECTION',sel,flush=True); print('STEP1-78 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
