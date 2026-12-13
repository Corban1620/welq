"""exp79 Step 2 mini-ablation: Init A(1/2 polish) vs Init B x delta_mult x BCD(P3/P4), adaptive damp."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed79 import iter0_initA, iter0_initB, bcd_v79
from pathlib import Path
WORK=Path('../exp_opt79/work'); RES=Path('../exp_opt79/results')
MODS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
DAMPS=[0.02,0.05,0.10,0.25,0.50]
PROD4=1.023*0.9906*0.9944/0.9944  # beta*Delta from Part1 Sphere4K17: beta .9944 * delta .9906
PROD4=0.9944*0.9906
def run_iter0(init,U,H_it,Whf,ctx,su_eff):
    if init=='A1': V,kc,ovf,sec=iter0_initA(U,H_it,4,17,1)
    elif init=='A2': V,kc,ovf,sec=iter0_initA(U,H_it,4,17,2)
    else: V,kc,ovf,sec=iter0_initB(U,H_it,4,17)
    Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
    return V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,load_grams_cache[0]),evl=sq_metrics(Whf,Wd,load_grams_cache[1]))
load_grams_cache=[None,None]
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    lf=open(RES/'step1_79.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_79.jsonl')} if (RES/'step1_79.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    for key in MODS:
        Hc,He=load_grams(key); load_grams_cache[0]=Hc; load_grams_cache[1]=He
        Whf=get_w(SRC,key).float(); M,N=Whf.shape
        ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
        for init in ['A1','A2','B']:
            # damp scan at mult=1.0
            su1=(ctx['su']*crms*PROD4).half().float(); U1=ctx['W_rot']/su1[:,None]
            damp_star=None; scan=[]
            for damp in DAMPS:
                H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
                V,kc,ovf,sec,m=run_iter0(init,U1,H_it,Whf,ctx,su1)
                scan.append((damp,round(m['evl']['rms'],4)))
                if damp_star is None and m['evl']['rms']<=0.325: damp_star=damp
            if damp_star is None: damp_star=DAMPS[-1]
            for mult in [0.95,1.0,1.05]:
                su_eff=(ctx['su']*crms*PROD4*mult).half().float()
                U=ctx['W_rot']/su_eff[:,None]
                H_it=ctx['H_rot']+damp_star*ctx['dmean']*ctx['M_rms']
                V,kc,ovf,esec,m_i0=run_iter0(init,U,H_it,Whf,ctx,su_eff)
                for cfgname,gam,P,loc in [('P3',(0.50,0.20,0.08),3,False),('P4',(0.60,0.30,0.15,0.08),4,True)]:
                    run=f'{init}_m{mult}_{cfgname}'
                    if (key,run) in done: continue
                    V2,kc2,hist,trig,bsec=bcd_v79(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,17,gammas=gam,P=P,local_last=loc)
                    Wd=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
                    m2=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
                    mono=all(h['mono_ok'] for h in hist if not h.get('fallback'))
                    log(dict(key=key,run=run,init=init,mult=mult,bcd=cfgname,damp_star=damp_star,damp_scan=scan,
                             iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),unpacked=m2,bcd_sec=bsec,trig=trig,mono_all=mono,
                             hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist]))
        del ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    recs=[json.loads(l) for l in open(RES/'step1_79.jsonl')]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in recs: groups[(r['init'],r['mult'],r['bcd'])].append(r)
    cands=[]
    for combo,rs in groups.items():
        if len(rs)<5: continue
        rms_ok=all(x['unpacked']['evl']['rms']<=0.335 for x in rs)
        cands.append((rms_ok,sum(x['unpacked']['evl']['sqnr'] for x in rs)/len(rs),combo))
    cands.sort(reverse=True)
    sel=None
    if cands: sel=dict(init=cands[0][2][0],mult=cands[0][2][1],bcd=cands[0][2][2],rms_ok=bool(cands[0][0]),mean_evl=round(cands[0][1],3))
    json.dump(dict(selection=sel,groups={str(c):round(v,3) for _,v,c in cands}),open(RES/'step1_79_selection.json','w'),indent=2)
    print('SELECTION',sel,flush=True); print('STEP1-79 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
