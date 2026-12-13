"""exp75 Step 1 mini-ablation on L1 q/gate/down: damp_rel grid x gamma schedules x su-refit.
Checkpointed results/step1_75.jsonl. Selection logic at end -> results/step1_75_selection.json."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from packed75 import signs, to_rot, decode_U, decode_idx, rot_hessian, mrms_matrix, iter0_ldlq, bcd_v75
from fastbcd66 import build_balanced_ivf
from pathlib import Path
WORK=Path('../exp_opt75/work'); RES=Path('../exp_opt75/results')
MODULES=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']
DAMPS=[0.005,0.02,0.05,0.10,0.20]
SCHED={'A':(0.40,0.20,0.10,0.05),'B':(0.25,0.12,0.06,0.03),'C':(0.60,0.30,0.15,0.08)}

def load_grams(key):
    for f in ['../exp_opt74/work/grams74.pt','../exp_opt73/work/grams73.pt']:
        g=torch.load(f,weights_only=False)
        if key in g: return g[key]['Hcal'],g[key]['Heval']
    raise KeyError(key)

def build_ctx(Whf,Hc,use_dc,Cf):
    M,N=Whf.shape; din=signs(N); dout=signs(M)
    if use_dc:
        Hf=Hc.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
        Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
    else:
        Dc=torch.ones(N,device=DEV)
    W_rot=to_rot(Whf,Dc,din,dout)
    crms=float(Cf.square().mean().sqrt())
    su=(W_rot.square().mean(1).sqrt()/crms).half().float()
    U_star=W_rot/su[:,None]
    H_rot=rot_hessian(Hc,Dc,din); M_rms=mrms_matrix(Dc)
    dmean=float(Hc.float().diagonal().mean())
    return dict(Dc=Dc,din=din,dout=dout,W_rot=W_rot,su=su,U_star=U_star,H_rot=H_rot,M_rms=M_rms,dmean=dmean)

def metrics_unpacked(Whf,idx,su,Dc,din,dout,Cf,Hc,He):
    Wd=decode_idx(idx,Cf,su,Dc.half().float() if Dc is not None else None,din,dout).cpu()
    return dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))

def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    lf=open(RES/'step1_75.jsonl','a')
    done=set()
    if (RES/'step1_75.jsonl').exists():
        done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_75.jsonl')}
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-22:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    for key in MODULES:
        Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
        ctx_dc=build_ctx(Whf,Hc,True,Cf)
        iter0s={}
        for damp in DAMPS:
            run=f'iter0_d{damp}'
            if (key,run) in done and (key,f'iter0refit_d{damp}') in done: continue
            t0=time.time()
            ctx=ctx_dc; fb=False
            H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
            idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch)
            m=metrics_unpacked(Whf,idx,ctx['su'],ctx['Dc'],ctx['din'],ctx['dout'],Cf,Hc,He)
            if m['evl']['rms']>1.02*base.get(key,9e9) or m['evl']['rms']>0.36:
                ctx=build_ctx(Whf,Hc,False,Cf); fb=True
                H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
                idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch)
                m=metrics_unpacked(Whf,idx,ctx['su'],ctx['Dc'],ctx['din'],ctx['dout'],Cf,Hc,He)
            rec=dict(key=key,run=run,damp=damp,dc_fallback=fb,sec=round(time.time()-t0,1),metrics=m)
            if (key,run) not in done: log(rec)
            # post-iter0 su refit diagnostic (closed form, H_it)
            run2=f'iter0refit_d{damp}'
            if (key,run2) not in done:
                num=((ctx['W_rot']@H_it)*Q).sum(-1); den=((Q@H_it)*Q).sum(-1)+1e-12
                su_r=(num/den).half().float()
                m2=metrics_unpacked(Whf,idx,su_r,ctx['Dc'],ctx['din'],ctx['dout'],Cf,Hc,He)
                log(dict(key=key,run=run2,damp=damp,dc_fallback=fb,sec=0.0,metrics=m2))
            iter0s[damp]=(idx.cpu(),ctx)
        # BCD grid: best damp by evl (subject rms<=.335 if any) for refit variants; all damps x schedules refit off
        cand=sorted(iter0s.keys(),key=lambda d:-0)  # placeholder
        # choose best damp: max evl sqnr among iter0 records with rms<=0.335 else max evl
        best=None
        recs=[json.loads(l) for l in open(RES/'step1_75.jsonl')] if (RES/'step1_75.jsonl').exists() else []
        mine=[r for r in recs if r['key']==key and r['run'].startswith('iter0_d')]
        ok=[r for r in mine if r['metrics']['evl']['rms']<=0.335]
        pool=ok if ok else mine
        if pool: best=max(pool,key=lambda r:r['metrics']['evl']['sqnr'])['damp']
        for damp in DAMPS:
            if damp not in iter0s: continue
            idx_cpu,ctx=iter0s[damp]
            for sname,gam in SCHED.items():
                for refit in ([False,True] if damp==best else [False]):
                    run=f'bcd_d{damp}_{sname}_refit{int(refit)}'
                    if (key,run) in done: continue
                    idx1,su1,hist,trig,sec=bcd_v75(ctx['U_star'],ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],C,ivf,idx_cpu,ctx['su'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,gammas=gam,P=4,refit_passes=(1,3) if refit else ())
                    # unpacked (Dc fp16)
                    Wd=decode_idx(idx1,Cf,su1,ctx['Dc'].half().float(),ctx['din'],ctx['dout']).cpu()
                    Wbcd=decode_idx(idx1,Cf,su1,ctx['Dc'],ctx['din'],ctx['dout']).cpu()
                    parity=float((Wd-Wbcd).abs().max())
                    m=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
                    mono=all(h['mono_ok'] for h in hist)
                    log(dict(key=key,run=run,damp=damp,schedule=sname,refit=refit,bcd_sec=sec,trig=trig,parity=parity,mono_all=mono,hist=hist,metrics=m))
        del ctx_dc,iter0s; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    # selection: global combo (damp,schedule,refit) by mean evl across modules; eligible=all rms<=.335
    recs=[json.loads(l) for l in open(RES/'step1_75.jsonl')]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in recs:
        if r['run'].startswith('bcd_'): groups[(r['damp'],r['schedule'],r['refit'])].append(r)
    cands=[]
    for combo,rs in groups.items():
        if len(rs)<3: continue
        mean_evl=sum(r['metrics']['evl']['sqnr'] for r in rs)/len(rs)
        rms_ok=all(r['metrics']['evl']['rms']<=0.335 for r in rs)
        cands.append((rms_ok,mean_evl,combo))
    cands.sort(reverse=True)
    sel=None
    if cands: sel=dict(damp=cands[0][2][0],schedule=cands[0][2][1],refit=cands[0][2][2],rms_ok=cands[0][0],mean_evl=cands[0][1])
    json.dump(dict(selection=sel,groups={str(k):v[1] for k,v in groups.items()} if False else {str(c):round(v,3) for _,v,c in cands}),open(RES/'step1_75_selection.json','w'),indent=2)
    print('SELECTION',sel,flush=True)
    print('STEP1 DONE %.0fs'%(time.time()-t00),flush=True)

if __name__=='__main__': main()
