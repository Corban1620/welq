"""exp76 Step 1: Ablations A (damp x schedule, M0), B (modes x Dc), C (post-BCD su refit + probe/pass).
Checkpointed results/step1_76.jsonl; selection -> results/step1_76_selection.json."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_idx76, bcd_v76
from packed75 import iter0_ldlq
from fastbcd66 import build_balanced_ivf
from pathlib import Path
WORK=Path('../exp_opt76/work'); RES=Path('../exp_opt76/results')
MODS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
DAMPS_A=[0.10,0.25,0.50,1.00]
SCHED={'S1':(0.60,0.30,0.15,0.08),'S2':(0.80,0.40,0.20,0.10),'S3':(1.20,0.60,0.30,0.15)}
DC_OFF='off'; DC_A25=('a25',15.0); DC_A15=('a15',8.0)

def unpacked_metrics(Whf,idx,su,sv,Dc,din,dout,blk,Cf,Hc,He):
    Wd=decode_idx76(idx,Cf,su,sv,Dc.half().float() if Dc is not None else None,din,dout,blk).cpu()
    return dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He)),Wd

def run_iter0_bcd(key,ctx,damp,gammas,P,nprobes,Whf,Hc,He,C,Cf,srch,ivf,tag):
    H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
    ti=time.time(); idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch); iter0_s=round(time.time()-ti,2)
    m_i0,_=unpacked_metrics(Whf,idx,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],ctx['blk'],Cf,Hc,He)
    idx1,hist,trig,bcd_sec=bcd_v76(ctx['U_star'],ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],C,ivf,idx,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,ctx['blk'],gammas=gammas,P=P,nprobes=nprobes)
    m_unp,W_unp=unpacked_metrics(Whf,idx1,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],ctx['blk'],Cf,Hc,He)
    W_bcd=decode_idx76(idx1,Cf,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],ctx['blk']).cpu()
    parity=float((W_unp-W_bcd).abs().max())
    return dict(tag=tag,iter0_s=iter0_s,bcd_sec=bcd_sec,trig=trig,parity=parity,
                iter0=m_i0,unpacked=m_unp,
                hist=[dict(ps=h.get('pass_'),g=h.get('gamma'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist],
                _idx=idx1,_ctx=ctx)

def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
    lf=open(RES/'step1_76.jsonl','a')
    done=set()
    if (RES/'step1_76.jsonl').exists():
        done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_76.jsonl')}
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    storage={}
    # ---------- Ablation A: M0 (blk128, sv=1, Dc=1) ----------
    for key in MODS:
        Hc,He=load_grams(key); Whf=get_w(SRC,key).float()
        ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=False,dc_mode='off')
        for damp in DAMPS_A:
            for sname,gam in SCHED.items():
                run=f'A_d{damp}_{sname}'
                if (key,run) in done: continue
                r=run_iter0_bcd(key,ctx,damp,gam,4,(3,3,3),Whf,Hc,He,C,Cf,srch,ivf,run)
                r.pop('_idx'); r.pop('_ctx')
                log(dict(key=key,run=run,ablation='A',damp=damp,schedule=sname,**r))
        del ctx; gc.collect(); torch.cuda.empty_cache()
    def pick_combo(recs,groupkey):
        from collections import defaultdict
        g=defaultdict(list)
        for r in recs: g[groupkey(r)].append(r)
        cands=[]
        for combo,rs in g.items():
            if len(rs)<5: continue
            rms_ok=all(x['unpacked']['evl']['rms']<=0.335 for x in rs)
            cands.append((rms_ok,sum(x['unpacked']['evl']['sqnr'] for x in rs)/len(rs),combo))
        cands.sort(reverse=True)
        return cands[0] if cands else (False,-1,None)
    recs=[json.loads(l) for l in open(RES/'step1_76.jsonl')]
    rms_ok,mean_evl,bestA=pick_combo([r for r in recs if r.get('ablation')=='A'],lambda r:(r['damp'],r['schedule']))
    damp_star,sched_star=bestA; gam_star=SCHED[sched_star]
    print('ABLATION A best',bestA,'rms_ok',rms_ok,flush=True)
    # ---------- Ablation B: modes x Dc at best (damp,gamma) ----------
    MODES={'M1':(128,True),'M2':(4096,False),'M3':(4096,True)}
    for key in MODS:
        Hc,He=load_grams(key); Whf=get_w(SRC,key).float()
        unscaled_rms={}
        for mname,(blk,sink) in MODES.items():
            for dcname,dc in [('off',DC_OFF),('a25',DC_A25),('a15',DC_A15)]:
                run=f'B_{mname}_dc{dcname}'
                if (key,run) in done: continue
                ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode=dc)
                r=run_iter0_bcd(key,ctx,damp_star,gam_star,4,(3,3,3),Whf,Hc,He,C,Cf,srch,ivf,run)
                dc_active=(dc!='off'); guard=False
                if dcname=='off': unscaled_rms[mname]=r['iter0']['evl']['rms']
                if dc_active:
                    ir=r['iter0']['evl']['rms']; ur=unscaled_rms.get(mname,9e9)
                    if ir>0.35 or (ir>0.335 and ir>1.02*ur):
                        guard=True; dc_active=False
                        ctx0=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode='off')
                        r=run_iter0_bcd(key,ctx0,damp_star,gam_star,4,(3,3,3),Whf,Hc,He,C,Cf,srch,ivf,run)
                        del ctx0
                r.pop('_idx'); r.pop('_ctx')
                log(dict(key=key,run=run,ablation='B',mode=mname,dc=dcname,dc_active=bool(dc_active),dc_guard=guard,
                         unscaled_rms=unscaled_rms.get(mname),build_sec=ctx['build_sec'],**r))
                del ctx; gc.collect(); torch.cuda.empty_cache()
    recs=[json.loads(l) for l in open(RES/'step1_76.jsonl')]
    # include M0 at best combo as candidate mode
    m0recs=[r for r in recs if r.get('ablation')=='A' and r['damp']==damp_star and r['schedule']==sched_star]
    for r in m0recs: r2=dict(r); r2['ablation']='B'; r2['mode']='M0'; r2['dc']='off'; r2['dc_active']=False; r2['dc_guard']=False; recs.append(r2)
    rms_okB,meanB,bestB=pick_combo([r for r in recs if r.get('ablation')=='B'],lambda r:(r['mode'],r['dc']))
    print('ABLATION B best',bestB,'rms_ok',rms_okB,'mean',meanB,flush=True)
    mode_star,dc_star=bestB
    blk_star,sink_star={'M0':(128,False),'M1':(128,True),'M2':(4096,False),'M3':(4096,True)}[mode_star]
    dc_mode_star={'off':'off','a25':DC_A25,'a15':DC_A15}[dc_star]
    # ---------- Ablation C: post-BCD su refit + probe/pass variants ----------
    C_MODS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
    for key in C_MODS:
        Hc,He=load_grams(key); Whf=get_w(SRC,key).float()
        ctx=build_ctx76(Whf,Hc,Cf,blk=blk_star,sinkhorn=sink_star,dc_mode=dc_mode_star)
        # winner BCD once
        run='C_base'
        if (key,run) not in done:
            r=run_iter0_bcd(key,ctx,damp_star,gam_star,4,(3,3,3),Whf,Hc,He,C,Cf,srch,ivf,run)
            idx1=r.pop('_idx'); r.pop('_ctx')
            log(dict(key=key,run=run,ablation='C',**r))
            # post-BCD su refit
            Uh=Cf[idx1.to(DEV).long().reshape(-1)].reshape(Whf.shape[0],Whf.shape[1])
            H_reg=ctx['H_rot']+gam_star[-1]*ctx['dmean']*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*Uh).sum(-1); den=((Uh@H_reg)*Uh).sum(-1)+1e-12
            su_new=(num/den).half().float()
            m_new,_=unpacked_metrics(Whf,idx1,su_new,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],ctx['blk'],Cf,Hc,He)
            base_unp=r['unpacked']
            accept=bool(m_new['cal']['sqnr']>base_unp['cal']['sqnr'] and m_new['evl']['rms']<=0.335)
            log(dict(key=key,run='C_surefit_post',ablation='C',accept=accept,
                     d_evl=round(m_new['evl']['sqnr']-base_unp['evl']['sqnr'],3),d_cal=round(m_new['cal']['sqnr']-base_unp['cal']['sqnr'],3),
                     d_rms=round(m_new['evl']['rms']-base_unp['evl']['rms'],4),metrics=m_new))
        for vname,P,gam,probes in [('C_P5',5,tuple(list(gam_star)+[gam_star[-1]]),(4,3,2,2)),('C_probe423',4,gam_star,(4,3,2))]:
            if (key,vname) in done: continue
            r=run_iter0_bcd(key,ctx,damp_star,gam,P,probes,Whf,Hc,He,C,Cf,srch,ivf,vname)
            r.pop('_idx'); r.pop('_ctx')
            log(dict(key=key,run=vname,ablation='C',P=P,nprobes=list(probes),**r))
        del ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    recs=[json.loads(l) for l in open(RES/'step1_76.jsonl')]
    # final selection: P/probes among C variants on 4 modules
    def pickC(variant):
        rs=[r for r in recs if r.get('run')==variant]
        if len(rs)<4: return (False,-9)
        return (all(r['unpacked']['evl']['rms']<=0.335 for r in rs), sum(r['unpacked']['evl']['sqnr'] for r in rs)/len(rs))
    candsC={v:pickC(v) for v in ['C_base','C_P5','C_probe423']}
    okC=[v for v,(ok,mn) in candsC.items() if ok]
    pick=max(okC,key=lambda v:candsC[v][1]) if okC else max(candsC,key=lambda v:candsC[v][1])
    P_star=5 if pick=='C_P5' else 4
    probes_star=(4,3,2,2) if pick=='C_P5' else ((4,3,2) if pick=='C_probe423' else (3,3,3))
    gam_final=tuple(list(gam_star)+[gam_star[-1]]) if pick=='C_P5' else gam_star
    final=dict(damp=damp_star,gammas=list(gam_final),schedule=sched_star,blk=blk_star,sinkhorn=sink_star,
               dc_mode=('off' if dc_mode_star=='off' else list(dc_mode_star)),mode=mode_star,dc=dc_star,
               P=P_star,nprobes=list(probes_star),C_pick=pick,C_stats={k:[bool(v[0]),round(v[1],3)] for k,v in candsC.items()})
    json.dump(dict(A_best=[damp_star,sched_star],A_rms_ok=bool(rms_ok),B_best=[mode_star,dc_star],B_rms_ok=bool(rms_okB),final=final),
              open(RES/'step1_76_selection.json','w'),indent=2)
    print('FINAL SELECTION',final,flush=True)
    print('STEP1-76 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
