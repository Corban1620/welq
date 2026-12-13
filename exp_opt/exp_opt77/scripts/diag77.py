"""exp77 Part 2 Test 2a: exp76 M1 layout + per-module adaptive damp_rel + conditional Dc(a15,cap8).
P4 3G1L_P322 BCD, post-BCD su refit accept-rule, metrics strictly on W_unpacked. Checkpointed."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_idx76, bcd_v76
from packed75 import iter0_ldlq
from fastbcd66 import build_balanced_ivf
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt77/work'); RES=Path('../exp_opt77/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
DAMPS=[0.02,0.05,0.10,0.25,0.50]
def iter0_of(ctx,damp,Whf,Hc,He,C,Cf,srch):
    H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
    ti=time.time(); idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch); ts=round(time.time()-ti,2)
    Wd=decode_idx76(idx,Cf,ctx['su'],ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
    return idx,ts,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,Hc)),Wd
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
    r76={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt76/results/diag76.jsonl')}
    lf=open(RES/'diag77.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'diag77.jsonl')} if (RES/'diag77.jsonl').exists() else set()
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in MODS:
            if key in done: print('skip',key,flush=True); continue
            t0=time.time()
            Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
            # adaptive damp scan (Dc off, sinkhorn M1): smallest damp with iter0 RMS<=0.325
            ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
            scan=[]; chosen=None
            for damp in DAMPS:
                idx,ts,m,_wd=iter0_of(ctx,damp,Whf,Hc,He,C,Cf,srch)
                scan.append((damp,m['evl']['rms']))
                if m['evl']['rms']<=0.325 and chosen is None: chosen=(damp,idx,m,ts)
            if chosen is None:
                damp=max(DAMPS); idx,ts,m,_wd=iter0_of(ctx,damp,Whf,Hc,He,C,Cf,srch); chosen=(damp,idx,m,ts)
            damp,idx,m_i0,iter0_s=chosen
            # Dc(a15,cap8) test at chosen damp
            ctx_dc=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode=('a15',8.0))
            idx_dc,ts_dc,m_dc=iter0_of(ctx_dc,damp,Whf,Hc,He,C,Cf,srch)[:3] if False else (None,None,None)
            # (iter0_of returns 4-tuple; redo properly)
            idx_dc,ts_dc,m_dc,_wd2=iter0_of(ctx_dc,damp,Whf,Hc,He,C,Cf,srch)
            dc_active=bool(m_dc['cal']['sqnr']>m_i0['cal']['sqnr'] and m_dc['evl']['rms']<=0.325)
            if dc_active: ctx,idx,m_i0,iter0_s=ctx_dc,idx_dc,m_dc,ts_dc
            else: del ctx_dc
            idx1,hist,trig,bcd_sec=bcd_v76(ctx['U_star'],ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],C,ivf,idx,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,ctx['blk'],gammas=(0.40,0.20,0.10,0.05),P=4,nprobes=(3,2,2))
            su_final=ctx['su']
            W_unp=decode_idx76(idx1,Cf,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
            m_unp=dict(cal=sq_metrics(Whf,W_unp,Hc),evl=sq_metrics(Whf,W_unp,He))
            Uh=Cf[idx1.to(DEV).long().reshape(-1)].reshape(M,N)
            H_reg=ctx['H_rot']+0.05*ctx['dmean']*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*Uh).sum(-1); den=((Uh@H_reg)*Uh).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W_rf=decode_idx76(idx1,Cf,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
            m_rf=dict(cal=sq_metrics(Whf,W_rf,Hc),evl=sq_metrics(Whf,W_rf,He))
            refit_accept=bool(m_rf['cal']['sqnr']>m_unp['cal']['sqnr'] and m_rf['evl']['rms']<=0.335)
            if refit_accept: su_final=su_new; W_unp=W_rf; m_unp=m_rf
            W_bcd=decode_idx76(idx1,Cf,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],ctx['blk']).cpu()
            parity=float((W_unp-W_bcd).abs().max())
            Wex=P41.dequant(fx,key).T.contiguous().float()
            m_ex=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            torch.save(dict(idx=idx1.to(torch.uint16),su=su_final.half(),sv=ctx['sv'].half(),
                            Dc=(ctx['Dc'].half() if dc_active else None),seed=42),str(WORK/f'packed2a_{tag}.pt'))
            rec=dict(key=key,damp_scan=[(d,round(r,4)) for d,r in scan],damp_chosen=damp,dc_active=dc_active,
                     dc_test=dict(cal=m_dc['cal']['sqnr'],rms=m_dc['evl']['rms'],off_cal=m_i0['cal']['sqnr']),
                     iter0_s=iter0_s,bcd_sec=bcd_sec,trig=trig,parity=parity,refit_accept=refit_accept,
                     iter0=m_i0,unpacked=m_unp,exl3=m_ex,exp76_unpacked_evl=r76[key]['unpacked']['evl'],
                     total_sec=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'damp',damp,'dc',dc_active,'UNP evl',m_unp['evl'],'par',parity,'bcd_s',bcd_sec,'exl3',m_ex['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
            del ctx,idx,idx1,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('DIAG77 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
