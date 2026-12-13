"""exp76 Step 2: selected config on 10 modules; strict pack parity; metrics on W_unpacked."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_idx76, bcd_v76
from packed75 import iter0_ldlq
from fastbcd66 import build_balanced_ivf
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt76/work'); RES=Path('../exp_opt76/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODULES=['model.layers.0.self_attn.q_proj','model.layers.0.self_attn.k_proj',
 'model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj',
 'model.layers.2.mlp.gate_proj','model.layers.3.mlp.gate_proj',
 'model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj','model.layers.35.mlp.down_proj']
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sel=json.load(open(RES/'step1_76_selection.json'))['final']
    damp=sel['damp']; gam=tuple(sel['gammas']); blk=sel['blk']; sink=sel['sinkhorn']
    dc_mode='off' if sel['dc_mode']=='off' else tuple(sel['dc_mode'])
    P=sel['P']; probes=tuple(sel['nprobes'])
    print('SELECTED',sel,flush=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
    r75={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt75/results/diag75.jsonl')}
    lf=open(RES/'diag76.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'diag76.jsonl')} if (RES/'diag76.jsonl').exists() else set()
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in MODULES:
            if key in done: print('skip',key,flush=True); continue
            t0=time.time()
            Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
            # unscaled (Dc off) iter0 RMS for guardrail when Dc active
            def iter0_of(ctx):
                H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
                ti=time.time(); idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch); ts=round(time.time()-ti,2)
                Wd=decode_idx76(idx,Cf,ctx['su'],ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
                return idx,Q,ts,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
            dc_active=(dc_mode!='off'); guard=False; unscaled_rms=None
            if dc_active:
                ctx0=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode='off')
                _,_,_,m0=iter0_of(ctx0); unscaled_rms=m0['evl']['rms']
                del ctx0; gc.collect(); torch.cuda.empty_cache()
            ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode=dc_mode)
            idx,Q,iter0_s,m_i0=iter0_of(ctx)
            if dc_active:
                ir=m_i0['evl']['rms']
                if ir>0.35 or (ir>0.335 and ir>1.02*unscaled_rms):
                    guard=True; dc_active=False
                    ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=sink,dc_mode='off')
                    idx,Q,iter0_s,m_i0=iter0_of(ctx)
            idx1,hist,trig,bcd_sec=bcd_v76(ctx['U_star'],ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],C,ivf,idx,ctx['su'],ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk,gammas=gam,P=P,nprobes=probes)
            su_final=ctx['su']
            # post-BCD su refit acceptance rule (Ablation C decision rule)
            W_unp=decode_idx76(idx1,Cf,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            m_unp=dict(cal=sq_metrics(Whf,W_unp,Hc),evl=sq_metrics(Whf,W_unp,He))
            Uh=Cf[idx1.to(DEV).long().reshape(-1)].reshape(M,N)
            H_reg=ctx['H_rot']+gam[-1]*ctx['dmean']*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*Uh).sum(-1); den=((Uh@H_reg)*Uh).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W_rf=decode_idx76(idx1,Cf,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            m_rf=dict(cal=sq_metrics(Whf,W_rf,Hc),evl=sq_metrics(Whf,W_rf,He))
            refit_accept=bool(m_rf['cal']['sqnr']>m_unp['cal']['sqnr'] and m_rf['evl']['rms']<=0.335)
            if refit_accept: su_final=su_new; W_unp=W_rf; m_unp=m_rf
            W_bcd=decode_idx76(idx1,Cf,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],blk).cpu()
            parity=float((W_unp-W_bcd).abs().max())
            Wex=P41.dequant(fx,key).T.contiguous().float()
            m_ex=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            torch.save(dict(idx=idx1.to(torch.uint16),su=su_final.half(),
                            sv=(None if not sink else ctx['sv'].half()),
                            Dc=(None if not dc_active else ctx['Dc'].half()),seed=42),str(WORK/f'packed_{tag}.pt'))
            rec=dict(key=key,dc_active=bool(dc_active),dc_guard=guard,unscaled_rms=unscaled_rms,
                     iter0_s=iter0_s,bcd_sec=bcd_sec,trig=trig,parity=parity,refit_accept=refit_accept,
                     iter0=m_i0,unpacked=m_unp,exl3=m_ex,exp75_iter0_evl=r75[key]['iter0_unpacked75']['evl'],
                     hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist],
                     total_sec=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'UNP evl',m_unp['evl'],'par',parity,'bcd_s',bcd_sec,'dc',dc_active,'exl3',m_ex['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
            del ctx,idx,Q,idx1,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    # exact bpw accounting (selected config; Dc stored-all upper bound + Dc-off variant)
    shapes=[json.loads(l)['shape_engine'] for l in open('../exp_opt72/results/metrics.jsonl')]  # [in,out] engine
    tot_p=sum(a*b for a,b in shapes)
    def total(sv_on,dc_on):
        t=1048576
        for a,b in shapes:
            M_,N_=b,a  # HF out,in
            t+=2*M_*(N_//8)+2*M_+(2*N_ if sv_on else 0)+(2*N_ if dc_on else 0)
        return t
    acct=dict(total_params=tot_p,
              with_Dc_all=dict(bytes=total(sink,True),bpw=total(sink,True)*8/tot_p),
              Dc_off=dict(bytes=total(sink,False),bpw=total(sink,False)*8/tot_p))
    json.dump(acct,open(RES/'bpw76.json','w'),indent=2)
    print('BPW',acct,flush=True); print('DIAG76 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
