"""exp75 Step 2: apply selected config to 10 modules; mandatory pack-reload parity;
metrics strictly on W_unpacked vs iter0 (exp75), exp74 iter0, Stock EXL3."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams, build_ctx, metrics_unpacked, SCHED
from packed75 import iter0_ldlq, bcd_v75, decode_idx
from fastbcd66 import build_balanced_ivf
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt75/work'); RES=Path('../exp_opt75/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODULES=['model.layers.0.self_attn.q_proj','model.layers.0.self_attn.k_proj',
 'model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj',
 'model.layers.2.mlp.gate_proj','model.layers.3.mlp.gate_proj',
 'model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj','model.layers.35.mlp.down_proj']
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sel=json.load(open(RES/'step1_75_selection.json'))['selection']
    damp=sel['damp']; gam=SCHED[sel['schedule']]; refit=sel['refit']
    print('SELECTED',sel,flush=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); srch=S8.make_search(C); ivf=build_balanced_ivf(C,1024,72)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    r74={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt74/results/diag74.jsonl')}
    lf=open(RES/'diag75.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'diag75.jsonl')} if (RES/'diag75.jsonl').exists() else set()
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in MODULES:
            if key in done: print('skip',key,flush=True); continue
            t0=time.time()
            Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape
            ctx=build_ctx(Whf,Hc,True,Cf); fb=False
            H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
            ti=time.time(); idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch); iter0_s=round(time.time()-ti,2)
            m_i0=metrics_unpacked(Whf,idx,ctx['su'],ctx['Dc'],ctx['din'],ctx['dout'],Cf,Hc,He)
            if m_i0['evl']['rms']>1.02*base.get(key,9e9) or m_i0['evl']['rms']>0.36:
                ctx=build_ctx(Whf,Hc,False,Cf); fb=True
                H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
                ti=time.time(); idx,Q=iter0_ldlq(ctx['U_star'],H_it,C,srch); iter0_s=round(time.time()-ti,2)
                m_i0=metrics_unpacked(Whf,idx,ctx['su'],ctx['Dc'],ctx['din'],ctx['dout'],Cf,Hc,He)
            idx1,su1,hist,trig,bcd_sec=bcd_v75(ctx['U_star'],ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],C,ivf,idx,ctx['su'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,gammas=gam,P=4,refit_passes=(1,3) if refit else ())
            W_unp=decode_idx(idx1,Cf,su1,ctx['Dc'].half().float(),ctx['din'],ctx['dout']).cpu()
            W_bcd=decode_idx(idx1,Cf,su1,ctx['Dc'],ctx['din'],ctx['dout']).cpu()
            parity=float((W_unp-W_bcd).abs().max())
            m_unp=dict(cal=sq_metrics(Whf,W_unp,Hc),evl=sq_metrics(Whf,W_unp,He))
            Wex=P41.dequant(fx,key).T.contiguous().float()
            m_ex=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            torch.save(dict(idx=idx1.to(torch.uint16),su=su1.half(),Dc=ctx['Dc'].half(),seed=42),str(WORK/f'packed_{tag}.pt'))
            mb=2*M*(N//8)+2*M+2*N; bpw_mod=mb*8/(M*N)
            rec=dict(key=key,dc_fallback=fb,iter0_s=iter0_s,bcd_sec=bcd_sec,trig=trig,hist=hist,
                     parity=parity,iter0_unpacked75=m_i0,unpacked=m_unp,exl3=m_ex,
                     exp74_iter0_evl=r74[key]['iter0_unpacked']['evl'],pack_bytes_excl_C=mb,bpw_module_excl_C=bpw_mod,total_sec=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'UNP evl',m_unp['evl'],'par',parity,'bcd_s',bcd_sec,'exl3evl',m_ex['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
            del ctx,H_it,idx,Q,idx1,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    recs=[json.loads(l) for l in open(RES/'diag75.jsonl')]
    tot_p=sum(r['pack_bytes_excl_C'] for r in recs)
    # model-wide extrapolation from exp72 shapes
    shapes=[json.loads(l)['shape_engine'] for l in open('../exp_opt72/results/metrics.jsonl')]
    tot_params=sum(a*b for a,b in shapes)
    tot_bytes=sum(2*a*(b//8)+2*a+2*b for a,b in shapes)+1048576
    acct=dict(total_params=tot_params,total_bytes_incl_C=tot_bytes,bpw_modelwide=tot_bytes*8/tot_params)
    json.dump(acct,open(RES/'bpw75.json','w'),indent=2)
    print('BPW',acct,flush=True)
    print('DIAG75 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
