"""exp81 Step 3: selected config on 14 modules (10 core + 4 spot); exact pack parity; gate tally."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed80 import iter0_initB80, bcd_v80
from packed81 import exchange_pass
from sphere79 import LeaderCoder, dp_tables79, sigma3
from sphere80 import build_k17sub, pack4_80, unpack4_80
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt81/work'); RES=Path('../exp_opt81/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
CORE=['model.layers.0.self_attn.q_proj','model.layers.0.self_attn.k_proj',
 'model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj',
 'model.layers.2.mlp.gate_proj','model.layers.3.mlp.gate_proj',
 'model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj','model.layers.35.mlp.down_proj']
SPOT=['model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj','model.layers.16.mlp.gate_proj','model.layers.23.mlp.down_proj']
PROD80=0.9984*0.9906; MULT=1.04
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
BCDCFGS={'P4a':((0.45,0.20,0.08,0.03),4,True),'P4b':((0.55,0.25,0.10,0.04),4,True),'P5':((0.50,0.25,0.12,0.06,0.03),5,True)}
def load81(key):
    f=Path('../exp_opt80/work/grams80.pt')
    if f.exists():
        g=torch.load(str(f),weights_only=False)
        if key in g: return g[key]['Hcal'],g[key]['Heval']
    return load_grams(key)
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sel=json.load(open(RES/'step1_81_selection.json'))['selection']
    bcdname=sel['bcd']; do_exch=bool(sel['exchange'])
    gam,P,loc=BCDCFGS[bcdname]
    # layout decision from mini VariantA records
    s1=[json.loads(l) for l in open(RES/'step1_81.jsonl')]
    def find(key,run):
        for r in s1:
            if r['key']==key and r['run']==run: return r
        return None
    varA_wins=0
    for mk in ['model.layers.16.self_attn.o_proj','model.layers.23.mlp.down_proj','model.layers.35.mlp.down_proj']:
        a=find(mk,'VarA_blk4096_P5'); b=find(mk,'P5_exch0')
        if a and b and a['unpacked']['evl']['sqnr']>b['unpacked']['evl']['sqnr']: varA_wins+=1
    blk4096_od = varA_wins>=2
    print('SELECTED',sel,'blk4096_od',blk4096_od,flush=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    coder=LeaderCoder(17)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    r76={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt76/results/diag76.jsonl')}
    r78={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt78/results/diag78.jsonl')}
    r80={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt80/results/diag80.jsonl')}
    lf=open(RES/'diag81.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'diag81.jsonl')} if (RES/'diag81.jsonl').exists() else set()
    def run_iter0(ctx,su_eff,U,damp,Whf,Hc,He):
        H_it=ctx['H_rot']+damp*hscale(ctx)*ctx['M_rms']
        V,kc,ovf,sec=iter0_initB80(U,H_it,4,ALLOWED)
        Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
        return V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in CORE+SPOT:
            if key in done: print('skip',key,flush=True); continue
            t0=time.time()
            Hc,He=load81(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape; nb=N//8
            blk=4096 if (blk4096_od and (key.endswith('o_proj') or key.endswith('down_proj'))) else 128
            ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=True,dc_mode='off')
            su_eff=(ctx['su']*crms*PROD80*MULT).half().float(); U=ctx['W_rot']/su_eff[:,None]
            damp_star=None; chosen=None; scan=[]
            for damp in DAMPS:
                V,kc,ovf,sec,m=run_iter0(ctx,su_eff,U,damp,Whf,Hc,He)
                scan.append((damp,round(m['evl']['rms'],4),round(float(ovf),3)))
                if damp_star is None and m['evl']['rms']<=0.328:
                    damp_star=damp; chosen=(V,kc,ovf,sec,m)
            if chosen is None:
                damp_star=DAMPS[-1]; V,kc,ovf,sec,m=run_iter0(ctx,su_eff,U,damp_star,Whf,Hc,He); chosen=(V,kc,ovf,sec,m)
            V,kc,ovf,iter0_s,m_i0=chosen
            dc_active=False; dc_info=None; dc_choice=None
            if key in ('model.layers.35.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.23.mlp.down_proj'):
                best_dc=None
                for dcname,dc in [('a08',('a08',4.0)),('a12',('a12',6.0))]:
                    ctxd=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=True,dc_mode=dc)
                    su_dc=(ctxd['su']*crms*PROD80*MULT).half().float(); U_dc=ctxd['W_rot']/su_dc[:,None]
                    Vd,kcd,ovfd,secd,mdc=run_iter0(ctxd,su_dc,U_dc,damp_star,Whf,Hc,He)
                    ok=bool(mdc['cal']['sqnr']>m_i0['cal']['sqnr'] and mdc['evl']['rms']<=0.328)
                    if ok and (best_dc is None or mdc['cal']['sqnr']>best_dc[0]):
                        best_dc=(mdc['cal']['sqnr'],dcname,ctxd,su_dc,U_dc,Vd,kcd,ovfd,secd,mdc)
                    else:
                        del ctxd
                    gc.collect(); torch.cuda.empty_cache()
                if best_dc is not None:
                    dc_active=True; dc_choice=best_dc[1]
                    _cal,_nm,ctx,su_eff,U,V,kc,ovf,iter0_s,m_i0=best_dc
                    dc_info=dict(choice=dc_choice,cal=m_i0['cal']['sqnr'],rms=m_i0['evl']['rms'])
            hs=hscale(ctx)
            V2,kc2,hist,trig,bcd_sec,prof=bcd_v80(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk,4,ALLOWED,gammas=gam,P=P,local_last=loc)
            ex_stats=None
            if do_exch:
                H_reg=ctx['H_rot']+gam[-1]*hs*ctx['M_rms']
                Vpre=V2.clone(); kcpre=kc2.clone()
                V2,kc2,ex_stats=exchange_pass(V2,kc2,U,H_reg,ALLOWED,4)
                if not ex_stats['mono_ok']: V2,kc2=Vpre,kcpre
            su_final=su_eff
            W_unp=decode_U76(V2,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            m_unp=dict(cal=sq_metrics(Whf,W_unp,Hc),evl=sq_metrics(Whf,W_unp,He))
            H_reg=ctx['H_rot']+gam[-1]*hs*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W_rf=decode_U76(V2,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            m_rf=dict(cal=sq_metrics(Whf,W_rf,Hc),evl=sq_metrics(Whf,W_rf,He))
            refit_accept=bool(m_rf['cal']['sqnr']>m_unp['cal']['sqnr'] and m_rf['evl']['rms']<=0.335)
            if refit_accept: su_final=su_new; W_unp=W_rf; m_unp=m_rf
            # exact pack via K17_sub leader coder
            ks_np,rw_np=coder.encode(V2.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
            assert (ks==kc2.cpu().numpy()).all(), f'{key}: shell mismatch vs BCD'
            AL=sub['ALLOWED_GPU'].cpu().numpy()
            kk17=ks.reshape(M,-1,4); s17=kk17.sum(-1)==17
            if s17.any():
                allowed_ok=AL[kk17[s17][:,0],kk17[s17][:,1],kk17[s17][:,2]]
                assert allowed_ok.all(), f'{key}: non-allowed K17 tuples present'
            u=pack4_80(rw.reshape(-1,4),ks.reshape(-1,4),sub)
            rw2,k2=unpack4_80(u,sub['tab'],sub)
            assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all(), f'{key}: pack roundtrip mismatch'
            Vrec_np=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)
            Vrec=torch.from_numpy(Vrec_np).to(DEV)
            biterr=float((Vrec.float()-V2.float()).abs().max())
            assert biterr==0.0, f'{key}: bit error {biterr}'
            W_unp2=decode_U76(Vrec.float(),su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            W_bcd=decode_U76(V2,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],blk).cpu()
            parity=float((W_unp2-W_bcd).abs().max())
            m_unp=dict(cal=sq_metrics(Whf,W_unp2,Hc),evl=sq_metrics(Whf,W_unp2,He))
            gsum=ks.reshape(M,-1,4).sum(-1)
            Wex=P41.dequant(fx,key).T.contiguous().float()
            m_ex=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            torch.save(dict(u64=u,su=su_final.half(),sv=ctx['sv'].half(),
                            Dc=(ctx['Dc'].half() if dc_active else None),seed=42,G=4,blk=blk),str(WORK/f'packed_{tag}.pt'))
            total_bcd=bcd_sec+(ex_stats['sec'] if ex_stats else 0.0)
            rec=dict(key=key,spot=key in SPOT,blk=blk,damp_star=damp_star,damp_scan=scan,dc_active=dc_active,dc_info=dc_info,dc_choice=dc_choice,
                     iter0_s=iter0_s,overflow=round(float(ovf),4),bcd_sec=bcd_sec,exchange_sec=(ex_stats['sec'] if ex_stats else 0.0),total_bcd_sec=round(total_bcd,2),
                     trig=trig,parity=parity,bit_error=biterr,refit_accept=refit_accept,frac_K17=round(float((gsum==17).mean()),4),
                     iter0=m_i0,unpacked=m_unp,exl3=m_ex,
                     exp76_unpacked=(r76[key]['unpacked']['evl'] if key in r76 else None),
                     exp78_unpacked=(r78[key]['unpacked']['evl'] if key in r78 else None),
                     exp80_unpacked=(r80[key]['unpacked']['evl'] if key in r80 else None),
                     exchange_stats=ex_stats,
                     hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist],
                     total_sec=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'UNP evl',m_unp['evl'],'par',parity,'bcd_s',round(total_bcd,2),'dc',dc_active,'blk',blk,'exl3',m_ex['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
            del ctx,V,V2,Vrec,W_unp,W_unp2,W_bcd; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    shapes=[json.loads(l)['shape_engine'] for l in open('../exp_opt72/results/metrics.jsonl')]
    tot_p=sum(a*b for a,b in shapes)
    meta_bytes=coder.stored_bytes()['int8_bytes']+len(sub['allowed'])*12
    def total(dc_on):
        t=meta_bytes
        for a,b in shapes:
            M_,N_=b,a
            t+=(M_*N_//32)*8+2*M_+2*N_+(2*N_ if dc_on else 0)
        return t
    acct=dict(total_params=tot_p,meta_bytes=int(meta_bytes),n_allowed=len(sub['allowed']),
              bytes_dc_off=total(False),bpw_dc_off=total(False)*8/tot_p,
              bytes_dc_all=total(True),bpw_dc_all=total(True)*8/tot_p)
    json.dump(acct,open(RES/'bpw81.json','w'),indent=2)
    print('BPW',acct,flush=True); print('DIAG81 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
