"""exp78 Stage 1: winning config on 10 modules with exact pack->unpack parity verification."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed78 import iter0_cs_ldlq, bcd_v78
from sphere78 import load_lut, dp_tables, pack4, unpack4, pack8_py, unpack8_py
from e8lib77 import E8RankIndex
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt78/work'); RES=Path('../exp_opt78/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODULES=['model.layers.0.self_attn.q_proj','model.layers.0.self_attn.k_proj',
 'model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj',
 'model.layers.2.mlp.gate_proj','model.layers.3.mlp.gate_proj',
 'model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj','model.layers.35.mlp.down_proj']
SCHED={'S1':(0.60,0.30,0.15,0.08),'A':(0.40,0.20,0.10,0.05)}
PROD={4:1.023*0.9906,8:1.0053*0.9906}
DAMPS=[0.02,0.05,0.10,0.25,0.50]
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sel=json.load(open(RES/'step1_78_selection.json'))['selection']
    G=sel['G']; Kmax=16 if G==4 else 32; mult=sel['mult']; gam=SCHED[sel['schedule']]
    print('SELECTED',sel,flush=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    LUTcpu,n2,counts,offsets=load_lut(); tab=dp_tables(counts); LUT=LUTcpu.to(DEV); index=E8RankIndex(LUT)
    k_of_rank=(n2//2)
    r76={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt76/results/diag76.jsonl')}
    lf=open(RES/'diag78.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'diag78.jsonl')} if (RES/'diag78.jsonl').exists() else set()
    def iter0_run(ctx,su_eff,U,damp,Whf,Hc,He):
        H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
        V,kc,ovf,sec=iter0_cs_ldlq(U,H_it,G,Kmax)
        Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
        return V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in MODULES:
            if key in done: print('skip',key,flush=True); continue
            t0=time.time()
            Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape; nb=N//8
            ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
            su_eff=(ctx['su']*crms*PROD[G]*mult).half().float()
            U=ctx['W_rot']/su_eff[:,None]
            damp_star=None; chosen=None; scan=[]
            for damp in DAMPS:
                V,kc,ovf,sec,m=iter0_run(ctx,su_eff,U,damp,Whf,Hc,He)
                scan.append((damp,round(m['evl']['rms'],4),round(ovf,3)))
                if damp_star is None and m['evl']['rms']<=0.325:
                    damp_star=damp; chosen=(V,kc,ovf,sec,m)
            if chosen is None:
                damp_star=DAMPS[-1]; V,kc,ovf,sec,m_i0=iter0_run(ctx,su_eff,U,damp_star,Whf,Hc,He); chosen=(V,kc,ovf,sec,m_i0)
            V,kc,ovf,iter0_s,m_i0=chosen
            dc_active=False; dc_info=None
            if key=='model.layers.35.mlp.down_proj':
                ctx_dc=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode=('a15',8.0))
                su_dc=(ctx_dc['su']*crms*PROD[G]*mult).half().float()
                U_dc=ctx_dc['W_rot']/su_dc[:,None]
                Vd,kcd,ovfd,secd,mdc=iter0_run(ctx_dc,su_dc,U_dc,damp_star,Whf,Hc,He)
                dc_info=dict(cal=mdc['cal']['sqnr'],rms=mdc['evl']['rms'],off_cal=m_i0['cal']['sqnr'])
                if mdc['cal']['sqnr']>m_i0['cal']['sqnr'] and mdc['evl']['rms']<=0.325:
                    dc_active=True; ctx,su_eff,U,V,kc,m_i0,iter0_s=ctx_dc,su_dc,U_dc,Vd,kcd,mdc,secd
                else: del ctx_dc
            V2,kc2,hist,trig,bcd_sec=bcd_v78(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],None,None,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,G,Kmax,gammas=gam,P=4)
            su_final=su_eff
            W_unp=decode_U76(V2,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
            m_unp=dict(cal=sq_metrics(Whf,W_unp,Hc),evl=sq_metrics(Whf,W_unp,He))
            H_reg=ctx['H_rot']+gam[-1]*ctx['dmean']*ctx['M_rms']
            num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
            su_new=(num/den).half().float()
            W_rf=decode_U76(V2,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
            m_rf=dict(cal=sq_metrics(Whf,W_rf,Hc),evl=sq_metrics(Whf,W_rf,He))
            refit_accept=bool(m_rf['cal']['sqnr']>m_unp['cal']['sqnr'] and m_rf['evl']['rms']<=0.335)
            if refit_accept: su_final=su_new; W_unp=W_rf; m_unp=m_rf
            # --- exact pack -> unpack parity ---
            Vblk=V2.reshape(-1,8)
            ranks,found=index.lookup(Vblk)
            assert found.all(), f'{key}: {(~found).sum()} blocks outside LUT'
            ranks=ranks.reshape(M,nb); ks=k_of_rank[ranks]
            assert (ks==kc2.cpu().numpy()).all(), f'{key}: k mismatch vs solver'
            ranks_w=ranks-offsets[ks]
            if G==4:
                u=pack4(ranks_w.reshape(-1,4),ks.reshape(-1,4),tab,offsets)
                rw2,k2=unpack4(u,tab,offsets)
                assert (rw2==ranks_w.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all()
                packed=dict(u64=u)
                Vrec=LUT[torch.from_numpy((offsets[k2]+rw2).reshape(M,nb)).to(DEV).long()].reshape(M,N).reshape(M,N)
            else:
                hi,lo=pack8_py(ranks_w.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab)
                rw2,k2=unpack8_py(hi,lo,tab)
                assert (rw2==ranks_w.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all()
                packed=dict(hi=hi,lo=lo)
                Vrec=LUT[torch.from_numpy((offsets[k2]+rw2).reshape(M,nb)).to(DEV).long()].reshape(M,N).reshape(M,N)
            biterr=float((Vrec.float()-V2.float()).abs().max())
            assert biterr==0.0, f'{key}: lattice bit error {biterr}'
            W_unp2=decode_U76(Vrec.float(),su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
            W_bcd=decode_U76(V2,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
            parity=float((W_unp2-W_bcd).abs().max())
            m_unp=dict(cal=sq_metrics(Whf,W_unp2,Hc),evl=sq_metrics(Whf,W_unp2,He))
            Wex=P41.dequant(fx,key).T.contiguous().float()
            m_ex=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            torch.save(dict(packed=packed,su=su_final.half(),sv=ctx['sv'].half(),
                            Dc=(ctx['Dc'].half() if dc_active else None),seed=42,G=G),str(WORK/f'packed_{tag}.pt'))
            rec=dict(key=key,damp_star=damp_star,damp_scan=scan,dc_active=dc_active,dc_info=dc_info,
                     iter0_s=iter0_s,overflow=round(float(ovf),4),bcd_sec=bcd_sec,trig=trig,parity=parity,bit_error=biterr,
                     refit_accept=refit_accept,iter0=m_i0,unpacked=m_unp,exl3=m_ex,
                     exp76_unpacked_evl=r76[key]['unpacked']['evl'],
                     hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist],
                     total_sec=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'UNP evl',m_unp['evl'],'par',parity,'bcd_s',bcd_sec,'dc',dc_active,'exl3',m_ex['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
            del ctx,V,V2,Vrec,W_unp,W_unp2,W_bcd; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    shapes=[json.loads(l)['shape_engine'] for l in open('../exp_opt72/results/metrics.jsonl')]
    tot_p=sum(a*b for a,b in shapes)
    def total(dc_on):
        t=522001*8
        for a,b in shapes:
            M_,N_=b,a
            t+=(M_*N_//32)*8+2*M_+2*N_+(2*N_ if dc_on else 0)
        return t
    acct=dict(total_params=tot_p,bytes_dc_off=total(False),bpw_dc_off=total(False)*8/tot_p,
              bytes_dc_all=total(True),bpw_dc_all=total(True)*8/tot_p)
    json.dump(acct,open(RES/'bpw78.json','w'),indent=2)
    print('BPW',acct,flush=True); print('DIAG78 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
