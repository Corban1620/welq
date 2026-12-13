"""exp79 Step 3: winning config on 10 modules; exact pack->unpack parity (leader coder + Sphere4)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed79 import iter0_initA, iter0_initB, bcd_v79, q_e8_fast
from sphere79 import LeaderCoder, dp_tables79, pack4_79, unpack4_79, sigma3, _po_qo
from e8lib77 import q_e8
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt79/work'); RES=Path('../exp_opt79/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODULES=['model.layers.0.self_attn.q_proj','model.layers.0.self_attn.k_proj',
 'model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj',
 'model.layers.2.mlp.gate_proj','model.layers.3.mlp.gate_proj',
 'model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj','model.layers.35.mlp.down_proj']
PROD4=0.9944*0.9906
DAMPS=[0.02,0.05,0.10,0.25,0.50]
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sel=json.load(open(RES/'step1_79_selection.json'))['selection']
    init=sel['init']; mult=sel['mult']
    gam,P,loc=((0.50,0.20,0.08),3,False) if sel['bcd']=='P3' else ((0.60,0.30,0.15,0.08),4,True)
    print('SELECTED',sel,flush=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    coder=LeaderCoder(17)
    counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
    tab=dp_tables79(counts); po,qo=_po_qo(tab); C2=tab['C2']; cum4=tab['cum4']
    r76={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt76/results/diag76.jsonl')}
    r78={json.loads(l)['key']:json.loads(l) for l in open('../exp_opt78/results/diag78.jsonl')}
    lf=open(RES/'diag79.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'diag79.jsonl')} if (RES/'diag79.jsonl').exists() else set()
    def run_iter0(ctx,su_eff,U,damp,Whf,Hc,He):
        H_it=ctx['H_rot']+damp*ctx['dmean']*ctx['M_rms']
        if init=='A1': V,kc,ovf,sec=iter0_initA(U,H_it,4,17,1)
        elif init=='A2': V,kc,ovf,sec=iter0_initA(U,H_it,4,17,2)
        else: V,kc,ovf,sec=iter0_initB(U,H_it,4,16)
        Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
        return V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in MODULES:
            if key in done: print('skip',key,flush=True); continue
            t0=time.time()
            Hc,He=load_grams(key); Whf=get_w(SRC,key).float(); M,N=Whf.shape; nb=N//8
            ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
            su_eff=(ctx['su']*crms*PROD4*mult).half().float()
            U=ctx['W_rot']/su_eff[:,None]
            damp_star=None; chosen=None; scan=[]
            for damp in DAMPS:
                V,kc,ovf,sec,m=run_iter0(ctx,su_eff,U,damp,Whf,Hc,He)
                scan.append((damp,round(m['evl']['rms'],4),round(float(ovf),3)))
                if damp_star is None and m['evl']['rms']<=0.325:
                    damp_star=damp; chosen=(V,kc,ovf,sec,m)
            if chosen is None:
                damp_star=DAMPS[-1]; V,kc,ovf,sec,m=run_iter0(ctx,su_eff,U,damp_star,Whf,Hc,He); chosen=(V,kc,ovf,sec,m)
            V,kc,ovf,iter0_s,m_i0=chosen
            dc_active=False; dc_info=None
            if key=='model.layers.35.mlp.down_proj':
                ctx_dc=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode=('a15',8.0))
                su_dc=(ctx_dc['su']*crms*PROD4*mult).half().float(); U_dc=ctx_dc['W_rot']/su_dc[:,None]
                Vd,kcd,ovfd,secd,mdc=run_iter0(ctx_dc,su_dc,U_dc,damp_star,Whf,Hc,He)
                dc_info=dict(cal=mdc['cal']['sqnr'],rms=mdc['evl']['rms'],off_cal=m_i0['cal']['sqnr'])
                if mdc['cal']['sqnr']>m_i0['cal']['sqnr'] and mdc['evl']['rms']<=0.325:
                    dc_active=True; ctx,su_eff,U,V,kc,m_i0,iter0_s=ctx_dc,su_dc,U_dc,Vd,kcd,mdc,secd
                else: del ctx_dc
            V2,kc2,hist,trig,bcd_sec=bcd_v79(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],ctx['dmean'],V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,128,4,16,gammas=gam,P=P,local_last=loc)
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
            # ---- exact pack with K17 capacity repair (candidate search) ----
            Vp=V2.clone()
            ks_np,rw_np=coder.encode(Vp.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
            Ksum=ks.reshape(M,-1,4).sum(-1)
            def exact_rank(kk,rr):
                s01=int(kk[0]+kk[1]); s23=int(kk[2]+kk[3]); K=int(kk.sum())
                if K>17: return 1<<64
                i01=int(po[kk[0],s01])+int(rr[0])*int(tab['C1'][kk[1]])+int(rr[1])
                i23=int(po[kk[2],s23])+int(rr[2])*int(tab['C1'][kk[3]])+int(rr[3])
                return cum4[K]+int(qo[s01,K])+i01*int(C2[s23])+i23
            idx17=np.argwhere(Ksum==17)
            over=[(int(mi),int(gi)) for (mi,gi) in idx17 if exact_rank(ks[mi,gi*4:(gi+1)*4],rw[mi,gi*4:(gi+1)*4])>=(1<<64)]
            repaired_frac=len(over)/(M*(nb//4))
            if over:
                alphas=[0.99,0.97,0.94,0.90,0.85,0.80,0.70]
                O=len(over)
                rows=np.array([o[0] for o in over]); cols0=np.array([o[1]*32 for o in over])
                Vb=torch.stack([Vp[int(mi),int(gi)*32:int(gi)*32+32] for mi,gi in over]).reshape(O,4,8)
                candV=torch.stack([q_e8_fast(Vb*a) for a in alphas])  # [A,O,4,8]
                cand_k=[]; cand_r=[]
                for ai in range(len(alphas)):
                    kk_c,rr_c=coder.encode(candV[ai].reshape(-1,8).cpu().numpy())
                    cand_k.append(kk_c.reshape(O,4)); cand_r.append(rr_c.reshape(O,4))
                cand_k=np.stack(cand_k); cand_r=np.stack(cand_r)
                Hbb_all=torch.stack([H_reg[(gi*4+b)*8:(gi*4+b+1)*8,(gi*4+b)*8:(gi*4+b+1)*8] for (mi,gi) in over for b in range(4)]).reshape(O,4,8,8)
                diff=(candV-Vb.unsqueeze(0))
                _A=diff.shape[0]
                _df=diff.permute(1,2,0,3).reshape(-1,8)
                _Hb=Hbb_all.reshape(-1,8,8).repeat_interleave(_A,dim=0)
                dist=((_df*torch.bmm(_df.unsqueeze(1),_Hb).squeeze(1)).sum(1)).reshape(O,4,_A).permute(2,0,1)
                dist_np=dist.cpu().numpy()
                Vp_blocks=Vp.reshape(-1,8).clone()
                chosen=[]
                for oi,(mi,gi) in enumerate(over):
                    kk0=ks[mi,gi*4:(gi+1)*4].copy(); rr0=rw[mi,gi*4:(gi+1)*4].copy()
                    best=None
                    for b in range(4):
                        for ai in range(len(alphas)):
                            kk1=kk0.copy(); rr1=rr0.copy()
                            kk1[b]=cand_k[ai,oi,b]; rr1[b]=cand_r[ai,oi,b]
                            if exact_rank(kk1,rr1)<(1<<64):
                                d=float(dist_np[ai,oi,b])
                                if best is None or d<best[0]: best=(d,ai,b)
                    if best is None:
                        # fallback: alpha=0.70 all blocks (last alpha)
                        for b in range(4):
                            Vp_blocks[(mi*(nb//4)+gi)*4+b]=candV[len(alphas)-1,oi,b]
                    else:
                        _d,ai,b=best
                        Vp_blocks[(mi*(nb//4)+gi)*4+b]=candV[ai,oi,b]
                Vp=Vp_blocks.reshape(M,N)
            ks_np,rw_np=coder.encode(Vp.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
            u=pack4_79(rw.reshape(-1,4),ks.reshape(-1,4),tab)
            rw2,k2=unpack4_79(u,tab)
            assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all(), f'{key}: pack4 roundtrip mismatch'
            Vrec_np=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)
            Vrec=torch.from_numpy(Vrec_np).to(DEV)
            biterr=float((Vrec.float()-Vp.float()).abs().max())
            assert biterr==0.0, f'{key}: bit error {biterr}'
            W_unp2=decode_U76(Vrec.float(),su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],128).cpu()
            W_bcd=decode_U76(Vp,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],128).cpu()
            parity=float((W_unp2-W_bcd).abs().max())
            m_unp=dict(cal=sq_metrics(Whf,W_unp2,Hc),evl=sq_metrics(Whf,W_unp2,He))
            Wex=P41.dequant(fx,key).T.contiguous().float()
            m_ex=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            torch.save(dict(u64=u,su=su_final.half(),sv=ctx['sv'].half(),
                            Dc=(ctx['Dc'].half() if dc_active else None),seed=42,G=4),str(WORK/f'packed_{tag}.pt'))
            rec=dict(key=key,damp_star=damp_star,damp_scan=scan,dc_active=dc_active,dc_info=dc_info,
                     iter0_s=iter0_s,overflow=round(float(ovf),4),bcd_sec=bcd_sec,trig=trig,parity=parity,bit_error=biterr,
                     repaired_frac=round(float(repaired_frac),4),refit_accept=refit_accept,
                     iter0=m_i0,unpacked=m_unp,exl3=m_ex,
                     exp76_unpacked=r76[key]['unpacked']['evl'],exp78_unpacked=r78[key]['unpacked']['evl'],
                     hist=[dict(ps=h.get('pass_'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist],
                     total_sec=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'UNP evl',m_unp['evl'],'par',parity,'bcd_s',bcd_sec,'dc',dc_active,'exl3',m_ex['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
            del ctx,V,V2,Vp,Vrec,W_unp,W_unp2,W_bcd; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    shapes=[json.loads(l)['shape_engine'] for l in open('../exp_opt72/results/metrics.jsonl')]
    tot_p=sum(a*b for a,b in shapes)
    meta=coder.stored_bytes()['int8_bytes']
    def total(dc_on):
        t=meta
        for a,b in shapes:
            M_,N_=b,a
            t+=(M_*N_//32)*8+2*M_+2*N_+(2*N_ if dc_on else 0)
        return t
    acct=dict(total_params=tot_p,leader_meta_bytes=meta,
              bytes_dc_off=total(False),bpw_dc_off=total(False)*8/tot_p,
              bytes_dc_all=total(True),bpw_dc_all=total(True)*8/tot_p)
    json.dump(acct,open(RES/'bpw79.json','w'),indent=2)
    print('BPW',acct,flush=True); print('DIAG79 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
