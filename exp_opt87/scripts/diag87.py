"""exp87 Part C: 8 gate/up modules G0-G6 bake-off (strict pack->unpack per config)."""
import sys,os,json,math,time,gc,torch,argparse
sys.path[:0]=['../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from sphere80 import build_k17sub, pack4_80, unpack4_80
import profile_exl3 as P41
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt87/work'); RES=Path('../exp_opt87/results')
V83=Path('../exp_opt83/work/model_v83')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
PROD={4:0.9984*0.9906,8:0.9951*0.9906}
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
MODS=[(1,'up'),(3,'up'),(12,'gate'),(16,'gate'),(16,'up'),(28,'gate'),(28,'up'),(34,'up')]
KEYS=[f'model.layers.{L}.mlp.{p}_proj' for L,p in MODS]
REGS={'R0':(0.328,0.335,(0.45,0.20,0.08,0.03),1.04),'R1G6':(0.308,0.315,(1.00,0.50,0.25,0.15),1.00)}
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bal_H(Hc,p):
    if p>=0.999: return Hc.float().clone()
    Hg=Hc.float().to(DEV)
    vals,vecs=torch.linalg.eigh(Hg); lam=vals.clamp_min(0); lp=lam**p
    scale=float(lam.sum()/lp.sum().clamp_min(1e-30))
    Hb=(vecs*(lp*scale)[None,:])@vecs.T
    return ((Hb+Hb.T)/2).cpu()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',required=True,choices=['G0','G1G4','G5G6'])
    args=ap.parse_args()
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    calmlp=torch.load(str(WORK/'grams87_cal256_mlp.pt'),weights_only=False)
    geval=torch.load(str(WORK/'grams87_eval.pt'),weights_only=False)
    tops={}; exl={}
    lf=open(RES/'proto87.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'proto87.jsonl')} if (RES/'proto87.jsonl').exists() else set()
    def mlpkey(key):  # gate gram key for same layer
        return key.split('.mlp.')[0]+'.mlp.gate_proj'
    def get_tops(key):
        if key in tops: return tops[key]
        Hg=geval[mlpkey(key)].to(DEV); vals,vecs=torch.linalg.eigh(Hg)
        tops[key]=(vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous())
        del Hg; gc.collect(); torch.cuda.empty_cache()
        return tops[key]
    def metrics(Whf,W,key,fx):
        He=geval[mlpkey(key)]; Hg=He.to(DEV); tv=get_tops(key)
        def sqb(W_):
            Wg=W_.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
            def J(E_,bulk=False):
                Jf=float(((E_@Hg)*E_).sum())
                if not bulk: return Jf
                proj=E_@tv[1][:,:8]; return Jf-float(((proj**2)*tv[0][:8][None,:]).sum())
            Jr=J(Wf); Jrb=J(Wf,True)
            return (-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)), -10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30)))
        sw,sbw=sqb(W)
        if key not in exl:
            Wx=P41.dequant(fx,key).T.contiguous().float(); se,sbe=sqb(Wx)
            exl[key]=(round(se,3),round(sbe,3),round(float(((Wx-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4))
            del Wx
        se,sbe,re=exl[key]
        Wc=W.cpu().float()
        rms=round(float(((Wc-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4)
        return dict(welq_evl=round(sw,3),welq_bulk=round(sbw,3),exl3_evl=se,exl3_bulk=sbe,exl3_rms=re,
                    delta_evl=round(sw-se,3),delta_bulk=round(sbw-sbe,3),rms=rms,maxd=round(float((Wc-Whf).abs().max()),4))
    with safe_open(str(EXL3),framework='pt') as fx:
        if args.phase=='G0':
            for key in KEYS:
                if (key,'G0') in done: continue
                Whf=get_w(SRC,key).float(); W=get_w(V83,key).float()
                m=metrics(Whf,W,key,fx)
                rec=dict(key=key,run='G0',proto='G0',G=4,blk_in=128,blk_out=128,p=1.0,reg='R0',cal='cal128(exp83 v83 weights)',**m,
                         iter0_s=None,overflow=None,damp_star=None,bcd_sec=0.0,bit_error=0.0,parity=0.0,bpw_module=None,source='model_v83_packed_exp83')
                lf.write(json.dumps(rec)+'\n'); lf.flush(); print(key,'G0 done %.0fs'%(time.time()-t00),flush=True)
                del Whf,W; gc.collect(); torch.cuda.empty_cache()
            lf.close(); print('G0 DONE %.0fs'%(time.time()-t00),flush=True); return
        C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
        coder17=LeaderCoder(17); coder32=LeaderCoder(32)
        counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
        def run_cfg(key,Hc,bi,bo,G,p,regname):
            cap,rlim,gam,mult=REGS[regname]
            Kmax=32 if G==8 else 17; ALg=ALLOWED if G==4 else None; prod=PROD[G]
            Whf=get_w(SRC,key).float(); M,N=Whf.shape
            ctx=build_ctx85(Whf,Hc,Cf,blk=bi,sinkhorn=True,dc_mode='off',blk_out=bo)
            hs=hscale(ctx)
            su_eff=(ctx['su']*crms*prod*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
            damp_star=None; chosen=None
            for damp in DAMPS:
                H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
                V,kc,ovf,esec=iter0_initB84(U,H_it,G,Kmax,ALg)
                Wd=decode_U85(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).cpu()
                r_=float(((Wd-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
                if damp_star is None and r_<=cap:
                    damp_star=damp; chosen=(V,kc,ovf,esec); break
            if chosen is None:
                damp_star=DAMPS[-1]
                H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
                V,kc,ovf,esec=iter0_initB84(U,H_it,G,Kmax,ALg); chosen=(V,kc,ovf,esec)
            V,kc,ovf,esec=chosen
            V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,bi,G,ALg,Kmax=Kmax,gammas=gam,P=4,local_last=True,rms_limit=rlim,proactive=True,blk_out=bo)
            # strict pack->unpack verify
            if G==4:
                ks_np,rw_np=coder17.encode(V2.reshape(-1,8).cpu().numpy())
                ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
                assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
                u=pack4_80(rw.reshape(-1,4),ks.reshape(-1,4),sub)
                rw2,k2=unpack4_80(u,sub['tab'],sub)
                assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all(), f'{key} roundtrip mismatch'
                Vrec=torch.from_numpy(coder17.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
                nbytes=int(u.nbytes+su_eff.numel()*2+ctx['sv'].numel()*2)
            else:
                ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
                ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
                assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
                hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
                rw2,k2=unpack8_79(hi,lo,tab32)
                assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key} roundtrip mismatch'
                Vrec=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
                nbytes=int(hi.nbytes+lo.nbytes+su_eff.numel()*2+ctx['sv'].numel()*2)
            biterr=float((Vrec.float()-V2.float()).abs().max()); assert biterr==0.0,(key,biterr)
            W_unp=decode_U85(Vrec.float(),su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo).to(torch.bfloat16)
            W_bcd=decode_U85(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],bi,bo)
            parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
            m=metrics(Whf,W_unp.float(),key,fx)
            rec=dict(**m,iter0_s=esec,overflow=round(float(ovf),3),damp_star=damp_star,bcd_sec=bsec,
                     trig={k:int(v) for k,v in trig.items()},bit_error=biterr,parity=parity,bpw_module=nbytes*8/(M*N),
                     mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback')))
            del ctx,V,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
            return rec
        def log(rec):
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'].split('.')[2],rec['key'].split('.')[-1],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
        if args.phase=='G1G4':
            CFGS=[('G1',4,4096,128,1.0,'R0'),('G2',8,4096,128,1.0,'R0'),('G3',8,4096,128,0.85,'R0'),('G4',8,4096,128,0.75,'R0')]
            for key in KEYS:
                Hraw=calmlp[mlpkey(key)]
                for (run,G,bi,bo,p,reg) in CFGS:
                    if (key,run) in done: continue
                    r=run_cfg(key,bal_H(Hraw,p),bi,bo,G,p,reg)
                    log(dict(key=key,run=run,proto='G1G4',G=G,blk_in=bi,blk_out=bo,p=p,reg=reg,cal='cal256',**r))
            lf.close(); print('G1G4 DONE %.0fs'%(time.time()-t00),flush=True); return
        # G5G6: selection from existing rows
        rows=[json.loads(l) for l in open(RES/'proto87.jsonl')]
        seen=set(); pr=[]
        for r in rows:
            kk=(r['key'],r['run'])
            if kk in seen: continue
            seen.add(kk); pr.append(r)
        def summ(run,f):
            rs=[x for x in pr if x['run']==run]
            return sum(x[f] for x in rs)/max(len(rs),1) if rs else -9e9
        g2={r['key']:r['delta_evl'] for r in pr if r['run']=='G2'}
        early=[k for k in KEYS if k.startswith('model.layers.1.') or k.startswith('model.layers.3.')]
        cand={}
        for run in ['G2','G3','G4']:
            rs=[x for x in pr if x['run']==run]
            ok=all(next(x['delta_evl'] for x in rs if x['key']==k)>=g2.get(k,-9e9)-1e-9 for k in early) if rs and g2 else False
            cand[run]=(summ(run,'delta_bulk'),ok)
        elig=[r for r,v in cand.items() if v[1]] or list(cand.keys())
        bestp_run=max(elig,key=lambda r:cand[r][0]); best_p={'G2':1.0,'G3':0.85,'G4':0.75}[bestp_run]
        allruns=['G1','G2','G3','G4']
        best_sp_run=max(allruns,key=lambda r:summ(r,'delta_bulk'))
        best_sp={'G1':(4,1.0),'G2':(8,1.0),'G3':(8,0.85),'G4':(8,0.75)}[best_sp_run]
        sel=dict(bestp_run=bestp_run,best_p=best_p,best_sp_run=best_sp_run,best_sp=best_sp,cand={k:[round(v[0],3),v[1]] for k,v in cand.items()})
        json.dump(sel,open(RES/'step1_87_selection.json','w'),indent=2)
        print('SELECTION',sel,flush=True)
        for key in KEYS:
            Hraw=calmlp[mlpkey(key)]
            if (key,'G5') not in done:
                r=run_cfg(key,bal_H(Hraw,best_p),4096,0,8,best_p,'R0')
                log(dict(key=key,run='G5',proto='G5G6',G=8,blk_in=4096,blk_out=0,p=best_p,reg='R0',cal='cal256',**r))
            if (key,'G6') not in done:
                Gs,ps=best_sp
                r=run_cfg(key,bal_H(Hraw,ps),4096,128,Gs,ps,'R1G6')
                log(dict(key=key,run='G6',proto='G5G6',G=Gs,blk_in=4096,blk_out=128,p=ps,reg='R1G6',cal='cal256',**r))
        lf.close(); print('G5G6 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
