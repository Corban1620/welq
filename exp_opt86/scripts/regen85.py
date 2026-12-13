"""exp86 Part A1: regenerate exp85 Sphere8 v-patch (packed), band metrics, band WT2 evals."""
import sys,os,json,math,time,gc,torch,shutil,subprocess
sys.path[:0]=['../exp_opt86/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed75 import signs
from packed84 import iter0_initB84
from packed85b import bcd_v85
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt86/work'); RES=Path('../exp_opt86/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); V83=Path('../exp_opt83/work/model_v83')
PROD8=0.9951*0.9906; DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def bal_H(Hc,p=0.75):
    Hg=Hc.float().to(DEV)
    vals,vecs=torch.linalg.eigh(Hg); lam=vals.clamp_min(0); lp=lam**p
    scale=float(lam.sum()/lp.sum().clamp_min(1e-30))
    Hb=(vecs*(lp*scale)[None,:])@vecs.T
    return ((Hb+Hb.T)/2).cpu()
def bulk_of(Whf,W,He,top):
    Hg=He.to(DEV); E=(W-Whf).to(DEV)
    def J(E_,bulk=False):
        Jf=float(((E_@Hg)*E_).sum())
        if not bulk: return Jf
        proj=E_@top[1][:,:8]; return Jf-float(((proj**2)*top[0][:8][None,:]).sum())
    Jr=J(Whf.to(DEV)); Jrb=J(Whf.to(DEV),True)
    sf=-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)); sb=-10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30))
    return sf,sb
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cal256=torch.load(str(Path('../exp_opt85/work/grams85_cal256_allv.pt')),weights_only=False)
    geval=torch.load(str(WORK/'grams85_eval_v.pt'),weights_only=False) if (WORK/'grams85_eval_v.pt').exists() else torch.load('../exp_opt85/work/grams85_eval_v.pt',weights_only=False)
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    lf=open(RES/'regen85.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'regen85.jsonl')} if (RES/'regen85.jsonl').exists() else set()
    packed_dir=WORK/'vpatch85'; packed_dir.mkdir(exist_ok=True)
    with safe_open(str(EXL3),framework='pt') as fx:
        for L in range(36):
            key=f'model.layers.{L}.self_attn.v_proj'
            if key in done: continue
            Whf=get_w(SRC,key).float(); M,N=Whf.shape
            Hbal=bal_H(cal256[key],0.75)
            ctx=build_ctx85(Whf,Hbal,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
            hs=hscale(ctx)
            su_eff=(ctx['su']*crms*PROD8*1.04).half().float(); U=ctx['W_rot']/su_eff[:,None]
            damp_star=None; chosen=None
            for damp in DAMPS:
                H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
                V,kc,ovf,sec=iter0_initB84(U,H_it,8,32,None)
                Wd=decode_U85(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],4096,128).cpu()
                r_=float(((Wd-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt())
                if damp_star is None and r_<=0.328: damp_star=damp; chosen=(V,kc); break
            if chosen is None:
                damp_star=DAMPS[-1]
                H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
                V,kc,ovf,sec=iter0_initB84(U,H_it,8,32,None); chosen=(V,kc)
            V,kc=chosen
            V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,4096,8,None,Kmax=32,gammas=(0.50,0.25,0.12,0.06,0.03),P=5,local_last=True,rms_limit=0.335,proactive=True,blk_out=128)
            # NOTE: exp85 PartC used P4a gammas [0.45,0.20,0.08,0.03] P4 — rerun below with P4a to match exp85 exactly
            V2,kc2,hist,trig,bsec,prof=bcd_v85(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,4096,8,None,Kmax=32,gammas=(0.45,0.20,0.08,0.03),P=4,local_last=True,rms_limit=0.335,proactive=True,blk_out=128)
            # pack verify
            ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
            ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
            assert (ks==kc2.cpu().numpy()).all(), f'{key} shell mismatch'
            hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
            rw2,k2=unpack8_79(hi,lo,tab32)
            assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key} roundtrip mismatch'
            Vrec=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            biterr=float((Vrec.float()-V2.float()).abs().max()); assert biterr==0.0,(key,biterr)
            W_unp=decode_U85(Vrec.float(),su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
            torch.save(dict(hi=torch.from_numpy(hi),lo=torch.from_numpy(lo),su=su_eff.half(),sv=ctx['sv'].half(),Dc=None,blk=4096,blk_out=128),str(packed_dir/f'L{L}_v.pt'))
            # metrics vs EXL3 on Heval
            He=geval[key]; Hg=He.to(DEV); vals,vecs=torch.linalg.eigh(Hg); top=(vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous())
            Wx=P41.dequant(fx,key).T.contiguous().float()
            sfw,sbw=bulk_of(Whf,W_unp.float().cpu(),He,top); sfe,sbe=bulk_of(Whf,Wx,He,top)
            rec=dict(key=key,layer=L,damp_star=damp_star,welq_evl=round(sfw,3),exl3_evl=round(sfe,3),delta_evl=round(sfw-sfe,3),
                     welq_bulk=round(sbw,3),exl3_bulk=round(sbe,3),delta_bulk=round(sbw-sbe,3),
                     welq_rms=round(float(((W_unp.float().cpu()-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),bit_error=biterr,bcd_sec=bsec)
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            if L%6==0: print('regen L',L,'%.0fs'%(time.time()-t00),flush=True)
            del ctx,V,V2,Vrec,W_unp,Wx,Hg,vals,vecs; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    # band WT2 evals: patch subsets into hardlink copies
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    lf2=open(RES/'regen85_bands.jsonl','a')
    doneb={json.loads(l)['run'] for l in open(RES/'regen85_bands.jsonl')} if (RES/'regen85_bands.jsonl').exists() else set()
    SCRATCH=WORK/'patch_tmp'
    for bname,layers in [('L0_11',range(0,12)),('L12_23',range(12,24)),('L24_35',range(24,36))]:
        run=f'band_{bname}'
        if run in doneb: continue
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(V83,SCRATCH,copy_function=os.link)
        wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
        by={}
        for L in layers:
            key=f'model.layers.{L}.self_attn.v_proj'
            by.setdefault(wm[key+'.weight'],[]).append(key)
        coder32b=coder32
        for shard,ks_ in by.items():
            sp=SCRATCH/shard
            with safe_open(str(sp),framework='pt') as sf: data={k:sf.get_tensor(k) for k in sf.keys()}
            for key in ks_:
                L=int(key.split('.')[2]); d=torch.load(str(packed_dir/f'L{L}_v.pt'),weights_only=False)
                hi=d['hi'].numpy(); lo=d['lo'].numpy()
                rw2,k2=unpack8_79(hi,lo,tab32)
                Vrec=coder32b.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(1024,4096)
                W=decode_U85(torch.from_numpy(Vrec).to(DEV),d['su'].float().to(DEV),d['sv'].float().to(DEV),torch.ones(4096,device=DEV),signs(4096),signs(1024),4096,128).to(torch.bfloat16).cpu()
                data[key+'.weight']=W
            tmp=str(sp)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,sp)
            del data; gc.collect()
        outj=RES/f'band_{bname}.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        if r.returncode!=0: print('EVAL FAIL',bname,r.stderr[-400:],flush=True); continue
        d=json.load(open(outj))
        lf2.write(json.dumps(dict(run=run,student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats']))+'\n'); lf2.flush()
        print(run,round(d['wt2_student_ppl'],3),round(d['wt2_kld_nats'],4),flush=True)
    lf2.close(); print('REGEN85 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
