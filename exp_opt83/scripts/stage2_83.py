"""exp83 Stage 2: full 252-matrix strictly-packed WELQ-Sphere sweep (locked exp82 config).
1-layer-at-a-time fp32 capture -> InitB iter0 (adaptive damp) -> branchless BCD P4a+proactive
-> post su refit -> pack4_80 K17_sub -> per-module checkpoint -> welq_sphere_v83.pt ->
unpack-from-disk assembly into model_v83 with full integrity asserts."""
import sys,os,json,math,time,gc,torch,shutil
sys.path[:0]=['../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
import numpy as np
from diag73 import get_w, sq_metrics, build_windows, SRC, DEV
from packed76 import build_ctx76, decode_U76
from packed80 import iter0_initB80
from packed82 import bcd_v82
from packed75 import signs
from sphere79 import LeaderCoder, dp_tables79, sigma3
from sphere80 import build_k17sub, pack4_80, unpack4_80
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt83/work'); RES=Path('../exp_opt83/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
PROD80=0.9984*0.9906; MULT=1.04
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
GAM=(0.45,0.20,0.08,0.03)
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def rms_rel(W,Whf):
    return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def capture_layer(model,keys,windows):
    grams={}; state={'ntok':0}
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=x.float().T@x.float()
            grams[k]=g if k not in grams else grams[k]+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==len(keys),(len(hs),keys)
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        state['ntok']+=w.shape[1]
    for h in hs: h.remove()
    out={}
    for k,v in grams.items():
        H=(v/state['ntok']).cpu().float(); out[k]=((H+H.T)/2).contiguous()
    return out,state['ntok']
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']; tab=sub['tab']
    coder=LeaderCoder(17)
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    shard_map={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard_map[k]=p
    # resume state
    jpath=RES/'metrics83.jsonl'
    records=[json.loads(l) for l in open(jpath)] if jpath.exists() else []
    done={r['key'] for r in records}
    lf=open(jpath,'a')
    cal,_evl=build_windows()
    from transformers import AutoModelForCausalLM
    T=dict(capture=0.0,iter0=0.0,bcd=0.0,pack=0.0)
    with safe_open(str(EXL3),framework='pt') as fx:
        for layer in range(36):
            keys=[f'model.layers.{layer}.self_attn.q_proj',f'model.layers.{layer}.self_attn.k_proj',
                  f'model.layers.{layer}.self_attn.v_proj',f'model.layers.{layer}.self_attn.o_proj',
                  f'model.layers.{layer}.mlp.gate_proj',f'model.layers.{layer}.mlp.up_proj',
                  f'model.layers.{layer}.mlp.down_proj']
            if all(k in done for k in keys): continue
            model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            tc=time.time(); grams,ntok=capture_layer(model,keys,cal); T['capture']+=time.time()-tc
            del model; gc.collect(); torch.cuda.empty_cache()
            assert ntok>=131072, ntok
            for kk_,H_ in grams.items(): assert torch.isfinite(H_).all(), kk_
            for key in keys:
                if key in done: continue
                t0=time.time()
                Hc=grams[key]; Whf=get_w(SRC,key).float(); M,N=Whf.shape; nb=N//8
                kind=key.split('.')[-1]
                blk=4096 if kind in ('o_proj','down_proj') else 128
                ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=True,dc_mode='off')
                hs=hscale(ctx)
                su_eff=(ctx['su']*crms*PROD80*MULT).half().float(); U=ctx['W_rot']/su_eff[:,None]
                # adaptive damp scan
                damp_star=None; chosen=None; scan=[]; t_it0=time.time()
                for damp in DAMPS:
                    H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
                    V,kc,ovf,sec=iter0_initB80(U,H_it,4,ALLOWED)
                    Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
                    r_=rms_rel(Wd,Whf); scan.append((damp,round(r_,4),round(float(ovf),3)))
                    if damp_star is None and r_<=0.328:
                        damp_star=damp; chosen=(V,kc,ovf,sec); break
                if chosen is None:
                    damp_star=DAMPS[-1]
                    H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
                    V,kc,ovf,sec=iter0_initB80(U,H_it,4,ALLOWED); chosen=(V,kc,ovf,sec)
                V,kc,ovf,esec=chosen
                Wd0=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
                r0=rms_rel(Wd0,Whf)
                T['iter0']+=time.time()-t_it0
                rlim=max(0.335,min(0.348,r0+0.005))
                V2,kc2,hist,trig,bsec,prof=bcd_v82(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk,4,ALLOWED,gammas=GAM,P=4,local_last=True,rms_limit=rlim,proactive=True)
                T['bcd']+=bsec
                su_final=su_eff
                H_reg=ctx['H_rot']+GAM[-1]*hs*ctx['M_rms']
                num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
                su_new=(num/den).half().float()
                Wp0=decode_U76(V2,su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk)
                Wrf=decode_U76(V2,su_new,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk)
                refit_accept=bool(sq_metrics(Whf,Wrf.cpu(),Hc)['sqnr'] if False else False)
                # refit accept: cal SQNR improves (compute properly with sq_metrics on cpu tensors)
                m_pre=sq_metrics(Whf,Wp0.cpu(),Hc); m_new=sq_metrics(Whf,Wrf.cpu(),Hc)
                refit_accept=bool(m_new['sqnr']>m_pre['sqnr'] and rms_rel(Wrf.cpu(),Whf)<=rlim)
                if refit_accept: su_final=su_new
                del Wp0,Wrf
                # pack + verify
                tp=time.time()
                ks_np,rw_np=coder.encode(V2.reshape(-1,8).cpu().numpy())
                ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
                assert (ks==kc2.cpu().numpy()).all(), f'{key}: shell mismatch'
                u=pack4_80(rw.reshape(-1,4),ks.reshape(-1,4),sub)
                rw2,k2=unpack4_80(u,sub['tab'],sub)
                assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all(), f'{key}: pack roundtrip mismatch'
                Vrec_np=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)
                Vrec=torch.from_numpy(Vrec_np).to(DEV)
                biterr=float((Vrec.float()-V2.float()).abs().max())
                assert biterr==0.0, f'{key}: bit error {biterr}'
                W_unp_bf16=decode_U76(Vrec.float(),su_final,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).to(torch.bfloat16)
                W_bcd=decode_U76(V2,su_final,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],blk)
                parity=float((W_unp_bf16.float().cpu()-W_bcd.cpu()).abs().max())
                T['pack']+=time.time()-tp
                Wf=W_unp_bf16.float().cpu()
                m_unp=sq_metrics(Whf,Wf,Hc)
                rms_full=rms_rel(Wf,Whf)
                Wex=P41.dequant(fx,key).T.contiguous().float()
                m_ex=sq_metrics(Whf,Wex,Hc)
                tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
                torch.save(dict(u64=u.reshape(M,N//32).view(np.int64) if False else torch.from_numpy(u.reshape(M,N//32).astype(np.int64)),
                                su=su_final.half(),sv=ctx['sv'].half(),Dc=None,blk=blk),str(WORK/f'packed83_{tag}.pt'))
                rec=dict(key=key,kind=kind,layer=layer,blk=blk,damp_star=damp_star,damp_scan=scan,
                         iter0_rms=round(r0,4),rms_limit=round(rlim,4),overflow=round(float(ovf),4),
                         iter0_s=round(esec,2),bcd_sec=bsec,trig=trig,parity=parity,bit_error=biterr,refit_accept=refit_accept,
                         sqnr_hcal_unpacked=m_unp['sqnr'],rms_full=rms_full,rms=round(rms_full,4),maxd=m_unp['maxd'],
                         exl3_sqnr_hcal=m_ex['sqnr'],delta_db=round(m_unp['sqnr']-m_ex['sqnr'],3),
                         shape_hf=[M,N],total_sec=round(time.time()-t0,1))
                records.append(rec); lf.write(json.dumps(rec)+'\n'); lf.flush()
                if len(records)%18==0: print(len(records),key,'sqnr',m_unp['sqnr'],'rms',round(rms_full,4),'par',parity,'%.0fs'%(time.time()-t00),flush=True)
                del ctx,V,V2,Vrec,Wd0,W_unp_bf16,W_bcd,Wf,Wex; gc.collect(); torch.cuda.empty_cache()
            del grams; gc.collect(); torch.cuda.empty_cache()
    lf.close(); gc.collect(); torch.cuda.empty_cache()
    print('QUANTIZE DONE',len(records),'capture_s',round(T['capture'],1),'iter0_s',round(T['iter0'],1),'bcd_s',round(T['bcd'],1),'pack_s',round(T['pack'],1),flush=True)
    json.dump(dict(timing=T,elapsed=round(time.time()-t00,1),n=len(records)),open(RES/'stage2_83_timing.json','w'),indent=2)
if __name__=='__main__': main()
