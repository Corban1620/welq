"""exp84 Part B prototypes: P1 RMS regimes R0-R4, P2 broader calibration (256/512), P3 Sphere8 K32."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
import numpy as np
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed84 import iter0_initB84, bcd_v84
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from sphere80 import build_k17sub
from pathlib import Path
WORK=Path('../exp_opt84/work'); RES=Path('../exp_opt84/results')
PROD4=0.9984*0.9906; PROD8=0.9951*0.9906
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
REGIMES={
 'R0':dict(cap=0.328,rlim=0.335,gam=(0.45,0.20,0.08,0.03),mult=1.04),
 'R1':dict(cap=0.308,rlim=0.315,gam=(0.80,0.40,0.20,0.12),mult=1.04),
 'R2':dict(cap=0.300,rlim=0.305,gam=(1.20,0.60,0.35,0.20),mult=0.98),
 'R3':dict(cap=0.315,rlim=0.320,gam=(0.60,0.35,0.20,0.12),mult=1.02),
 'R4':dict(cap=0.305,rlim=0.335,gam=None,mult=1.04),
}
def blk_for(key):
    return 4096 if key.split('.')[-1] in ('o_proj','down_proj') else 128
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def load84(key):
    f=Path('../exp_opt80/work/grams80.pt')
    if f.exists():
        g=torch.load(str(f),weights_only=False)
        if key in g: return g[key]['Hcal'],g[key]['Heval']
    return load_grams(key)
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    heval=[json.loads(l) for l in open(RES/'heval84.jsonl')]
    assert len(heval)==252, len(heval)
    classic=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
    extra=[]
    for r in sorted(heval,key=lambda x:x['delta_evl']):
        if r['key'] not in classic and r['key'] not in extra: extra.append(r['key'])
        if len(extra)>=4: break
    MODS=classic+extra
    print('diag modules',MODS,flush=True)
    # capture Hcal128 + Heval for any diag module missing from cached grams
    _need=[]
    for _k in MODS:
        try: load84(_k)
        except Exception: _need.append(_k)
    if _need:
        from diag73 import build_windows
        from transformers import AutoModelForCausalLM
        _cal,_ev=build_windows()
        _cache=Path('../exp_opt1/work/eval/2.0')
        _evalwins=[torch.load(str(_cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
        _model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); _model.eval()
        _grams={'cal':{},'evl':{}}; _phase=['cal']
        def _mk(k):
            def hook(mod,inp,out):
                x=inp[0].detach()
                if x.ndim==3: x=x[0]
                g=(x.float().T@x.float()).cpu()
                _grams[_phase[0]][k]=g if k not in _grams[_phase[0]] else _grams[_phase[0]][k]+g
            return hook
        _hs=[]
        for _name,_mod in _model.named_modules():
            if _name in _need: _hs.append(_mod.register_forward_hook(_mk(_name)))
        assert len(_hs)==len(_need),(_hs,_need)
        for _w in _cal:
            with torch.inference_mode(): _model.model(input_ids=_w.to(DEV),use_cache=False)
        _phase[0]='evl'
        for _w in _evalwins:
            with torch.inference_mode(): _model.model(input_ids=_w.to(DEV),use_cache=False)
        for _h in _hs: _h.remove()
        del _model; gc.collect(); torch.cuda.empty_cache()
        _out={}
        for _k in _need:
            _Hc=(_grams['cal'][_k]/(len(_cal)*1024)).cpu().float(); _He=(_grams['evl'][_k]/(len(_evalwins)*1024)).cpu().float()
            _out[_k]=dict(Hcal=((_Hc+_Hc.T)/2).contiguous(),Heval=((_He+_He.T)/2).contiguous())
            assert torch.isfinite(_out[_k]['Hcal']).all() and torch.isfinite(_out[_k]['Heval']).all()
        _f=WORK/'grams84_cal128.pt'
        _prev=torch.load(str(_f),weights_only=False) if _f.exists() else {}
        _prev.update(_out); torch.save(_prev,str(_f))
        print('captured Hcal128/Heval for',_need,flush=True)
    def load84x(key,what):
        _f=WORK/'grams84_cal128.pt'
        if _f.exists():
            g=torch.load(str(_f),weights_only=False)
            if key in g: return g[key][what]
        _fe=WORK/'grams_eval84.pt'
        if what=='Heval' and _fe.exists():
            g=torch.load(str(_fe),weights_only=False)
            if key in g: return g[key]
        return load84(key)[0 if what=='Hcal' else 1]
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    lf=open(RES/'proto84.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'proto84.jsonl')} if (RES/'proto84.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    def run_cfg(key,Hc,He,regname,G,Kmax,ALLOWEDarg,prod):
        cfg=REGIMES[regname]; Whf=get_w(SRC,key).float(); blk=blk_for(key)
        ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=True,dc_mode='off')
        hs=hscale(ctx)
        su_eff=(ctx['su']*crms*prod*cfg['mult']).half().float(); U=ctx['W_rot']/su_eff[:,None]
        damp_star=None; chosen=None; scan=[]
        for damp in DAMPS:
            H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,ALLOWEDarg)
            Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            m=sq_metrics(Whf,Wd,He); scan.append((damp,round(m['rms'],4),round(float(ovf),3)))
            if damp_star is None and m['rms']<=cfg['cap']:
                damp_star=damp; chosen=(V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=m)); break
        if chosen is None:
            damp_star=DAMPS[-1]
            H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,G,Kmax,ALLOWEDarg)
            Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            chosen=(V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He)))
        V,kc,ovf,esec,m_i0=chosen
        if cfg['gam'] is None:
            return dict(iter0=m_i0,iter0_s=esec,unpacked=m_i0,bcd_sec=0.0,trig={'iter0only':1},damp_star=damp_star,damp_scan=scan,overflow=round(float(ovf),3))
        V2,kc2,hist,trig,bsec,prof=bcd_v84(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk,G,ALLOWEDarg,Kmax=Kmax,gammas=cfg['gam'],P=4,local_last=True,rms_limit=cfg['rlim'],proactive=True)
        Wd2=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
        m2=dict(cal=sq_metrics(Whf,Wd2,Hc),evl=sq_metrics(Whf,Wd2,He))
        return dict(iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),unpacked=m2,bcd_sec=bsec,trig=trig,damp_star=damp_star,damp_scan=scan,
                    mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback')),
                    hist=[dict(ps=h.get('pass_'),g=h.get('gamma'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist])
    # ---- Prototype 1 ----
    for key in MODS:
        Hc=load84x(key,'Hcal'); He=load84x(key,'Heval')
        for reg in ['R0','R1','R2','R3','R4']:
            run=f'P1_{reg}'
            if (key,run) in done: continue
            r=run_cfg(key,Hc,He,reg,4,17,ALLOWED,PROD4)
            r.pop('_V',None); r.pop('_kc',None); r.pop('_ctx',None); r.pop('_su',None)
            log(dict(key=key,run=run,proto='P1',regime=reg,**r))
        gc.collect(); torch.cuda.empty_cache()
    # best R among R1-R3 (eligible RMS<=0.335 all8 -> max mean evl; else max mean evl)
    recs=[json.loads(l) for l in open(RES/'proto84.jsonl')]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in recs:
        if r.get('proto')=='P1': groups[r['regime']].append(r)
    cands=[]
    for reg,rs in groups.items():
        if len(rs)<8: continue
        ok=all(x['unpacked']['evl']['rms']<=0.335 for x in rs)
        cands.append((ok,sum(x['unpacked']['evl']['sqnr'] for x in rs)/len(rs),reg))
    cands.sort(reverse=True)
    bestR=cands[0][2] if cands else 'R1'
    print('BEST R',bestR,cands,flush=True)
    # ---- Prototype 2: broader calibration capture (512 windows, snapshot@256) ----
    calfile=WORK/'grams84_cal.pt'
    if not calfile.exists():
        from datasets import load_dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM
        meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
        eval_starts={tuple(w[:16]) for w in meta['token_ids']}
        tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
        text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
        ids=tok.encode(text,add_special_tokens=False)
        wins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(512)]
        starts={tuple(w[0,:16].tolist()) for w in wins}
        assert not (starts & eval_starts)
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        grams={}; snap256={}
        def mk(k):
            def hook(mod,inp,out):
                x=inp[0].detach()
                if x.ndim==3: x=x[0]
                g=(x.float().T@x.float()).cpu()
                grams[k]=g if k not in grams else grams[k]+g
            return hook
        hs=[]
        for name,mod in model.named_modules():
            if name in MODS: hs.append(mod.register_forward_hook(mk(name)))
        assert len(hs)==8,len(hs)
        for wi,w in enumerate(wins):
            with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
            if wi==255:
                for k in MODS:
                    H=(grams[k]/(256*1024)).cpu().float(); snap256[k]=((H+H.T)/2).contiguous()
                    assert torch.isfinite(snap256[k]).all()
        for h in hs: h.remove()
        grams512={}
        for k in MODS:
            H=(grams[k]/(512*1024)).cpu().float(); grams512[k]=((H+H.T)/2).contiguous()
            assert torch.isfinite(grams512[k]).all()
        del model; gc.collect(); torch.cuda.empty_cache()
        torch.save(dict(H256=snap256,H512=grams512),str(calfile))
        print('captured Hcal256/512 %.0fs'%(time.time()-t00),flush=True)
    cal=torch.load(str(calfile),weights_only=False)
    for key in MODS:
        _Hc128=load84x(key,'Hcal'); He=load84x(key,'Heval')
        for tag,Hx in [('cal256',cal['H256'][key]),('cal512',cal['H512'][key])]:
            for reg in ['R0',bestR]:
                run=f'P2_{tag}_{reg}'
                if (key,run) in done: continue
                r=run_cfg(key,Hx,He,reg,4,17,ALLOWED,PROD4)
                r.pop('_V',None); r.pop('_kc',None); r.pop('_ctx',None); r.pop('_su',None)
                log(dict(key=key,run=run,proto='P2',regime=reg,cal_windows=int(tag[-3:]),**r))
    # ---- Prototype 3: Sphere8 K32 (InitB G=8, BCD v84 G=8 Kmax=32, pack verify) ----
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
    tab32=dp_tables79(counts33)
    cfg=REGIMES[bestR]
    for key in MODS:
        run='P3_Sphere8'
        if (key,run) in done: continue
        Hc=load84x(key,'Hcal'); He=load84x(key,'Heval')
        Whf=get_w(SRC,key).float(); M,N=Whf.shape; blk=blk_for(key)
        ctx=build_ctx76(Whf,Hc,Cf,blk=blk,sinkhorn=True,dc_mode='off'); hs=hscale(ctx)
        su_eff=(ctx['su']*crms*PROD8*cfg['mult']).half().float(); U=ctx['W_rot']/su_eff[:,None]
        damp_star=None; chosen=None; scan=[]
        for damp in DAMPS:
            H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,8,32,None)
            Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            m=sq_metrics(Whf,Wd,He); scan.append((damp,round(m['rms'],4),round(float(ovf),3)))
            if damp_star is None and m['rms']<=cfg['cap']:
                damp_star=damp; chosen=(V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=m)); break
        if chosen is None:
            damp_star=DAMPS[-1]
            H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB84(U,H_it,8,32,None)
            Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
            chosen=(V,kc,ovf,sec,dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He)))
        V,kc,ovf,esec,m_i0=chosen
        V2,kc2,hist,trig,bsec,prof=bcd_v84(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,blk,8,None,Kmax=32,gammas=cfg['gam'],P=4,local_last=True,rms_limit=cfg['rlim'],proactive=True)
        # pack verify Sphere8
        ks_np,rw_np=coder32.encode(V2.reshape(-1,8).cpu().numpy())
        ks=ks_np.reshape(M,N//8); rw=rw_np.reshape(M,N//8)
        assert (ks==kc2.cpu().numpy()).all(), f'{key}: shell mismatch Sphere8'
        hi,lo=pack8_79(rw.reshape(-1,8).tolist(),ks.reshape(-1,8).tolist(),tab32)
        rw2,k2=unpack8_79(hi,lo,tab32)
        assert (rw2==rw.reshape(-1,8)).all() and (k2==ks.reshape(-1,8)).all(), f'{key}: Sphere8 roundtrip mismatch'
        Vrec=coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)
        biterr=float(np.abs(Vrec-V2.cpu().numpy()).max())
        assert biterr==0.0, f'{key}: Sphere8 bit error {biterr}'
        Wd=decode_U76(torch.from_numpy(Vrec).to(DEV),su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],blk).cpu()
        m2=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
        parity=float((Wd-decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],blk).cpu()).abs().max())
        log(dict(key=key,run=run,proto='P3',regime=bestR,damp_star=damp_star,damp_scan=scan,iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),
                 unpacked=m2,bcd_sec=bsec,trig=trig,parity=parity,bit_error=biterr,mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback'))))
        del ctx,V,V2; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    json.dump(dict(bestR=bestR,mods=MODS),open(RES/'step1_84_selection.json','w'),indent=2)
    print('STEP1-84 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
