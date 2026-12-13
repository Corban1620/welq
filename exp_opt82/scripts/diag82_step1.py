"""exp82 Step 1 mini-ablation: blk4096 vs blk128 per family (5 modules) + proactive-damp on downs."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76, decode_U76
from packed80 import iter0_initB80, bcd_v80
from packed82 import bcd_v82
from sphere80 import build_k17sub
from pathlib import Path
WORK=Path('../exp_opt82/work'); RES=Path('../exp_opt82/results')
COMPARE=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.7.mlp.up_proj','model.layers.16.mlp.gate_proj']
DOWNS=['model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj']
DAMPS=[0.05,0.10,0.15,0.20,0.28,0.38,0.50]
PROD80=0.9984*0.9906; MULT=1.04
GAM_P4A=(0.45,0.20,0.08,0.03)
def load82(key):
    f=Path('../exp_opt80/work/grams80.pt')
    if f.exists():
        g=torch.load(str(f),weights_only=False)
        if key in g: return g[key]['Hcal'],g[key]['Heval']
    return load_grams(key)
def hscale(ctx): return float(ctx['H_rot'].diagonal().mean()/ctx['M_rms'].diagonal().mean().clamp_min(1e-12))
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    sub=build_k17sub(); ALLOWED=sub['ALLOWED_GPU']
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    lf=open(RES/'step1_82.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_82.jsonl')} if (RES/'step1_82.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['key'][-20:],rec['run'],'%.0fs'%(time.time()-t00),flush=True)
    def pipeline(ctx,damp,Whf,Hc,He,proactive):
        su_eff=(ctx['su']*crms*PROD80*MULT).half().float(); U=ctx['W_rot']/su_eff[:,None]; hs=hscale(ctx)
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V,kc,ovf,esec=iter0_initB80(U,H_it,4,ALLOWED)
        Wd=decode_U76(V,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
        m_i0=dict(cal=sq_metrics(Whf,Wd,Hc),evl=sq_metrics(Whf,Wd,He))
        if proactive is None:
            V2,kc2,hist,trig,bsec,prof=bcd_v80(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,ctx['blk'],4,ALLOWED,gammas=GAM_P4A,P=4,local_last=True)
        else:
            V2,kc2,hist,trig,bsec,prof=bcd_v82(U,ctx['W_rot'],ctx['H_rot'],ctx['M_rms'],hs,V,kc,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],Whf,ctx['blk'],4,ALLOWED,gammas=GAM_P4A,P=4,local_last=True,proactive=proactive)
        Wd2=decode_U76(V2,su_eff,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],ctx['blk']).cpu()
        m2=dict(cal=sq_metrics(Whf,Wd2,Hc),evl=sq_metrics(Whf,Wd2,He))
        return dict(iter0=m_i0,iter0_s=esec,overflow=round(float(ovf),3),unpacked=m2,bcd_sec=bsec,trig=trig,
                    mono_all=all(h['mono_ok'] for h in hist if not h.get('fallback')),
                    hist=[dict(ps=h.get('pass_'),g=h.get('gamma'),acc=round(h.get('acc_frac',0),4),mono=h.get('mono_ok'),rms=h.get('rms_after'),fb=h.get('fallback',False)) for h in hist])
    # --- blk compare on 5 modules (damp scan blk128 -> damp*, then both blks at damp*) ---
    for key in COMPARE:
        Hc,He=load82(key); Whf=get_w(SRC,key).float()
        ctx128=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
        su1=(ctx128['su']*crms*PROD80*MULT).half().float(); U1=ctx128['W_rot']/su1[:,None]
        damp_star=None; scan=[]
        for damp in DAMPS:
            H_it=ctx128['H_rot']+damp*hscale(ctx128)*ctx128['M_rms']
            V,kc,ovf,sec=iter0_initB80(U1,H_it,4,ALLOWED)
            Wd=decode_U76(V,su1,ctx128['sv'],ctx128['Dc'].half().float(),ctx128['din'],ctx128['dout'],128).cpu()
            m=sq_metrics(Whf,Wd,He); scan.append((damp,round(m['rms'],4),round(float(ovf),3)))
            if damp_star is None and m['rms']<=0.328: damp_star=damp
        if damp_star is None: damp_star=DAMPS[-1]
        for blk in [128,4096]:
            run=f'blk{blk}'
            if (key,run) in done: continue
            ctx=ctx128 if blk==128 else build_ctx76(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off')
            r=pipeline(ctx,damp_star,Whf,Hc,He,proactive=False)
            log(dict(key=key,run=run,blk=blk,damp_star=damp_star,damp_scan=scan,**r))
            if blk==4096: del ctx; gc.collect(); torch.cuda.empty_cache()
        del ctx128; gc.collect(); torch.cuda.empty_cache()
    # --- proactive test on downs (blk4096, damp scan at blk4096) ---
    for key in DOWNS:
        Hc,He=load82(key); Whf=get_w(SRC,key).float()
        ctx=build_ctx76(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off')
        su1=(ctx['su']*crms*PROD80*MULT).half().float(); U1=ctx['W_rot']/su1[:,None]
        damp_star=None; scan=[]
        for damp in DAMPS:
            H_it=ctx['H_rot']+damp*hscale(ctx)*ctx['M_rms']
            V,kc,ovf,sec=iter0_initB80(U1,H_it,4,ALLOWED)
            Wd=decode_U76(V,su1,ctx['sv'],ctx['Dc'].half().float(),ctx['din'],ctx['dout'],4096).cpu()
            m=sq_metrics(Whf,Wd,He); scan.append((damp,round(m['rms'],4),round(float(ovf),3)))
            if damp_star is None and m['rms']<=0.328: damp_star=damp
        if damp_star is None: damp_star=DAMPS[-1]
        for pname,pro in [('nopro',None),('pro',True)]:
            run=f'down_{pname}'
            if (key,run) in done: continue
            r=pipeline(ctx,damp_star,Whf,Hc,He,proactive=pro)
            log(dict(key=key,run=run,blk=4096,proactive=(pro is True),damp_star=damp_star,damp_scan=scan,**r))
        del ctx; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    # selection: per-family blk by mean evl (attn_qkv from L0q/L1q; mlp_gu from L1gate/L7up/L16gate), requires rms<=0.335
    recs=[json.loads(l) for l in open(RES/'step1_82.jsonl')]
    def get(key,run):
        for r in recs:
            if r['key']==key and r['run']==run: return r
        return None
    def fam(blk,keys):
        rows=[get(k,f'blk{blk}') for k in keys]; rows=[r for r in rows if r]
        if len(rows)<len(keys): return None
        rms_ok=all(r['unpacked']['evl']['rms']<=0.335 for r in rows)
        return rms_ok, sum(r['unpacked']['evl']['sqnr'] for r in rows)/len(rows)
    fam_dec={}
    for fname,keys in [('attn_qkv',['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj']),
                       ('mlp_gu',['model.layers.1.mlp.gate_proj','model.layers.7.mlp.up_proj','model.layers.16.mlp.gate_proj'])]:
        a=fam(128,keys); b=fam(4096,keys)
        pick=128
        if b and a:
            if b[0] and (not a[0] or b[1]>a[1]): pick=4096
        elif b and b[0]: pick=4096
        fam_dec[fname]=dict(blk128=a,blk4096=b,pick=pick)
    # proactive adoption: both downs sec<=5.3 and evl within 0.15 of nopro
    pro_ok=True
    for key in DOWNS:
        rp=get(key,'down_pro'); rn=get(key,'down_nopro')
        if not rp or not rn or rp['bcd_sec']>5.3 or rp['unpacked']['evl']['sqnr']<rn['unpacked']['evl']['sqnr']-0.15: pro_ok=False
    sel=dict(families=fam_dec,blk4096_od=True,proactive=bool(pro_ok))
    json.dump(sel,open(RES/'step1_82_selection.json','w'),indent=2)
    print('SELECTION',sel,flush=True); print('STEP1-82 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
