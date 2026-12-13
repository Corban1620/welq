"""exp69 mini-ablation: joint (Dr,Dc) configs on 6 modules, full-token H_cal."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt69/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt65/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I, diag60 as D60, diag63 as D63, diag67 as D67
from fastbcd66 import build_balanced_ivf
from fastbcd67 import bcd_v67
from fastbcd65 import build_voronoi, voronoi_lookup
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16')
MODS=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj','model.layers.23.mlp.down_proj']

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum()); tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))

def quantize_joint(Wt,H,C,cfg):
    """cfg: (beta_r,beta_w,s_mode) ; returns engine-orientation Wq for scaled problem unscaled."""
    beta_r,beta_w,s_mode=cfg
    Hf=H.float().to(DEV); Wf=Wt.float().to(DEV)
    diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**0.25).clamp(1.0,15.0)
    Whf=Wf.T.contiguous()                       # (out,in)
    Dr=torch.ones(Whf.shape[0],device=DEV)
    if beta_r>0 or beta_w>0:
        for _ in range(2):
            rn=(Whf*Dc[None,:]).square().mean(1).sqrt()
            Dr=((rn/rn.median().clamp_min(1e-12)).clamp_min(1e-6)**beta_r).clamp(1/15,15.0)
            if beta_w>0:
                cn=(Whf/Dr[:,None]).square().mean(0).sqrt()
                Dc=(((diag/med).clamp_min(1.0)**0.25)/((cn/cn.median().clamp_min(1e-12)).clamp_min(1e-6)**beta_w)).clamp(1/15,15.0)
    Ws_hf=Whf*Dc[None,:]/Dr[:,None]
    Hs=Hf/Dc[:,None]/Dc[None,:]
    # quantize scaled (engine orientation) with incoh pipeline; s_mode replace -> sv=1 handled by custom below
    if s_mode=='replace':
        Wqs=quantize_incoh_sv1(Ws_hf.T.contiguous().cpu(),Hs.cpu(),C)
    else:
        Wqs=I.quantize_sign(Ws_hf.T.contiguous().cpu(),Hs.cpu(),C)
    Wq_hf=Wqs.T.contiguous().to(DEV)*Dr[:,None]/Dc[None,:]
    return Wq_hf.T.contiguous().cpu(), Dc, Dr

@torch.no_grad()
def quantize_incoh_sv1(Wt,H,C):
    """incoh pipeline with sv=1 (Dr replaces output scale; single global scale via g)."""
    from convert_welq_adaptive import block_rms
    from welq4_engine import refit_gpu
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x=Wf.clone(); dout=I.signs(x.shape[1]); x=x*dout[None,:]
    sv=torch.ones_like(x[0])
    x=CQ.preapply_had(x,1)
    din=I.signs(x.shape[0]); x=x*din[:,None]
    su=block_rms(x,1).clamp_min(1e-6); x=x/su
    x=CQ.preapply_had(x,0)
    g=I.e8p.e8p_g_scale(x,1.018); x=x/g
    Hs=CQ.rotate_hessian(Hf,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1); Hs=(A+A.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None
    for mult in (0.025,0.1,0.5,2.0):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); break
        except Exception: pass
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,nn=x.shape
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        q[i0*16:(i0+1)*16]=S8.encode8(rows,C,srch)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def main():
    t00=time.time(); C=S8.prepare_codebook(DEV)
    ivf1024=build_balanced_ivf(C,1024,72); ivf2048=build_balanced_ivf(C,2048,40)
    print('IVFs built',round(time.time()-t00,1),flush=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(MODS,bwins,per_seq_rows=None)
    # NOTE D63.capture_grams normalizes by rows when per_seq_rows None? check: returns grams/ (tokens?) - scale invariant for our metrics
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(MODS,ewins,per_seq_rows=128)
    print('captures',round(time.time()-t00,1),flush=True)
    # eig check L1q
    ev=torch.linalg.eigvalsh(Hb[MODS[0]].float().to(DEV)).cpu()
    print('L1q broad eig min/max',float(ev.min()),float(ev.max()),'mean_diag',float(Hb[MODS[0]].float().diagonal().mean()),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    configs=[('A_keep',(0.0,0.0,'keep')),('A_replace',(0.0,0.0,'replace')),
             ('B_r05',(0.5,0.0,'keep')),('B_r1',(1.0,0.0,'keep')),
             ('C_05_025',(0.5,0.25,'keep')),('C_05_05',(0.5,0.50,'keep')),('C_10_025',(1.0,0.25,'keep')),
             ('B_r05_replace',(0.5,0.0,'replace'))]
    out={}
    for key in MODS:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous(); rec={}
        for name,cfg in configs:
            t=time.time(); W0,Dc,Dr=quantize_joint(Wt,Hb[key],C,cfg)
            rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
            fb=False
            if rms0>1.02*base.get(key,9e9) or rms0>0.36:
                W0=I.quantize_sign(Wt,Hb[key],C); fb=True
            t0=time.time(); Wb,_,_=__import__('fastbcd67').bcd_v67(Whf.to(DEV),W0.T.contiguous().to(DEV),Hb[key].float().to(DEV),C,ivf1024,gammas=(0.40,0.20,0.10,0.05),P=4,mode='3G',nprobe=3)
            rec[name]={**metrics(Whf.to(DEV),Wb.cpu().to(DEV) if Wb.device.type=='cpu' else Wb,Hev[key].float().to(DEV)),'init_rms':round(rms0,4),'fallback':fb,'sec':round(time.time()-t0,1),'init+bcd_sec':round(time.time()-t,1)}
            print(key,name,rec[name],flush=True)
        # Nc2048/P5 compare with best-so-far config A_replace? use config A_keep for comparability
        t=time.time(); Wb,_,_=__import__('fastbcd67').bcd_v67(Whf.to(DEV),W0.T.contiguous().to(DEV),Hb[key].float().to(DEV),C,ivf2048,gammas=(0.40,0.20,0.10,0.05),P=4,mode='3G',nprobe=5)
        rec['Nc2048P5_Akeep']={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1)}
        out[key]=rec; print('L5',key,rec['Nc2048P5_Akeep'],flush=True)
    json.dump(out,open('../exp_opt69/results/ablation.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)

if __name__=='__main__': main()
