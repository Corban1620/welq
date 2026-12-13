"""exp68 Part B prototypes 1-3 on worst modules from Part A."""
import sys,json,math,time,shutil,torch
sys.path[:0]=['../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt65/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, incoh as I, diag60 as D60
from fastbcd66 import build_balanced_ivf, bcd_v66
from fastbcd67 import bcd_v67
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu, block_rms
from welq4_engine import refit_gpu
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); M66=Path('../exp_opt66/work/model_v66')

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),maxd=round(float(E.abs().max()),4))

@torch.no_grad()
def quantize_variant(Wt,H,C,bundle,variant):
    """variant: 'control' (exp55 two-sided), 'right' (right-only RHT), 'dr' (pre-row-scale Dr + two-sided).
    Dc scaling alpha0.25 M15 applied outside by caller via scaled Wt/Hs; here Wt/H already scaled."""
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    if variant=='control':
        x,su,sv,din,dout=I.regularize_sign(Wf)
        Hs=CQ.rotate_hessian(Hf,su)
        A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
        A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1); Hs=(A+A.T)/2
        inv=lambda q: (CQ.preapply_had(CQ.preapply_had(q,0)*su*din[:,None],1)*sv.to(DEV)*dout[None,:])
    elif variant=='right':
        x=Wf.clone(); dout=I.signs(x.shape[1])
        x=x*dout[None,:]
        x=CQ.preapply_had(x,1)
        su=block_rms(x,1).clamp_min(1e-6); x=x/su
        g=I.e8p.e8p_g_scale(x,1.018); x=x/g
        sv=torch.ones((1,x.shape[1]),device=DEV)
        _suf=su.reshape(-1); Hs=Hf/(_suf[:,None]*_suf[None,:])
        din=torch.ones_like(su)
        inv=lambda q: (CQ.preapply_had(q*su,1)*dout[None,:])
    elif variant=='dr':
        Dr=Wf.square().mean(1).sqrt().clamp_min(1e-6)
        x=Wf/Dr[:,None]
        xd=x*dout_signs(x.shape[1])
        sv=(block_rms(xd,0)/block_rms(xd,0).mean()).clamp_min(1e-6); x=xd/sv
        x=CQ.preapply_had(x,1)
        din=signs(x.shape[0]); x=x*din[:,None]
        su=torch.ones(x.shape[0],device=DEV)
        x=CQ.preapply_had(x,0)
        g=I.e8p.e8p_g_scale(x,1.018); x=x/g
        Hs=CQ.rotate_hessian(Hf,su)
        A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
        A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1); Hs=(A+A.T)/2
        dout=dout_signs(Wf.shape[1])
        inv=lambda q: (CQ.preapply_had(CQ.preapply_had(q,0)*din[:,None],1)*sv.to(DEV)*dout[None,:]*Dr[:,None])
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
    y=inv(q)
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1) if su.numel()==kk else su.reshape(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def dout_signs(n):
    return I.signs(n)
def signs(n):
    return I.signs(n)

def quantize_scaled_variant(Wt,H,C,bundle,variant):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=quantize_variant(Ws.cpu(),Hs.cpu(),C,bundle,variant)
    return (Wqs.float().to(DEV)/Dc[:,None]).cpu()

def main():
    gap=[json.loads(l) for l in open('../exp_opt68/results/gapmap.jsonl')]
    worst_gate=sorted([r for r in gap if r['kind']=='gate_proj'],key=lambda z:-z['gap'])[:2]
    rec66=[json.loads(l) for l in open('../exp_opt66/results/metrics.jsonl')]
    fb=sorted([r for r in rec66 if r.get('fallback_gamma05')],key=lambda z:z['h_sqnr_db'])[:2]
    mods=['model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj']+[r['key'] for r in worst_gate]+[r['key'] for r in fb]
    print('TEST MODULES',mods,flush=True)
    C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    # Hbroad (128 train windows full grams) + Hev (128 rows/win) for mods
    import diag63 as D63
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(mods,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(mods,ewins,per_seq_rows=128)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    out=dict(modules=mods,protos={})
    for key in mods:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous(); H=Hb[key]
        rec={}
        # iter0 exp55 (control quantize via D60)
        W0,rms0=D60.quantize_exp55(Wt,H,C,K=None)
        if rms0>1.02*base.get(key,9e9) or rms0>0.36: W0=D60.quantize_incoh_mode(Wt,H,C,K=None)
        W0h=W0.T.contiguous()
        rec['iter0']=metrics(Whf.to(DEV),W0h.to(DEV),Hev[key].float().to(DEV))
        # P1 annealed + smooth guarded (from exp55 iter0, BCD v67)
        for nm,gammas,P in [('annA',(0.40,0.20,0.10,0.05),4),('annB',(0.35,0.18,0.10,0.06),4)]:
            t=time.time(); Wb,_,_=bcd_v67(Whf.to(DEV),W0h.to(DEV),H.float().to(DEV),C,ivf,gammas=gammas,P=P,mode='3G',nprobe=3)
            rec[nm]={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1)}
        # smooth guarded: try gamma0.15, if rms>34.5 ->0.25 ->0.35 (BCD from iter0 each)
        chosen=None
        for gg in (0.15,0.25,0.35):
            Wb,_,_=bcd_v67(Whf.to(DEV),W0h.to(DEV),H.float().to(DEV),C,ivf,gammas=(gg,),P=3,mode='3G',nprobe=3)
            mm=metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV))
            if mm['rms']<=0.345: chosen=(gg,mm); break
        if chosen is None: chosen=(0.35,mm)
        rec['smooth']={**chosen[1],'gamma':chosen[0]}
        # P2 variants on subset
        if key in ('model.layers.1.mlp.down_proj',) or key in [r['key'] for r in sorted(gap,key=lambda z:-(z['rms66']-z['rms_exl3']))[:3]]:
            for variant in ('right','dr'):
                W0v=quantize_scaled_variant(Wt,H,C,None,variant)
                # guardrail vs exp38 base
                if float(((W0v-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())>0.36:
                    W0v=quantize_variant(Wt,H,C,None,variant)
                t=time.time(); Wb,_,_=bcd_v67(Whf.to(DEV),W0v.T.contiguous().to(DEV),H.float().to(DEV),C,ivf,gammas=(0.20,),P=3,mode='3G',nprobe=3)
                rec[f'P2_{variant}']={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1)}
        out['protos'][key]=rec
        print('PROTO',key,rec,flush=True)
    json.dump(out,open('../exp_opt68/results/partB.json','w'),indent=2)
    print('DONE',flush=True)

if __name__=='__main__': main()
