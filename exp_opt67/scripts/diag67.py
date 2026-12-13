"""exp67 Part A audit + Part B 5-lever ablation (8 diagnostic modules)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt65/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt41/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, incoh as I, diag63 as D63, diag60 as D60, profile_exl3 as P41
from fastbcd66 import build_balanced_ivf
from fastbcd65 import build_voronoi, voronoi_lookup
from fastbcd67 import bcd_v67
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
DIAG=['model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj',
      'model.layers.16.self_attn.o_proj','model.layers.20.self_attn.o_proj','model.layers.4.self_attn.o_proj','model.layers.7.mlp.up_proj']

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum()); tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))

@torch.no_grad()
def quantize_incoh_fb(Wt,H,C,fb=1.0,ivf_enc=None):
    """exp51 incoh pipeline with optional fb and IVF encode (for RTN/IVF-LDLQ inits)."""
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv,din,dout=I.regularize_sign(Wf)
    Hs=CQ.rotate_hessian(Hf,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1)
    Hs=(A+A.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None
    if fb:
        for mult in (0.025,0.1,0.5,2.0):
            try: L=CQ.block_ldl(Hs+eye*(mult*base),16); break
            except Exception: pass
    srch=S8.make_search(C); q=torch.zeros_like(x); kk,nn=x.shape
    crms=float(C.float().square().mean().sqrt())
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if fb and i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+fb*(L[(i0+1)*16:,i0*16:(i0+1)*16].T@err)
        if ivf_enc is None:
            q[i0*16:(i0+1)*16]=S8.encode8(rows,C,srch)
        else:
            g=rows.reshape(-1,8); s=(g.square().mean(1).sqrt()/crms).clamp_min(1e-8)
            u,cand_idx,cand_vecs=voronoi_lookup(g/s[:,None],ivf_enc)
            d=((cand_vecs.float()- (g/s[:,None])[:,None,:])**2).sum(-1)
            best=cand_idx.gather(1,d.argmin(1).view(-1,1)).squeeze(1)
            q[i0*16:(i0+1)*16]=(C[best].float()*s[:,None]).reshape(16,nn)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,_,_=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    return y.cpu()

def quantize_dc_alpha(Wt,H,C,alpha):
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**alpha).clamp(max=15.0) if alpha>0 else torch.ones_like(diag)
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs=I.quantize_sign(Ws.cpu(),Hs.cpu(),C)
    return (Wqs.float().to(DEV)/Dc[:,None]).cpu()

def main():
    t00=time.time(); C=S8.prepare_codebook(DEV)
    ivf1024=build_balanced_ivf(C,1024,72); ivf2048=build_balanced_ivf(C,2048,40)
    print('IVFs built',round(time.time()-t00,1),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(DIAG,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(DIAG,ewins,per_seq_rows=128)
    print('captures done',round(time.time()-t00,1),flush=True)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    # ---- Part A module audit
    audit={}
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in DIAG:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66=f.get_tensor(key+'.weight').float()
            Wex=P41.dequant(fx,key).T.contiguous().float()
            audit[key]=dict(exp66=metrics(Whf.to(DEV),W66.to(DEV),Hev[key].float().to(DEV)),
                            exl3=metrics(Whf.to(DEV),Wex.to(DEV),Hev[key].float().to(DEV)))
            print('AUDIT',key,audit[key],flush=True)
    # ---- inits
    def loadWt(key):
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: return f.get_tensor(key+'.weight').float()
    def exp55_init(key):
        Whf=loadWt(key); Wt=Whf.T.contiguous()
        W0,rms=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms>1.02*base.get(key,9e9) or rms>0.36: W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        return Whf,W0.T.contiguous()
    def run_bcd(key,Whf,W0h,gammas,P,ivf,nprobe=3,refit=None):
        t=time.time(); Wb,setup,passes=bcd_v67(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivf,gammas=gammas,P=P,mode='3G',nprobe=nprobe,refit_clamp=refit)
        return {**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1)}
    levers={}
    # Lever1 inits
    vi2048=build_voronoi(C,nc=2048,K=32)
    for key in DIAG:
        Whf=loadWt(key); Wt=Whf.T.contiguous(); rec={}
        t=time.time(); Wrtn=quantize_incoh_fb(Wt,Hb[key],C,fb=0.0); rec['rtn_init_sec']=round(time.time()-t,1); Wrtn_h=Wrtn.T.contiguous()
        t=time.time(); Wivf=quantize_incoh_fb(Wt,Hb[key],C,fb=1.0,ivf_enc=vi2048); rec['ivfinit_sec']=round(time.time()-t,1); Wivf_h=Wivf.T.contiguous()
        for nm,W0h in [('rtn',Wrtn_h),('ivfl',Wivf_h)]:
            for P in ((3,5,6) if nm=='rtn' else (3,5)):
                rec[f'{nm}_P{P}']=run_bcd(key,Whf,W0h,(0.20,),P,ivf1024,3)
        levers[key]=rec; print('L1',key,{k:(v.get('sqnr'),v.get('sec')) for k,v in rec.items() if isinstance(v,dict)},flush=True)
    # Lever2 gamma sweep + anneal from exp55 iter0
    for key in DIAG:
        Whf,W0h=exp55_init(key); rec=levers[key]
        for gamma in (0.05,0.10,0.15,0.20,0.35):
            for P in (3,5):
                rec[f'g{gamma}_P{P}']=run_bcd(key,Whf,W0h,(gamma,),P,ivf1024,3)
        rec['annA_P4']=run_bcd(key,Whf,W0h,(0.40,0.20,0.10,0.05),4,ivf1024,3)
        rec['annB_P4']=run_bcd(key,Whf,W0h,(0.35,0.20,0.15,0.10),4,ivf1024,3)
        levers[key]=rec; print('L2',key,{k:v['sqnr'] for k,v in rec.items() if isinstance(v,dict) and 'sqnr' in v},flush=True)
    # Lever3 refit clamps at gamma0.2 P3
    for key in DIAG:
        Whf,W0h=exp55_init(key)
        for nm,cl in [('refit15',(0.85,1.15)),('refit25',(0.75,1.25))]:
            levers[key][nm]=run_bcd(key,Whf,W0h,(0.20,),3,ivf1024,3,refit=cl)
        print('L3',key,{k:levers[key][k]['sqnr'] for k in ('refit15','refit25')},flush=True)
    # Lever4 Dc alphas on worst4
    for key in ['model.layers.16.self_attn.o_proj','model.layers.20.self_attn.o_proj','model.layers.4.self_attn.o_proj','model.layers.7.mlp.up_proj']:
        Whf=loadWt(key); Wt=Whf.T.contiguous(); rec={}
        for alpha in (0.0,0.125,0.25,0.375):
            W0=quantize_dc_alpha(Wt,Hb[key],C,alpha)
            rec[f'dc{alpha}']=run_bcd(key,Whf,W0.T.contiguous(),(0.20,),3,ivf1024,3)
        levers[key].update(rec); print('L4',key,{k:v['sqnr'] for k,v in rec.items()},flush=True)
    # Lever5 candidate pool on L1q, L1down, worst o (L16o)
    for key in ['model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj']:
        Whf,W0h=exp55_init(key); rec={}
        rec['Nc1024P6']=run_bcd(key,Whf,W0h,(0.20,),3,ivf1024,6)
        rec['Nc2048P5']=run_bcd(key,Whf,W0h,(0.20,),3,ivf2048,5)
        levers[key].update(rec); print('L5',key,{k:v['sqnr'] for k,v in rec.items()},flush=True)
    json.dump(dict(audit=audit,levers=levers),open('../exp_opt67/results/diag67.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)

if __name__=='__main__': main()
