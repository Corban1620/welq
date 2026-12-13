"""exp65: profiler (exp64 phases) + ablation + Stage1 (selected config)."""
import sys,json,math,time,torch
sys.path[:0]=['../exp_opt65/scripts','../exp_opt64/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8, diag63 as D63, diag60 as D60
from fastbcd import build_ivf1024
from fastbcd65 import build_voronoi, bcd_v65, voronoi_lookup
from cslq import quantize as CQ
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); M55=Path('../exp_opt55/work/model_cap15')

def metrics(Wm,What,H):
    E=(What-Wm).T.contiguous(); We=Wm.T.contiguous()
    hp=CQ.h_weighted_error(E.cpu(),H.cpu())/max(CQ.h_weighted_error(We.cpu(),H.cpu()),1e-12)
    dterm=float(((E**2).sum(1)*H.float().diagonal()).sum()); tot=CQ.h_weighted_error(E.cpu(),H.cpu())
    return dict(sqnr=round(-10*math.log10(max(hp,1e-30)),3),rms=round(float(E.square().mean().sqrt()/We.square().mean().sqrt()),4),
                maxd=round(float(E.abs().max()),4),canc=round(1-tot/max(dterm,1e-30),4))

@torch.no_grad()
def profile_exp64(Wm,What0,Hcal,C,ivf):
    """One exp64-style pass with phase timers (ms)."""
    from fastbcd import ivf_argmin
    lam=0.20*float(Hcal.diagonal().mean())
    Hreg=Hcal+lam*torch.eye(Hcal.shape[0],device=DEV)
    W=Wm.clone(); What=What0.clone(); G=(W-What)@Hreg
    inn=W.shape[1]; B=inn//8; crms=float(C.float().square().mean().sqrt())
    invs=torch.linalg.inv(torch.stack([Hreg[b:b+8,b:b+8] for b in range(0,inn,8)]))
    order=sorted(range(B),key=lambda bi: float(Hcal[bi*8:bi*8+8,bi*8:bi*8+8].diagonal().sum()),reverse=True)
    idx_cur=torch.full((W.shape[0],B),-1,dtype=torch.int64,device=DEV)
    acc=dict(cstar=0.,lookup=0.,deltaJ=0.,gtile=0.,flush=0.)
    for sb in range(0,B,32):
        se=min(sb+32,B); c0,c1=sb*8,se*8
        Gtile=G[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=Hreg[c0:c1,c0:c1]
        for jj in range(se-sb):
            bi=sb+jj; b=bi*8
            torch.cuda.synchronize(); t=time.perf_counter()
            Eb=What[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
            cstar=Eb+Gb@invs[bi]; s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
            torch.cuda.synchronize(); acc['cstar']+=time.perf_counter()-t; t=time.perf_counter()
            istar=ivf_argmin(cstar/s[:,None],ivf,4)
            cand_idx=ivf['Nbr'][istar][:,:32]
            cand=C[cand_idx].float()*s[:,None,None]
            torch.cuda.synchronize(); acc['lookup']+=time.perf_counter()-t; t=time.perf_counter()
            delta=cand-Eb[:,None,:]; Hbb=Hreg[b:b+8,b:b+8]
            dJ=-2.0*(delta*Gb[:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta,Hbb,delta)
            kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
            dch=delta.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
            accm=best<0; dch=torch.where(accm.view(-1,1),dch,torch.zeros_like(dch))
            torch.cuda.synchronize(); acc['deltaJ']+=time.perf_counter()-t; t=time.perf_counter()
            What[:,b:b+8]+=dch; Dtile[:,jj*8:jj*8+8]=dch
            if jj<se-sb-1: Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            torch.cuda.synchronize(); acc['gtile']+=time.perf_counter()-t
        torch.cuda.synchronize(); t=time.perf_counter(); G-=Dtile@Hreg[c0:c1,:]; torch.cuda.synchronize(); acc['flush']+=time.perf_counter()-t
    return {k:round(v*1000,1) for k,v in acc.items()}

def main():
    t00=time.time(); C=S8.prepare_codebook(DEV)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    keys9=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(keys9,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(keys9,ewins,per_seq_rows=128)
    print('captures done',round(time.time()-t00,1),flush=True)
    # Step0 profiler on exp64 pass
    ivf64=build_ivf1024(C)
    prof={}
    for key in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
        ph=profile_exp64(Whf.to(DEV),W55.to(DEV),Hb[key].float().to(DEV),C,ivf64)
        prof[key]=ph; print('PROFILE64',key,ph,flush=True)
    # Voronoi indexes + recall
    vis={}
    for nc in (2048,4096):
        t=time.time(); vi=build_voronoi(C,nc=nc,K=32); vis[nc]=vi
        print(f'Voronoi Nc={nc} built {time.time()-t:.1f}s',flush=True)
    # recall on L1q cstar-like vectors: use regularized sample from exp63 style (raw groups)
    with safe_open(str(shard[keys9[1]+'.weight']),framework='pt') as f: Wt1=f.get_tensor(keys9[1]+'.weight').float().T.contiguous()
    import incoh as I
    xr,_,_,_,_=I.regularize_sign(Wt1.to(DEV))
    sample=xr[:256].reshape(-1,8)[:10000].float()
    exact=S8.nearest8(sample,C,S8.make_search(C))
    recalls={}
    for nc,vi in vis.items():
        u,cand_idx,_=voronoi_lookup(sample,vi)
        recalls[nc]=round(float((cand_idx==exact[:,None]).any(1).float().mean()),4)
    print('RECALL',recalls,flush=True)
    # ablation on L1q + L1down
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    def iter0(key):
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous()
        W0,rms=D60.quantize_exp55(Wt,Hb[key],C,K=None)
        if rms>1.02*base.get(key,9e9) or rms>0.36: W0=D60.quantize_incoh_mode(Wt,Hb[key],C,K=None)
        return Whf,W0.T.contiguous()
    abl={}
    for key in ['model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj']:
        Whf,W0h=iter0(key); rec={}
        for nc in (4096,2048):
            for S_sim in (1,4):
                for P in (2,3):
                    t=time.time(); Wb=bcd_v65(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,vis[nc],gamma=0.20,P=P,K=32,S_sim=S_sim)
                    rec[f'Nc{nc}_S{S_sim}_P{P}']={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':round(time.time()-t,1)}
        abl[key]=rec; print('ABL',key,{k:(v['sqnr'],v['rms'],v['sec']) for k,v in rec.items()},flush=True)
    # select: fastest config within 0.15dB of exp63 refs on both ablation modules (refs: L1q27.535, L1down20.673)
    refs={'model.layers.1.self_attn.q_proj':27.535,'model.layers.1.mlp.down_proj':20.673}
    cands=[]
    for name in abl[list(abl.keys())[0]]:
        ok=all(abl[k][name]['sqnr']>=refs[k]-0.15 for k in abl)
        tot=sum(abl[k][name]['sec'] for k in abl)
        cands.append((0 if ok else 1,tot,name))
    cands.sort(); sel=cands[0][2]
    print('SELECTED',sel,cands,flush=True)
    # parse selected Nc/P/Ssim
    import re
    m=re.match(r'Nc(\d+)_S(\d+)_P(\d+)',sel); nc_sel,Ssel,Psel=int(m.group(1)),int(m.group(2)),int(m.group(3))
    vi=vis[nc_sel]
    stage1={}
    for key in keys9:
        Whf,W0h=iter0(key)
        t=time.time(); Wb=bcd_v65(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,vi,gamma=0.20,P=Psel,K=32,S_sim=Ssel)
        sec=round(time.time()-t,1)
        stage1[key]=dict(iter0_eval=metrics(Whf.to(DEV),W0h.to(DEV),Hev[key].float().to(DEV)),
                         bcd={**metrics(Whf.to(DEV),Wb,Hev[key].float().to(DEV)),'sec':sec})
        print('S1',key,stage1[key],flush=True)
    json.dump(dict(profile64=prof,recall=recalls,ablation=abl,selected=sel,stage1=stage1),open('../exp_opt65/results/diag65.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)

if __name__=='__main__': main()
