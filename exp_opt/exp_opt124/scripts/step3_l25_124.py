"""exp124 Step3: isolated L25 12GB/16GB ablation on cal_long streams (v121/v123 fixed
prefixes, upgraded TB_circ high-L codecs, finer rate FineMix + Empirical-Bayes shrinkage,
Mia v2 L25 swap baselines, hidden SQNR + weight RMS + quant wall)."""
import sys, os, json, time, math, gc, shutil, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts', ROOT/'exp_opt/exp_opt124/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from stream123 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
    load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream, prep_batch,
    CalLongNgramBF16, CalLongNgramNF4, capture_stream_pass, quantize_spine_layer,
    V118, BASE, HC, EOS)
from quant121 import make_codecs_exp, expert_gdiag, expert_bytes_of, N_PRIOR_DEFAULT
from packed118 import layer_key_sets, load_base_keys, tensor_nbytes, to_packed_tensor
from welq.quant.moe_quant import quantize_welq_batch, decode_U_batch, choose_blk, deterministic_signs, GAM_R0
from welq.quant.codec import Col256Codec
from forensic119_lib import decode_layer_state_lowmem, make_layer_from_sd
from qwen4_stream117 import Qwen4StreamModel
EXP=ROOT/'exp_opt/exp_opt124'; WORK=EXP/'work'; RES=EXP/'results'; DEV='cuda:0'
VB='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
XTS=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/stream_xt25')
V121=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
V123=ROOT/'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123'
LSTAR=25; ltype='GDN'
P2_GAMMAS=(0.35,0.06)
UNIT=98304; B15=601096
BOX={1.5:(3,0,11),2.0:(4,0,12),2.25:(4,5,10),2.5:(5,0,10),2.75:(5,6,10),3.0:(6,0,10)}
BUDGETS={12:dict(mia_bytes=246515992, fixed=V121, tag='12'), 16:dict(mia_bytes=296847640, fixed=V123, tag='16')}
def log(rec):
    with open(RES/'step3_l25_124.jsonl','a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,sort_keys=True),flush=True)
def to_store(arr):
    if torch.is_tensor(arr): return arr.detach().cpu().contiguous()
    a=np.asarray(arr)
    if a.dtype in (np.uint16,np.uint32): return torch.from_numpy(np.ascontiguousarray(a))
    return to_packed_tensor(arr)
def codec_for(rate):
    k,k2,L=BOX[round(float(rate),2)]
    return Col256Codec(rate,L,n_lut=1024,device=DEV,build_dir=VB,tb_mode=2)
@torch.no_grad()
def teacher_prefix(batches, base_model, ngram_bf, config, rotary, xt, chunk_tokens=300000):
    arr=np.memmap(str(ROOT/'exp_opt/exp_opt118/work_repo/embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
    chunks=[]; cur=[]; curt=0
    for i,b in enumerate(batches):
        if cur and curt+b['n_tokens']>chunk_tokens: chunks.append(cur); cur=[]; curt=0
        cur.append(i); curt+=b['n_tokens']
    if cur: chunks.append(cur)
    t0=time.time()
    for ci,idxs in enumerate(chunks):
        tc=time.time(); hs=[]
        for bi in idxs:
            bm=batches[bi]; emb_np=np.asarray(arr[bm['ids'].numpy()]).copy()
            emb_t=torch.from_numpy(emb_np).view(torch.bfloat16).to(DEV)
            hs.append(emb_t.repeat(1,1,HC).contiguous().to(torch.bfloat16)); del emb_t,emb_np
        for L in range(LSTAR):
            lay=make_bf16_layer(base_model,L,ngram_bf if L==1 else None)
            for j,bi in enumerate(idxs):
                bm=batches[bi]; inp=prep_batch(bm,config,rotary,DEV)
                out=lay(hs[j],position_embeddings=inp['pos'],attention_mask=inp['comp'],
                        conv_mask=inp['conv'],cache=None,ple_input_ids=inp['ple_ids'])
                out=out.to(torch.bfloat16)
                if L==LSTAR-1: xt.store(bi,out); hs[j]=None
                else: hs[j]=out
                del inp,out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L==LSTAR-1 or (ci==0 and L%10==0):
                print('teacher prefix chunk',ci+1,'/',len(chunks),'L',L,'%.1fs'%(time.time()-tc),'tot %.0fs'%(time.time()-t0),flush=True)
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    return round(time.time()-t0,1)
def gateup_H_eff124(Hseq,ids,counts_t,H_layer_in,dev,n_prior=N_PRIOR_DEFAULT,w_vec=None):
    ids_t=torch.tensor(list(ids),dtype=torch.long,device=dev)
    Hm=Hseq[ids_t].to(dev,dtype=torch.float32)
    if w_vec is None:
        counts=torch.tensor([float(counts_t[i]) for i in ids],dtype=torch.float32,device=dev)
        w=(float(n_prior)/(counts+float(n_prior)))[:,None,None]
    else:
        w=w_vec.to(device=dev,dtype=torch.float32)[ids_t][:,None,None]
    Hl=H_layer_in.to(dev,dtype=torch.float32)
    H_eff=(1.0-w)*Hm + w*Hl[None]
    d=H_eff.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff=H_eff + (1e-6*d)[:,None,None]*torch.eye(H_eff.shape[-1],device=dev)[None]
    return H_eff.contiguous()
def down_H_eff124(Hseq,ids,counts_t,gdiag,dev):
    ids_t=torch.tensor(list(ids),dtype=torch.long,device=dev)
    counts=torch.tensor([max(float(counts_t[i]),1.0) for i in ids],dtype=torch.float32,device=dev)
    Hm=Hseq[ids_t].to(dev,dtype=torch.float32)
    floor=(float(gdiag)/counts)[:,None,None]
    H_eff=Hm + floor*torch.eye(Hm.shape[-1],device=dev)[None]
    d=H_eff.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff=H_eff + (2e-5*d)[:,None,None]*torch.eye(H_eff.shape[-1],device=dev)[None]
    return H_eff.contiguous()
def eb_weights(Hdn,counts_t):
    diag=Hdn.diagonal(dim1=-2,dim2=-1).float().cpu().numpy().astype(np.float64) # [256,512]
    counts=np.asarray(counts_t,dtype=np.float64)
    mean_e=diag.mean(1); var_w=diag.var(1)
    sigma2=var_w/np.maximum(counts,1.0)
    tau2=max(float(np.var(mean_e)-np.mean(sigma2)),1e-12)
    w=sigma2/(tau2+sigma2)
    w=np.clip(w,0.02,0.5).astype(np.float32)
    return torch.from_numpy(w), dict(w_min=float(w.min()),w_max=float(w.max()),w_mean=float(w.mean()),w_std=float(w.std()),
                                     tau2=tau2,sigma2_mean=float(sigma2.mean()))
@torch.no_grad()
def compute_scores124(Hgu,Hdn,Wgu,Wdn,counts_t,Hin_seq,gdiag,dev,w_vec=None):
    scores=np.zeros(256,dtype=np.float64); tot=max(float(sum(counts_t)),1.0)
    for b0 in range(0,256,32):
        ids=list(range(b0,min(256,b0+32)))
        Hg=gateup_H_eff124(Hgu,ids,counts_t,Hin_seq,dev,w_vec=w_vec)
        Wg=Wgu[ids].to(dev,dtype=torch.float32)
        eg=(torch.bmm(Wg,Hg)*Wg).sum(dim=(1,2)).cpu().numpy()
        Hd=down_H_eff124(Hdn,ids,counts_t,gdiag,dev)
        Wd=Wdn[ids].to(dev,dtype=torch.float32)
        ed=(torch.bmm(Wd,Hd)*Wd).sum(dim=(1,2)).cpu().numpy()
        for i,e in enumerate(ids): scores[e]=(float(counts_t[e])/tot)*float(eg[i]+ed[i])
        del Hg,Wg,Hd,Wd; torch.cuda.empty_cache()
    return scores
@torch.no_grad()
def quantize_experts124(L,Wgu,Wdn,rates,Hgu,Hdn,counts_t,Hin_seq,gdiag,codecs,dev,w_vec=None):
    out={'gateup':{},'down':{}}; rms_all=[]; wall_q=0.0; recs=[]
    rates_u=sorted(set(round(float(r),2) for r in rates))
    for rate in rates_u:
        sub=[e for e in range(256) if abs(rates[e]-rate)<1e-9]
        codec=codecs[rate]; k0,k1,Lc=codec.k0,codec.k1,codec.L
        for direction in ('gateup','down'):
            M,N=(1024,2048) if direction=='gateup' else (2048,512)
            pk_l=[]; su_l=[]; sv_l=[]; de_l=[]
            bs=32
            for b0 in range(0,len(sub),bs):
                ids=sub[b0:b0+bs]; E=len(ids)
                if direction=='gateup': Heff=gateup_H_eff124(Hgu,ids,counts_t,Hin_seq,dev,w_vec=w_vec).contiguous(); Wb=Wgu[ids].to(device=dev,dtype=torch.float32)
                else: Heff=down_H_eff124(Hdn,ids,counts_t,gdiag,dev).contiguous(); Wb=Wdn[ids].to(device=dev,dtype=torch.float32)
                t1=time.time()
                r=quantize_welq_batch(Wb,Heff,bpw=rate,n_lut=1024,mult=1.04,codec=codec,
                    blk=2048 if direction=='gateup' else 512,blk_out=128,p_bal=1.0,su_mode='blend05',gammas=GAM_R0)
                st=r['stats']; assert st['bit_error_max']==0.0
                wall_q+=time.time()-t1
                pk_l.append(to_store(r['packed'])); su_l.append(r['su'].contiguous().cpu())
                sv_l.append(r['sv'].contiguous().cpu()); de_l.append(torch.tensor(st['Delta'],dtype=torch.float32))
                rms_all.extend([float(x) for x in st['rms']])
                del Heff,Wb,r; gc.collect(); torch.cuda.empty_cache()
            grp={'expert_ids':list(sub),'packed':torch.cat(pk_l,dim=0).contiguous(),'su':torch.cat(su_l,dim=0).contiguous(),
                 'sv':torch.cat(sv_l,dim=0).contiguous(),'Delta':torch.cat(de_l,dim=0).contiguous(),
                 'k':int(k0),'k_alt':int(k1),'L':int(Lc),'n_lut':1024,'bpw':float(rate),'M':M,'N':N,
                 'tb_mode':2,'v2':True}
            out[direction][str(rate)]=grp
            del pk_l,su_l,sv_l,de_l; torch.cuda.empty_cache()
    return out,rms_all,round(wall_q,2),recs
def expert_bytes_v2(out):
    tot=0
    for d in ('gateup','down'):
        for g in out[d].values():
            for f in ('packed','su','sv','Delta'): tot+=tensor_nbytes(g[f])
    return int(tot)
def allocate_finemix(scores,expert_budget):
    max_steps=(int(expert_budget)-256*B15)//UNIT
    assert 0<=max_steps<=1536,(max_steps,expert_budget)
    order=sorted(range(256),key=lambda e:(float(scores[e]),-e),reverse=True)
    n15=51; demote=set(order[-n15:])
    rates=[2.0]*256; steps=[2]*256
    for e in demote: rates[e]=1.5; steps[e]=0
    remaining=max_steps-sum(steps)
    assert remaining>=0,(max_steps,sum(steps))
    added=0
    while remaining>0:
        best=None
        for e in order:
            if e in demote: continue
            st=int(round((rates[e]-1.5)/0.25))
            if st>=6: continue
            pr=float(scores[e])*(0.55**(st-2))
            if best is None or pr>best[0]: best=(pr,e)
        if best is None: break
        e=best[1]; rates[e]=round(rates[e]+0.25,2); remaining-=1; added+=1
    # validate step patterns
    for r in rates: assert round(r,2) in (1.5,2.0,2.25,2.5,2.75,3.0), r
    steps_total=sum(int(round((r-1.5)/0.25)) for r in rates)
    assert steps_total<=max_steps
    return rates, dict(n15_demoted=n15,max_steps=int(max_steps),steps_used=int(steps_total),steps_added=int(added),
                       rate_counts={str(r):sum(1 for x in rates if abs(x-r)<1e-9) for r in (1.5,2.0,2.25,2.5,2.75,3.0)})
def build_v2_meta(**kw): return kw
def save_mem_cache(ms, path, nb):
    if path.exists(): shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    for bi in range(nb):
        lo_b,hi_b=ms.chunks[bi]
        (path/f'b{bi:03d}.lo').write_bytes(lo_b)
        (path/f'b{bi:03d}.hi').write_bytes(hi_b)
    (path/'DONE').write_text(str(nb))
def load_mem_cache(path, nb):
    assert (path/'DONE').read_text().strip()==str(nb),(path,nb)
    ms=MemStream()
    for bi in range(nb):
        ms.chunks[bi]=((path/f'b{bi:03d}.lo').read_bytes(),(path/f'b{bi:03d}.hi').read_bytes())
    return ms
@torch.no_grad()
def make_hf_layer_from_candidate(cand_path,config,wm):
    ld=torch.load(str(cand_path),map_location='cpu',weights_only=False)
    from decode_v2_124 import decode_layer_state_v2
    sd=decode_layer_state_v2(ld,device=DEV); del ld
    layer,_=make_layer_from_sd(config,LSTAR,sd,None,wm,device=DEV)
    del sd; gc.collect(); torch.cuda.empty_cache()
    return layer
@torch.no_grad()
def score_hidden_layer(cand_layer, teacher_layer, xt, xq, batches, config, rotary):
    sig=0.0; err=0.0; t0=time.time()
    for bi,bm in enumerate(batches):
        hq=load_hidden_gpu(xq,bi,DEV).reshape(bm['B'],bm['Tmax'],8192)
        ht=load_hidden_gpu(xt,bi,DEV).reshape(bm['B'],bm['Tmax'],8192)
        inp=prep_batch(bm,config,rotary,DEV)
        oc=cand_layer(hq,position_embeddings=inp['pos'],attention_mask=inp['comp'],conv_mask=inp['conv'],
                      cache=None,ple_input_ids=inp['ple_ids']).float()
        ot=teacher_layer(ht,position_embeddings=inp['pos'],attention_mask=inp['comp'],conv_mask=inp['conv'],
                         cache=None,ple_input_ids=inp['ple_ids']).float()
        sig+=float((ot*ot).sum()); err+=float(((oc-ot).square()).sum())
        del hq,ht,inp,oc,ot
        if (bi+1)%40==0: print('  sqnr batch',bi+1,'/',len(batches),'%.1fs'%(time.time()-t0),flush=True)
    sqnr=10.0*math.log10(sig/max(err,1e-30)); rms=100.0*math.sqrt(err/max(sig,1e-30))
    return round(sqnr,4),round(rms,4),round(time.time()-t0,1)
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--skip-prefix',action='store_true'); args=ap.parse_args()
    t_all=time.time(); lp=RES/'step3_l25_124.jsonl'
    done_budgets=set()
    if lp.exists():
        for line in open(lp):
            if line.strip():
                try: rec=json.loads(line)
                except Exception: continue
                if rec.get('kind')=='l25_budget_done124': done_budgets.add(int(rec['budget']))
        if not done_budgets: lp.unlink()
    batches=build_batches(); n_valid=sum(b['n_valid'] for b in batches)
    base_model=Qwen4StreamModel(str(BASE),device=DEV,dtype=torch.bfloat16,max_layers=1)
    config,rotary=base_model.config,base_model.rotary_emb
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    ngram_bf=CalLongNgramBF16(device=DEV); ngram_nf=CalLongNgramNF4(device=DEV)
    log(dict(kind='meta_l25_124',n_valid=n_valid,padded=sum(b['n_tokens'] for b in batches),batches=len(batches),gpu=torch.cuda.get_device_name(0)))
    # 1) teacher prefix X_t25 + H_t/dense_t
    if not (XTS.exists() and (XTS/'b000.lo').exists()):
        xt=DiskStream(XTS,create=True,clear=True)
        t_pre=teacher_prefix(batches,base_model,ngram_bf,config,rotary,xt)
        log(dict(kind='prefix_t124',wall_s=t_pre))
    xt=DiskStream(XTS)
    lay_t=make_bf16_layer(base_model,LSTAR,None)
    t0=time.time()
    cap_t,t_ht=capture_stream_pass(lay_t,xt,batches,config,rotary,ltype,output_stream=None,update=False,device=DEV,label='Ht L25')
    Ht_gu_raw,Ht_dn_raw,Hin_t,counts_t=cap_t.expert_means_gpu(n_valid)
    dense_t={k:v.detach().clip(min=-1e4,max=1e4) if False else v for k,v in cap_t.dense_means(n_valid).items()}
    counts_t=np.asarray(counts_t,dtype=np.int64)
    cap_t.free_sums(); del cap_t
    # keep raw H_t fp16 on GPU from now on (cold kept in Ht_gu_raw/Ht_dn_raw; zero-out no)
    log(dict(kind='ht124',wall_s=round(time.time()-t0,1),counts_sum=int(counts_t.sum()),counts_nonzero=int((counts_t>0).sum()),
             dense_keys=sorted(dense_t.keys())))
    # also keep teacher layer loaded for hidden SQNR
    codec4=Col256Codec(4.0,9,n_lut=1024,device=DEV,build_dir=VB,tb_mode=2)
    codecs={}
    for r in (1.5,2.0,2.25,2.5,2.75,3.0):
        codecs[r]=Col256Codec(r,BOX[r][2],n_lut=1024,device=DEV,build_dir=VB,tb_mode=2)
    ks=layer_key_sets(LSTAR,wm)
    for budget in (12,16):
        BUD=BUDGETS[budget]; fixed=BUD['fixed']; tag=BUD['tag']; budget_bytes=int(BUD['mia_bytes'])
        if budget in done_budgets:
            print('================ SKIP COMPLETED BUDGET',budget,'================',flush=True)
            continue
        print('================ BUDGET',budget,budget_bytes,'================',flush=True)
        # teacher raw H_t copy for blend (keep raw on GPU); use fresh Hseq
        Hseq_gu=Ht_gu_raw.clone(); Hseq_dn=Ht_dn_raw.clone()
        xq_cache=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work')/f'stream_xq25_{budget}'
        cache_done=(xq_cache/'DONE')
        if cache_done.exists() and cache_done.read_text().strip()==str(len(batches)):
            print('loading cached xq stream',budget,flush=True)
            xq=load_mem_cache(xq_cache,len(batches))
            t_pre=0.0; log(dict(kind='prefix_q124',budget=budget,wall_s=t_pre,cached=True))
        else:
            xq=MemStream(); init_streams_from_embeddings(batches,disk_stream=None,mem_stream=xq,device=DEV)
            t0=time.time()
            for L in range(LSTAR):
                ld=torch.load(str(fixed/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
                lay=make_packed_layer(L,ld,config,wm,ngram_module=ngram_nf if L==1 else None,device=DEV)
                run_layer_stream(lay,xq,batches,config,rotary,update=True,label=f'v{tag} L{L}',verbose=False)
                del lay,ld; gc.collect(); torch.cuda.empty_cache()
                if L%5==4: print(f'prefix{budget} L',L,'%.0fs'%(time.time()-t0),flush=True)
            t_pre=round(time.time()-t0,1); log(dict(kind='prefix_q124',budget=budget,wall_s=t_pre))
            print('saving xq cache',budget,'...',flush=True)
            t_save=time.time(); save_mem_cache(xq,xq_cache,len(batches))
            print('saved xq cache',budget,'%.1fs'%(time.time()-t_save),flush=True)
        # capture H_q + dense_q on X_q prefix
        tl=time.time()
        lay_q=make_bf16_layer(base_model,LSTAR,None)
        cap_q=LayerCapture(lay_q,device=DEV,layer_type=ltype) if False else None
        from stream123 import LayerCapture
        cap_q=LayerCapture(lay_q,device=DEV,layer_type=ltype); cap_q.attach()
        for bi,bm in enumerate(batches):
            h=load_hidden_gpu(xq,bi,DEV).reshape(bm['B'],bm['Tmax'],8192)
            valid=bm['valid'].to(DEV); cap_q.set_valid(valid)
            inp=prep_batch(bm,config,rotary,DEV)
            out=lay_q(h,position_embeddings=inp['pos'],attention_mask=inp['comp'],conv_mask=inp['conv'],
                      cache=None,ple_input_ids=inp['ple_ids'])
            del h,out,inp,valid
            if (bi+1)%40==0: print('Hq prefix batch',bi+1,'%.1fs'%(time.time()-tl),flush=True)
        cap_q.detach(); del lay_q
        dense_q=cap_q.dense_means(n_valid); counts_q=cap_q.counts()
        Hin_q=(cap_q.hess.H_layer_in/float(n_valid)).float()
        from stream123 import blend_quant_into_ht
        blend_quant_into_ht(Hseq_gu,Hseq_dn,cap_q.hess,counts_t,counts_q)
        cap_q.free_sums(); del cap_q; gc.collect(); torch.cuda.empty_cache()
        Hin_seq=(0.8*Hin_q+0.2*Hin_t).float()
        dense_seq={k:(0.8*dense_q[k].float()+0.2*dense_t[k].float()).float() for k in dense_t}
        del dense_q; gc.collect(); torch.cuda.empty_cache()
        gdiag=expert_gdiag(Hseq_dn,counts_t)
        w_vec,eb_stats=eb_weights(Hseq_dn,counts_t)
        log(dict(kind='hq124',budget=budget,wall_s=round(time.time()-tl,1),counts_sum=int(counts_q.sum()),
                 hq_ht_gu_rel=None,gdiag=float(gdiag),eb=eb_stats))
        # load base tensors / experts
        base_all=load_base_keys(LSTAR,ks['welq']+ks['int8']+ks['raw'])
        base_spine=base_all
        Wgu=load_base_keys(LSTAR,['mlp.experts.gate_up_proj'])['mlp.experts.gate_up_proj'].contiguous()
        Wdn=load_base_keys(LSTAR,['mlp.experts.down_proj'])['mlp.experts.down_proj'].contiguous()
        # spine quantize upgraded TB L9 4.0
        t0=time.time()
        spine_entries,spine_rms,spine_core,spine_recs=quantize_spine_layer(LSTAR,ltype,ks,dense_seq,base_spine,codec4,P2_GAMMAS)
        for rel,e in spine_entries.items():
            if e['kind']=='welq': e['v2']=True; e['tb_mode']=2; e['k_alt']=0
        t_spine=time.time()-t0
        def ent_bytes(e):
            if e['kind']=='raw': return tensor_nbytes(e['tensor'])
            if e['kind']=='int8': return tensor_nbytes(e['q'])+tensor_nbytes(e['scale'])
            return sum(tensor_nbytes(e[f]) for f in ('packed','su','sv','Delta'))
        spine_bytes=sum(ent_bytes(e) for e in spine_entries.values())
        log(dict(kind='spine_l25_124',budget=budget,spine_bytes=int(spine_bytes),wall_s=round(t_spine,2),
                 core_s=spine_core,rms_mean=float(np.mean(spine_rms)),rms_max=float(np.max(spine_rms))))
        del base_all; gc.collect(); torch.cuda.empty_cache()
        # baseline rates from fixed layer 25
        ld_base=torch.load(str(fixed/'layer_25.pt'),map_location='cpu',weights_only=False)
        base_rates=[float(x) for x in ld_base['meta']['rates']]
        base_spine_bytes=int(ld_base['meta']['spine_bytes'])
        base_stored=int(ld_base['meta']['stored_bytes'])
        base_mean_rms=100*float(ld_base['meta']['mean_rms']); base_max_rms=100*float(ld_base['meta']['max_rms'])
        del ld_base
        expert_budget=budget_bytes-spine_bytes
        assert expert_budget>0
        scores=compute_scores124(Hseq_gu,Hseq_dn,Wgu,Wdn,counts_t,Hin_seq,gdiag,DEV,w_vec=w_vec)
        def pair_bytes_rate(rate):
            codec=codecs[round(float(rate),2)]
            tot=0
            for M_,N_ in ((1024,2048),(2048,512)):
                nt_=M_//256; nc_=N_//8
                if codec.k1>0:
                    pb=nt_*nc_*32*int(codec.c['lane_words'])*2
                else:
                    pb=nt_*nc_*32*int(codec.k)*4
                tot+=pb+(M_+N_)*2+4
            return int(tot)
        def expected_expert_bytes(rates_):
            tot=0
            for r_ in sorted(set(round(float(x),2) for x in rates_)):
                cnt=sum(1 for x in rates_ if abs(float(x)-r_)<1e-9)
                tot+=cnt*pair_bytes_rate(r_)
            return int(tot)
        # compute candidate A: CodecOnly (fixed n_prior=2048, minimal lowest-score rate
        # demotion only if fixed baseline rates exceed the Mia L25 byte ceiling)
        rates_c=[round(float(x),2) for x in base_rates]
        expected_c=expected_expert_bytes(rates_c)
        demoted_units=0; demoted_info=[]
        while expected_c>expert_budget:
            cand=[e for e,r in enumerate(rates_c) if r>2.0+1e-9]
            assert cand,(budget,'CodecOnly cannot fit',expected_c,expert_budget)
            e=min(cand,key=lambda ee:(float(scores[ee]),ee))
            old=rates_c[e]; new=round(old-0.5,2)
            assert new in BOX,(old,new)
            saved=pair_bytes_rate(old)-pair_bytes_rate(new)
            assert saved==2*UNIT,(old,new,saved,2*UNIT)
            rates_c[e]=new; expected_c-=saved; demoted_units+=1
            demoted_info.append([int(e),float(old),float(new)])
        assert expected_c<=expert_budget,(expected_c,expert_budget)
        if demoted_units:
            print(f'CodecOnly budget{tag} demoted {demoted_units} half-bpw units: {demoted_info}',flush=True)
        t1=time.time()
        exp_c, rms_c, core_c, _ = quantize_experts124(LSTAR,Wgu,Wdn,rates_c,Hseq_gu,Hseq_dn,counts_t,Hin_seq,gdiag,codecs,DEV,w_vec=None)
        eb_c=expert_bytes_v2(exp_c); stored_c=spine_bytes+eb_c
        assert eb_c==expected_c,(budget,eb_c,expected_c)
        assert eb_c<=expert_budget,(budget,eb_c,expert_budget)
        assert stored_c<=budget_bytes and stored_c<=BUD['mia_bytes']
        rc_c={str(r):sum(1 for x in rates_c if abs(x-r)<1e-9) for r in (1.5,2.0,2.25,2.5,2.75,3.0)}
        meta_c=dict(type=ltype,budget=budget,mia_l25_bytes=budget_bytes,stored_bytes=int(stored_c),spine_bytes=int(spine_bytes),
                    expert_bytes=int(eb_c),rates=rates_c,allocation='CodecOnly',n_prior=2048.0,demoted_units=demoted_units,demoted_info=demoted_info,
                    tb_mode=2,codec_box={str(k):BOX[k] for k in BOX},
                    n_1_5=sum(1 for r in rates_c if abs(r-1.5)<1e-9),n_2_0=sum(1 for r in rates_c if abs(r-2.0)<1e-9),
                    n_2_25=sum(1 for r in rates_c if abs(r-2.25)<1e-9),n_2_5=sum(1 for r in rates_c if abs(r-2.5)<1e-9),
                    n_2_75=sum(1 for r in rates_c if abs(r-2.75)<1e-9),n_3_0=sum(1 for r in rates_c if abs(r-3.0)<1e-9),
                    rate_counts=rc_c,
                    mean_rms=float(np.mean(spine_rms+rms_c)),max_rms=float(np.max(spine_rms+rms_c)),
                    bit_error_max=0.0,bit_error=0.0,expert_core_s=core_c,spine_wall_s=round(t_spine,2),
                    expert_wall_s=round(time.time()-t1,2),gdiag=float(gdiag),eb=None)
        cand_c={'format':'welq_v2_l25_124','layer':LSTAR,'type':ltype,'tensors':spine_entries,'experts':exp_c,'meta':meta_c}
        path_c=WORK/f'cand_{tag}_CodecOnly.pt'; torch.save(cand_c,str(path_c))
        t_c=round(time.time()-t1,2)
        log(dict(kind='l25_quant124',budget=budget,tag='CodecOnly',stored_bytes=int(stored_c),budget_bytes=budget_bytes,
                 slack=budget_bytes-int(stored_c),spine_bytes=int(spine_bytes),expert_bytes=int(eb_c),
                 rate_counts=rc_c,n15=meta_c['n_1_5'],n20=meta_c['n_2_0'],n225=meta_c['n_2_25'],n25=meta_c['n_2_5'],n275=meta_c['n_2_75'],n30=meta_c['n_3_0'],
                 demoted_units=demoted_units,demoted_info=demoted_info,
                 mean_rms_pct=round(100*meta_c['mean_rms'],4),max_rms_pct=round(100*meta_c['max_rms'],4),
                 quant_wall_s=t_c,expert_core_s=core_c,spine_wall_s=round(t_spine,2),cand_file=str(path_c)))
        del exp_c,cand_c; gc.collect(); torch.cuda.empty_cache()
        # candidate B: FineMix + EB
        rates_f,alloc=allocate_finemix(scores,expert_budget)
        expected_f=expected_expert_bytes(rates_f)
        assert expected_f<=expert_budget,(budget,expected_f,expert_budget,alloc)
        t1=time.time()
        exp_f, rms_f, core_f, _ = quantize_experts124(LSTAR,Wgu,Wdn,rates_f,Hseq_gu,Hseq_dn,counts_t,Hin_seq,gdiag,codecs,DEV,w_vec=w_vec)
        eb_f=expert_bytes_v2(exp_f); stored_f=spine_bytes+eb_f
        assert eb_f==expected_f,(budget,eb_f,expected_f)
        assert eb_f<=expert_budget,(budget,eb_f,expert_budget)
        assert stored_f<=budget_bytes and stored_f<=BUD['mia_bytes']
        meta_f=dict(type=ltype,budget=budget,mia_l25_bytes=budget_bytes,stored_bytes=int(stored_f),spine_bytes=int(spine_bytes),
                    expert_bytes=int(eb_f),rates=rates_f,allocation='FineMix_EB',n_prior=None,
                    tb_mode=2,codec_box={str(k):BOX[k] for k in BOX},
                    n_1_5=sum(1 for r in rates_f if abs(r-1.5)<1e-9),n_2_0=sum(1 for r in rates_f if abs(r-2.0)<1e-9),
                    n_2_25=sum(1 for r in rates_f if abs(r-2.25)<1e-9),n_2_5=sum(1 for r in rates_f if abs(r-2.5)<1e-9),
                    n_2_75=sum(1 for r in rates_f if abs(r-2.75)<1e-9),n_3_0=sum(1 for r in rates_f if abs(r-3.0)<1e-9),
                    rate_counts=alloc['rate_counts'],eb_stats=eb_stats,w_min=eb_stats['w_min'],w_max=eb_stats['w_max'],w_mean=eb_stats['w_mean'],
                    mean_rms=float(np.mean(spine_rms+rms_f)),max_rms=float(np.max(spine_rms+rms_f)),
                    bit_error_max=0.0,bit_error=0.0,expert_core_s=core_f,spine_wall_s=round(t_spine,2),
                    expert_wall_s=round(time.time()-t1,2),gdiag=float(gdiag))
        cand_f={'format':'welq_v2_l25_124','layer':LSTAR,'type':ltype,'tensors':spine_entries,'experts':exp_f,'meta':meta_f}
        path_f=WORK/f'cand_{tag}_FineMix.pt'; torch.save(cand_f,str(path_f))
        t_f=round(time.time()-t1,2)
        log(dict(kind='l25_quant124',budget=budget,tag='FineMix',stored_bytes=int(stored_f),budget_bytes=budget_bytes,
                 slack=budget_bytes-int(stored_f),spine_bytes=int(spine_bytes),expert_bytes=int(eb_f),
                 rate_counts=alloc['rate_counts'],n15=meta_f['n_1_5'],n20=meta_f['n_2_0'],n225=meta_f['n_2_25'],n25=meta_f['n_2_5'],n275=meta_f['n_2_75'],n30=meta_f['n_3_0'],
                 mean_rms_pct=round(100*meta_f['mean_rms'],4),max_rms_pct=round(100*meta_f['max_rms'],4),
                 quant_wall_s=t_f,expert_core_s=core_f,spine_wall_s=round(t_spine,2),
                 eb_stats=eb_stats,alloc=alloc,cand_file=str(path_f)))
        del exp_f,cand_f,scores,rates_f; gc.collect(); torch.cuda.empty_cache()
        # ---- hidden SQNR for baseline, CodecOnly, FineMix, Mia L25 ----
        def score_with(cand_layer,label):
            t0=time.time(); sq,rms,w=score_hidden_layer(cand_layer,lay_t,xt,xq,batches,config,rotary)
            log(dict(kind='l25_sqnr124',budget=budget,tag=label,sqnr_db=sq,rms_pct=rms,wall_s=w))
            return sq,rms
        # baseline fixed layer25
        ld_b=torch.load(str(fixed/'layer_25.pt'),map_location='cpu',weights_only=False)
        sd_b=decode_layer_state_lowmem(ld_b,device=DEV,exp_bs=8); del ld_b
        lay_b,_=make_layer_from_sd(config,LSTAR,sd_b,None,wm,device=DEV); del sd_b; gc.collect(); torch.cuda.empty_cache()
        sq_b,rms_b=score_with(lay_b,'baseline_'+tag)
        del lay_b; gc.collect(); torch.cuda.empty_cache()
        log(dict(kind='l25_baseline124',budget=budget,tag='baseline_'+tag,stored_bytes=int(base_stored),spine_bytes=int(base_spine_bytes),
                 mean_rms_pct=round(base_mean_rms,4),max_rms_pct=round(base_max_rms,4),sqnr_db=sq_b,hidden_rms_pct=rms_b))
        for tag2,path2 in (('CodecOnly',path_c),('FineMix',path_f)):
            lay_c=make_hf_layer_from_candidate(path2,config,wm)
            score_with(lay_c,tag2)
            del lay_c; gc.collect(); torch.cuda.empty_cache()
        mia_path=Path(f'/dev/shm/mia_v2_{budget}gb_L25_sd.pt')
        if mia_path.exists():
            sd_m=torch.load(str(mia_path),map_location='cpu',weights_only=False)
            # weight RMS vs base BF16 weights
            rms_list=[]
            for rel in [r for r in ks['welq'] if r in sd_m]:
                w0=load_base_keys(LSTAR,[rel])[rel].float(); wm_t=sd_m[rel].float()
                rms_list.append(float((wm_t-w0).square().sum().sqrt()/w0.square().sum().sqrt().clamp_min(1e-30)))
            # experts RMS per direction (skip heavy per-expert; aggregate plus per-expert approximate) compute full tensor difference RMS
            gu_b=Wgu.float(); gu_m=sd_m['mlp.experts.gate_up_proj'].float(); dn_b=Wdn.float(); dn_m=sd_m['mlp.experts.down_proj'].float()
            rms_list.append(float((gu_m-gu_b).square().sum().sqrt()/gu_b.square().sum().sqrt().clamp_min(1e-30)))
            rms_list.append(float((dn_m-dn_b).square().sum().sqrt()/dn_b.square().sum().sqrt().clamp_min(1e-30)))
            del gu_b,gu_m,dn_b,dn_m; gc.collect(); torch.cuda.empty_cache()
            lay_m,_=make_layer_from_sd(config,LSTAR,sd_m,None,wm,device=DEV); del sd_m; gc.collect(); torch.cuda.empty_cache()
            sq_m,rms_m=score_with(lay_m,'Mia_v2_'+tag)
            del lay_m; gc.collect(); torch.cuda.empty_cache()
            log(dict(kind='l25_mia124',budget=budget,tag='Mia_v2_'+tag,stored_bytes=int(BUD['mia_bytes']),mean_rms_pct=round(100*float(np.mean(rms_list)),4),
                     max_rms_pct=round(100*float(np.max(rms_list)),4),sqnr_db=sq_m,hidden_rms_pct=rms_m,note='eas_mia_bytes'))
        else:
            print('MISSING mia sd',mia_path,flush=True)
        del Hseq_gu,Hseq_dn,xq,dense_seq,Hin_seq,Wgu,Wdn,spine_entries
        gc.collect(); torch.cuda.empty_cache()
        try:
            if xq_cache.exists(): shutil.rmtree(xq_cache)
        except Exception as e:
            print('cache cleanup warn',xq_cache,e,flush=True)
        log(dict(kind='l25_budget_done124',budget=budget,wall_s=round(time.time()-t0,1)))
    shutil.rmtree(XTS,ignore_errors=True)
    log(dict(kind='done_l25_124',wall_s=round(time.time()-t_all,1)))
if __name__=='__main__': main()
