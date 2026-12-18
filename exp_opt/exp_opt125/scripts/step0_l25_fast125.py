"""exp125 Step0.3: L25 16GB fast-recipe bake-off on cal_long_qwen4.
Cached cal_long X_t25 / H_t and v123-prefix X_q25 / H_q; 4.0 bpw TB_circ spine P2B16;
compare F1_A1_Floor25 (0/228/28), F2_A2_Mix (51/126/79), F3_A1_Floor25_275 with
P2B16 vs P4aB16 on experts; hidden SQNR + save candidate layer files for J_proxy eval."""
import sys, os, json, time, math, gc, shutil, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from common125 import (EXP, WORK, RES, DEV, P2_GAMMAS, P4_GAMMAS, V123, make_codecs125, make_spine_codec,
    allocate_rates125, expected_expert_bytes, quantize_experts125, quantize_spine125,
    log as _log)
from stream123 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
    load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream, capture_stream_pass,
    blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4, prep_batch, BASE, LayerCapture)
from quant121 import compute_scores, expert_gdiag, expert_bytes_of, N_PRIOR_DEFAULT
from packed118 import layer_key_sets, load_base_keys, BASE_LAYER_EXPERTS, UPGRADE_UNIT, count_layer_tensor_bytes
from welq.quant.moe_quant import decode_U_batch, choose_blk, deterministic_signs

LSTAR=25; ltype='GDN'
XTS=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/stream_xt25')
XQS=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/stream_xq25_v123')
BUDGET16=296_847_640
LOG=RES/'step0_l25_recipes125.jsonl'

def log(rec):
    _log(rec,LOG)

def save_mem_cache(ms,path,nb):
    if path.exists(): shutil.rmtree(path)
    path.mkdir(parents=True,exist_ok=True)
    for bi in range(nb):
        lo_b,hi_b=ms.chunks[bi]
        (path/f'b{bi:03d}.lo').write_bytes(lo_b)
        (path/f'b{bi:03d}.hi').write_bytes(hi_b)
    (path/'DONE').write_text(str(nb))
def load_mem_cache(path,nb):
    assert (path/'DONE').read_text().strip()==str(nb)
    ms=MemStream()
    for bi in range(nb):
        ms.chunks[bi]=((path/f'b{bi:03d}.lo').read_bytes(),(path/f'b{bi:03d}.hi').read_bytes())
    return ms

@torch.no_grad()
def teacher_prefix(batches,base_model,ngram_bf,config,rotary,xt,chunk_tokens=300000):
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
            hs.append(emb_t.repeat(1,1,4).contiguous().to(torch.bfloat16)); del emb_t,emb_np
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

@torch.no_grad()
def make_hf_layer_from_candidate(cand_path,config,wm):
    ld=torch.load(str(cand_path),map_location='cpu',weights_only=False)
    from decode_v2_125 import decode_layer_state_v2
    sd=decode_layer_state_v2(ld,device=DEV); del ld
    from forensic119_lib import make_layer_from_sd
    layer,_=make_layer_from_sd(config,LSTAR,sd,None,wm,device=DEV)
    del sd; gc.collect(); torch.cuda.empty_cache()
    return layer

@torch.no_grad()
def score_hidden_layer(cand_layer,teacher_layer,xt,xq,batches,config,rotary):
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
    ap=argparse.ArgumentParser(); ap.add_argument('--no-hidden',action='store_true')
    ap.add_argument('--recipes',default='F1_P2,F1_P4,F2_P2,F2_P4,F3_P2')
    ap.add_argument('--append',action='store_true')
    args=ap.parse_args()
    if LOG.exists() and not args.append: LOG.unlink()
    t_all=time.time()
    batches=build_batches(); n_valid=sum(b['n_valid'] for b in batches)
    log(dict(kind='meta_l25_125',n_valid=n_valid,padded=sum(b['n_tokens'] for b in batches),
             batches=len(batches),budget16=BUDGET16,gpu=torch.cuda.get_device_name(0)))
    from qwen4_stream117 import Qwen4StreamModel
    base_model=Qwen4StreamModel(str(BASE),device=DEV,dtype=torch.bfloat16,max_layers=1)
    config,rotary=base_model.config,base_model.rotary_emb
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    ngram_bf=CalLongNgramBF16(device=DEV); ngram_nf=CalLongNgramNF4(device=DEV)
    # 1) teacher X_t25 disk stream + H_t
    if not (XTS.exists() and (XTS/'DONE').exists() and len(list(XTS.glob('b*.lo')))==len(batches)):
        if XTS.exists(): shutil.rmtree(XTS)
        xt=DiskStream(XTS,create=True,clear=True)
        t_pre=teacher_prefix(batches,base_model,ngram_bf,config,rotary,xt)
        (XTS/'DONE').write_text('1')
        log(dict(kind='prefix_t125',wall_s=t_pre,cached=False))
    else:
        log(dict(kind='prefix_t125',wall_s=0.0,cached=True))
    xt=DiskStream(XTS)
    lay_t=make_bf16_layer(base_model,LSTAR,None)
    t0=time.time()
    cap_t,_=capture_stream_pass(lay_t,xt,batches,config,rotary,ltype,output_stream=None,update=False,device=DEV,label='Ht L25')
    Ht_gu_raw,Ht_dn_raw,Hin_t,counts_t=cap_t.expert_means_gpu(n_valid)
    dense_t=cap_t.dense_means(n_valid); counts_t=np.asarray(counts_t,dtype=np.int64)
    cap_t.free_sums(); del cap_t; gc.collect(); torch.cuda.empty_cache()
    log(dict(kind='ht125',wall_s=round(time.time()-t0,1),counts_sum=int(counts_t.sum()),nonzero=int((counts_t>0).sum())))
    # 2) v123 prefix X_q25 stream (cached on disk)
    if not ((XQS/'DONE').exists() and (XQS/'DONE').read_text().strip()==str(len(batches))):
        xq=MemStream(); init_streams_from_embeddings(batches,disk_stream=None,mem_stream=xq,device=DEV)
        t0=time.time()
        for L in range(LSTAR):
            ld=torch.load(str(V123/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
            lay=make_packed_layer(L,ld,config,wm,ngram_module=ngram_nf if L==1 else None,device=DEV)
            run_layer_stream(lay,xq,batches,config,rotary,update=True,label=f'v123 L{L}',verbose=False)
            del lay,ld; gc.collect(); torch.cuda.empty_cache()
            if L%5==4: print('prefix125 L',L,'%.0fs'%(time.time()-t0),flush=True)
        t_pre=round(time.time()-t0,1); log(dict(kind='prefix_q125',wall_s=t_pre,cached=False))
        t_s=time.time(); save_mem_cache(xq,XQS,len(batches)); print('saved xq cache %.1fs'%(time.time()-t_s),flush=True)
    else:
        t0=time.time(); xq=load_mem_cache(XQS,len(batches)); print('loaded xq cache %.1fs'%(time.time()-t0),flush=True)
        log(dict(kind='prefix_q125',wall_s=round(time.time()-t0,1),cached=True))
    # 3) capture H_q on X_q
    tl=time.time()
    lay_q=make_bf16_layer(base_model,LSTAR,None)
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
    Hseq_gu=Ht_gu_raw.clone(); Hseq_dn=Ht_dn_raw.clone()
    blend_quant_into_ht(Hseq_gu,Hseq_dn,cap_q.hess,counts_t,counts_q)
    cap_q.free_sums(); del cap_q,Ht_gu_raw,Ht_dn_raw; gc.collect(); torch.cuda.empty_cache()
    Hin_seq=(0.8*Hin_q+0.2*Hin_t).float()
    dense_seq={k:(0.8*dense_q[k].float()+0.2*dense_t[k].float()).float() for k in dense_t}
    del dense_q,dense_t,Hin_q,Hin_t; gc.collect(); torch.cuda.empty_cache()
    gdiag=expert_gdiag(Hseq_dn,counts_t)
    log(dict(kind='hq125',wall_s=round(time.time()-tl,1),counts_sum=int(counts_q.sum()),gdiag=float(gdiag)))
    # 4) spine quantize 4.0 bpw TB_circ L8 P2B16
    ks=layer_key_sets(LSTAR,wm)
    base_spine=load_base_keys(LSTAR,ks['welq']+ks['int8']+ks['raw'])
    codec4=make_spine_codec(DEV)
    ts=time.time()
    spine_entries,spine_rms,spine_core,spine_recs=quantize_spine125(LSTAR,ltype,ks,dense_seq,base_spine,codec4,P2_GAMMAS)
    t_spine=time.time()-ts
    def ent_bytes(e):
        if e['kind']=='raw': return int(e['tensor'].numel()*e['tensor'].element_size())
        if e['kind']=='int8': return int(e['q'].numel()+e['scale'].numel()*e['scale'].element_size())
        return sum(int(e[f].numel()*e[f].element_size()) for f in ('packed','su','sv','Delta'))
    spine_bytes=sum(ent_bytes(e) for e in spine_entries.values())
    log(dict(kind='spine125_l25',wall_s=round(t_spine,2),core_s=spine_core,spine_bytes=int(spine_bytes),
             rms_mean=float(np.mean(spine_rms)),rms_max=float(np.max(spine_rms)),
             codec_L=int(codec4.L),gammas=list(P2_GAMMAS)))
    del base_spine,dense_seq; gc.collect(); torch.cuda.empty_cache()
    expert_budget=BUDGET16-spine_bytes
    U=int((expert_budget-BASE_LAYER_EXPERTS)//UPGRADE_UNIT)
    assert U>=256,(expert_budget,BASE_LAYER_EXPERTS,UPGRADE_UNIT,U)
    log(dict(kind='budget125_l25',budget16=BUDGET16,spine_bytes=int(spine_bytes),expert_budget=int(expert_budget),
             base_experts=int(BASE_LAYER_EXPERTS),upgrade_unit=int(UPGRADE_UNIT),U=U,
             slack=int(expert_budget-BASE_LAYER_EXPERTS-U*UPGRADE_UNIT)))
    # 5) scores + recipes
    Wgu=load_base_keys(LSTAR,['mlp.experts.gate_up_proj'])['mlp.experts.gate_up_proj'].contiguous()
    Wdn=load_base_keys(LSTAR,['mlp.experts.down_proj'])['mlp.experts.down_proj'].contiguous()
    scores=compute_scores(Hseq_gu,Hseq_dn,Wgu,Wdn,counts_t,Hin_seq,gdiag,DEV,n_prior=N_PRIOR_DEFAULT)
    codecs=make_codecs125(DEV)
    recipe_specs={
        'F1_P2':('F1_Floor25_TB',P2_GAMMAS,'P2B16'),
        'F1_P4':('F1_Floor25_TB',P4_GAMMAS,'P4aB16'),
        'F2_P2':('F2_A2_Mix_TB',P2_GAMMAS,'P2B16'),
        'F2_P4':('F2_A2_Mix_TB',P4_GAMMAS,'P4aB16'),
        'F3_P2':('F3_Floor25_275_TB',P2_GAMMAS,'P2B16'),
    }
    wanted=[x.strip() for x in args.recipes.split(',') if x.strip()]
    for tag in wanted:
        policy,gammas,gname=recipe_specs[tag]
        rates,counts,units=allocate_rates125(policy,U,scores,codecs)
        expected=expected_expert_bytes(rates,codecs)
        assert expected<=expert_budget,(tag,expected,expert_budget)
        t1=time.time()
        exp_out,rms_all,wall_q,recs,diags=quantize_experts125(
            LSTAR,Wgu,Wdn,rates,Hseq_gu,Hseq_dn,counts_t,Hin_seq,gdiag,codecs,DEV,
            gammas=gammas,n_prior=N_PRIOR_DEFAULT,batch=32,log_every=False)
        t_quant=round(time.time()-t1,2)
        eb=expert_bytes_of(exp_out)
        assert eb==expected,(tag,eb,expected)
        stored=spine_bytes+eb
        assert stored<=BUDGET16,(tag,stored,BUDGET16)
        all_rms=list(spine_rms)+list(rms_all)
        mean_rms=float(np.mean(all_rms)); max_rms=float(np.max(all_rms))
        meta=dict(type=ltype,budget=16,mia_l25_bytes=BUDGET16,stored_bytes=int(stored),spine_bytes=int(spine_bytes),
                  expert_bytes=int(eb),rates=[float(x) for x in rates],rate_counts=counts,
                  allocation=policy,gammas=list(gammas),gamma_tag=gname,
                  n_2_0=counts.get('2.0',0),n_2_5=counts.get('2.5',0),n_2_75=counts.get('2.75',0),n_3_0=counts.get('3.0',0),
                  units=int(units),n_prior=2048.0,tb_mode=2,wrap_steps=32,
                  mean_rms=mean_rms,max_rms=max_rms,bit_error=0.0,bit_error_max=0.0,
                  quant_wall_s=t_quant,expert_core_s=round(wall_q,2),spine_wall_s=round(t_spine,2),
                  gdiag=float(gdiag),cal_source='cal_long_qwen4',cal_valid_tokens=int(n_valid))
        cand={'format':'welq_v3_l25_125','layer':LSTAR,'type':ltype,'tensors':spine_entries,'experts':exp_out,'meta':meta}
        actual=count_layer_tensor_bytes(cand); assert actual==stored,(tag,actual,stored)
        path=WORK/f'l25_{tag}.pt'
        torch.save(cand,str(path))
        log(dict(kind='l25_quant125',tag=tag,policy=policy,gamma_tag=gname,gammas=list(gammas),
                 stored_bytes=int(stored),mia_budget=BUDGET16,slack=int(BUDGET16-stored),spine_bytes=int(spine_bytes),
                 expert_bytes=int(eb),rate_counts=counts,rates=[float(x) for x in rates],units=int(units),
                 mean_rms_pct=round(100*mean_rms,4),max_rms_pct=round(100*max_rms,4),bit_error=0.0,
                 quant_wall_s=t_quant,expert_core_s=round(wall_q,2),spine_wall_s=round(t_spine,2),
                 work_s=round(t_quant+t_spine,2),proj40_h=round((t_quant+t_spine)*40/3600.0,3),
                 cand_file=str(path.relative_to(ROOT))))
        del cand,exp_out; gc.collect(); torch.cuda.empty_cache()
        if not args.no_hidden:
            t2=time.time()
            lay_c=make_hf_layer_from_candidate(path,config,wm)
            sq,rms,wall_s=score_hidden_layer(lay_c,lay_t,xt,xq,batches,config,rotary)
            log(dict(kind='l25_sqnr125',tag=tag,sqnr_db=sq,hidden_rms_pct=rms,wall_s=wall_s))
            del lay_c; gc.collect(); torch.cuda.empty_cache()
    log(dict(kind='done_l25_125',wall_s=round(time.time()-t_all,1)))
if __name__=='__main__':
    main()
