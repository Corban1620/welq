"""exp123 Step0: L25 16GB allocation pre-flight (A1_Unif25_plus_30 vs A2_OptMix_20_25_30).
Uses cal_long_qwen4 (1,047,890 valid tokens): teacher prefix L0-24 -> H_t at L25;
v118 packed prefix L0-24 -> H_q at L25; H_seq=0.8H_q+0.2H_t; real V2-Col256
P4aB16/blend05 expert re-quantization at naive/v3 budgets; hidden SQNR at L25.
Saves candidate layer files + proof checkpoint dirs for Agentic/smoke KL eval."""
from __future__ import annotations
import sys, os, json, time, math, gc, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
          ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts']:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import numpy as np, torch
from stream121 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
                       load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream,
                       HessCapture, blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       V118, BASE, HC, EOS, prep_batch)
from quant121 import (make_codecs_exp, expert_gdiag, compute_scores, quantize_experts,
                      expert_bytes_of, N_PRIOR_DEFAULT)
from packed118 import load_base_keys, BASE_LAYER_EXPERTS, UPGRADE_UNIT, count_layer_tensor_bytes
from welq.quant.moe_quant import GAM_R0

EXP = ROOT/'exp_opt/exp_opt123'; WORK = EXP/'work'; RES = EXP/'results'
V118 = ROOT/'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
LSTAR = 25
EXPKEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']

def log(msg, **kw):
    print('[preflight123]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)

@torch.no_grad()
def teacher_prefix_capture_chunked(Lstar, batches, base_model, ngram_bf, config, rotary, xt, dev='cuda:0',
                                   chunk_tokens=300000):
    from stream121 import ROOT as SROOT
    arr = np.memmap(str(SROOT/'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16, mode='r',
                    shape=(248320, 2048))
    chunks=[]; cur=[]; curt=0
    for i,b in enumerate(batches):
        if cur and curt + b['n_tokens'] > chunk_tokens:
            chunks.append(cur); cur=[]; curt=0
        cur.append(i); curt += b['n_tokens']
    if cur: chunks.append(cur)
    t0=time.time()
    for ci,idxs in enumerate(chunks):
        tc=time.time(); hs=[]
        for bi in idxs:
            bm=batches[bi]
            emb_np=np.asarray(arr[bm['ids'].numpy()]).copy()
            emb_t=torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
            hs.append(emb_t.repeat(1,1,HC).contiguous().to(torch.bfloat16))
            del emb_t, emb_np
        for L in range(Lstar):
            lay=make_bf16_layer(base_model,L,ngram_bf if L==1 else None)
            for j,bi in enumerate(idxs):
                bm=batches[bi]; inp=prep_batch(bm,config,rotary,dev)
                out=lay(hs[j],position_embeddings=inp['pos'],attention_mask=inp['comp'],
                        conv_mask=inp['conv'],cache=None,ple_input_ids=inp['ple_ids'])
                out=out.to(torch.bfloat16)
                if L==Lstar-1:
                    xt.store(bi,out); hs[j]=None
                else:
                    hs[j]=out
                del inp,out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L==Lstar-1 or (ci==0 and L%5==0):
                log(f'teacher prefix chunk {ci+1}/{len(chunks)} L{L}', chunk_s=round(time.time()-tc,1),
                    total_s=round(time.time()-t0,0))
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    n_valid=sum(b['n_valid'] for b in batches)
    log('teacher X_t(L*) disk stream built; capturing H_t', L=Lstar, wall_s=round(time.time()-t0,1))
    acc=HessCapture(device=dev)
    lay=make_bf16_layer(base_model,Lstar,None)
    acc.attach(lay)
    for bi,bm in enumerate(batches):
        h=load_hidden_gpu(xt,bi,dev).reshape(bm['B'],bm['Tmax'],8192)
        inp=prep_batch(bm,config,rotary,dev)
        lay.mlp.experts._valid_t=bm['valid'].to(dev)
        out=lay(h,position_embeddings=inp['pos'],attention_mask=inp['comp'],
                conv_mask=inp['conv'],cache=None,ple_input_ids=inp['ple_ids'])
        del h,out,inp
        if (bi+1)%40==0:
            log(f'H_t capture batch {bi+1}/{len(batches)}', total_s=round(time.time()-t0,0))
    acc.detach(); del lay
    Ht_gu,Ht_dn,Hin_t,counts_t=acc.finish_means_gpu(n_valid)
    acc.free_sums(); del acc; gc.collect(); torch.cuda.empty_cache()
    return Ht_gu,Ht_dn,Hin_t,counts_t,round(time.time()-t0,1)

@torch.no_grad()
def main():
    t_all=time.time(); dev='cuda:0'
    batches=build_batches(); n_valid=sum(b['n_valid'] for b in batches)
    log('cal_long batches', n_batches=len(batches), valid=n_valid,
        padded=sum(b['n_tokens'] for b in batches))
    # L25 16GB budget from metadata audit
    metas=[json.loads(l) for l in open(RES/'step0_mia_meta123.jsonl') if l.strip()]
    b25=[r for r in metas if r.get('kind')=='mia_layer123' and r['tag']=='v3-16GB' and r['layer']==LSTAR][0]
    b25v2=[r for r in metas if r.get('kind')=='mia_layer123' and r['tag']=='v2-16GB' and r['layer']==LSTAR][0]
    assert b25['bytes']==b25v2['bytes']
    budget16=int(b25['bytes'])
    v118_ld=torch.load(str(V118/f'layer_{LSTAR:02d}.pt'),map_location='cpu',weights_only=False)
    vmeta=v118_ld['meta']; spine_bytes=int(vmeta['spine_bytes'])
    expert_budget=budget16-spine_bytes
    max_units=(expert_budget-BASE_LAYER_EXPERTS)//UPGRADE_UNIT
    log('L25 budget', budget16=budget16, spine_bytes=spine_bytes, expert_budget=expert_budget,
        base_experts=BASE_LAYER_EXPERTS, upgrade_unit=UPGRADE_UNIT, max_units=max_units,
        slack_bytes=expert_budget-BASE_LAYER_EXPERTS-max_units*UPGRADE_UNIT)
    assert max_units>=256, max_units
    # base weights
    ex=load_base_keys(LSTAR,EXPKEYS)
    Wgu=ex[EXPKEYS[0]].contiguous(); Wdn=ex[EXPKEYS[1]].contiguous(); del ex
    # model / ngram helpers
    from qwen4_stream117 import Qwen4StreamModel
    base_model=Qwen4StreamModel(str(BASE),device=dev,dtype=torch.bfloat16,max_layers=1)
    config,rotary=base_model.config,base_model.rotary_emb
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    ngram_bf=CalLongNgramBF16(device=dev); ngram_nf=CalLongNgramNF4(device=dev)
    # ---- teacher prefix X_t(25) + H_t ----
    xt_path=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt123_stream_preflight')
    xt=DiskStream(xt_path,create=True,clear=True)
    Ht_gu,Ht_dn,Hin_t,counts_t,t_teacher=teacher_prefix_capture_chunked(
        LSTAR,batches,base_model,ngram_bf,config,rotary,xt,dev=dev)
    log('teacher H_t done', wall_s=t_teacher, counts_sum=int(counts_t.sum()), nonzero=int((counts_t>0).sum()))
    # ---- X_q prefix v118 L0-24 ----
    xq=MemStream(); tl=time.time()
    init_streams_from_embeddings(batches,disk_stream=None,mem_stream=xq,device=dev)
    log('X_q init done', wall_s=round(time.time()-tl,1))
    for L in range(LSTAR):
        tl=time.time()
        ld=torch.load(str(V118/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
        lay=make_packed_layer(L,ld,config,wm,ngram_module=ngram_nf if L==1 else None,device=dev)
        run_layer_stream(lay,xq,batches,config,rotary,update=True,label=f'v118 L{L}',verbose=True)
        del lay,ld; gc.collect(); torch.cuda.empty_cache()
        log(f'X_q prefix L{L}', layer_s=round(time.time()-tl,1), elapsed=round(time.time()-t_all,1))
    # ---- H_q at L25 ----
    tl=time.time()
    lay=make_bf16_layer(base_model,LSTAR,None)
    acc_q=HessCapture(device=dev); acc_q.attach(lay)
    run_layer_stream(lay,xq,batches,config,rotary,update=False,valid_t=True,label=f'Hq L{LSTAR}',verbose=True)
    acc_q.detach(); counts_q=acc_q.counts.astype(np.int64).copy()
    Hin_q=(acc_q.H_layer_in/float(n_valid)).float()
    Hin_seq=(0.8*Hin_q+0.2*Hin_t).float()
    blend_quant_into_ht(Ht_gu,Ht_dn,acc_q,counts_t,counts_q)
    acc_q.free_sums(); del acc_q,lay; gc.collect(); torch.cuda.empty_cache()
    Hgu,Hdn=Ht_gu,Ht_dn
    gdiag=expert_gdiag(Hdn,counts_t)
    log('H_q captured + blended', wall_s=round(time.time()-tl,1), counts_sum=int(counts_q.sum()),
        nonzero=int((counts_q>0).sum()), gdiag=gdiag, hin_norm=float(Hin_seq.norm()))
    # ---- scores and allocations ----
    tl=time.time()
    scores,eg,ed=compute_scores(Hgu,Hdn,Wgu,Wdn,counts_t,Hin_seq,gdiag,dev,
                                n_prior=N_PRIOR_DEFAULT,return_components=True)
    log('scores done', wall_s=round(time.time()-tl,2), sum=float(scores.sum()))
    order_hi=sorted(range(256),key=lambda e:(float(scores[e]),-e),reverse=True)
    order_lo=list(reversed(order_hi))
    # A1: all 2.5 + upgrade top extra to 3.0
    rates_a1=[2.5]*256
    extra_a1=max_units-256
    assert extra_a1>=0
    for e in order_hi[:extra_a1]: rates_a1[e]=3.0
    # A2: demote ~20% lowest to 2.0; reinvest all units upgrading hottest
    n20=51
    n30=max_units-(256-n20)
    assert n20+n30<=256, (n20,n30)
    assert not (set(order_lo[:n20]) & set(order_hi[:n30])), 'A2 low/hot overlap'
    rates_a2=[2.5]*256
    for e in order_lo[:n20]: rates_a2[e]=2.0
    for e in order_hi[:n30]:
        assert rates_a2[e]==2.5
        rates_a2[e]=3.0
    cnt_a2=[sum(1 for r in rates_a2 if abs(r-x)<1e-9) for x in (2.0,2.5,3.0)]
    assert cnt_a2==[n20,256-n20-n30,n30], (cnt_a2,n20,n30)
    log('allocations', A1={'n20':0,'n25':256-extra_a1,'n30':extra_a1},
        A2={'n20':n20,'n25':256-n20-n30,'n30':n30}, max_units=max_units)
    codecs=make_codecs_exp()
    cands={}; metrics={}
    for tag,rates in [('A1_Unif25_plus_30',rates_a1),('A2_OptMix_20_25_30',rates_a2)]:
        tq=time.time()
        experts_new,rms_all,wall_q,qrecs,diag=quantize_experts(
            LSTAR,Wgu,Wdn,rates,Hgu,Hdn,counts_t,Hin_seq,gdiag,codecs,dev,n_prior=2048.0)
        eb=expert_bytes_of(experts_new)
        units=sum(1 for r in rates if abs(r-2.5)<1e-9)+2*sum(1 for r in rates if abs(r-3.0)<1e-9)
        exp_eb=BASE_LAYER_EXPERTS+units*UPGRADE_UNIT
        assert eb==exp_eb, (tag,eb,exp_eb)
        stored=spine_bytes+eb
        assert stored<=budget16, (tag,stored,budget16)
        meta=dict(vmeta,rates=[float(x) for x in rates],
                  n_2_0=sum(1 for r in rates if abs(r-2.0)<1e-9),
                  n_2_5=sum(1 for r in rates if abs(r-2.5)<1e-9),
                  n_3_0=sum(1 for r in rates if abs(r-3.0)<1e-9),
                  increments=[], spine_bytes=spine_bytes, expert_bytes=int(eb), stored_bytes=int(stored),
                  counts_t=[int(x) for x in counts_t], counts_q=[int(x) for x in counts_q],
                  mean_rms=round(float(np.mean(rms_all)),6), max_rms=round(float(np.max(rms_all)),6),
                  bit_error_max=0.0, cal_source='cal_long_qwen4', cal_valid_tokens=int(n_valid),
                  cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)), cal_batches=int(len(batches)),
                  n_prior=2048.0, allocation_tag=tag, proof=True, build_source='exp_opt123_step0_preflight',
                  expert_core_s=round(wall_q,2), expert_wall_s=round(time.time()-tq,2),
                  gdiag=float(gdiag), scores_sum=float(scores.sum()),
                  norm_ratio_h_min=float(min(d['norm_ratio_h'] for d in diag)),
                  norm_ratio_h_max=float(max(d['norm_ratio_h'] for d in diag)),
                  rms_min=float(min(d['rms'] for d in diag)), rms_max=float(max(d['rms'] for d in diag)))
        cand={'format':v118_ld['format'],'layer':LSTAR,'type':v118_ld['type'],
              'tensors':v118_ld['tensors'],'experts':experts_new,'meta':meta}
        actual=count_layer_tensor_bytes(cand)
        assert actual==stored,(tag,actual,stored)
        assert meta['n_2_0']+meta['n_2_5']+meta['n_3_0']==256
        for direction in ('gateup','down'):
            ids=[]
            for g in experts_new[direction].values(): ids+=list(g['expert_ids'])
            assert sorted(ids)==list(range(256)), (tag,direction)
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids']==experts_new['down'][r]['expert_ids']
        cands[tag]=cand
        metrics[tag]=dict(kind='preflight_quant123', candidate=tag, layer=LSTAR, n_prior=2048.0,
                          n_2_0=meta['n_2_0'], n_2_5=meta['n_2_5'], n_3_0=meta['n_3_0'],
                          units=units, expert_bytes=int(eb), spine_bytes=spine_bytes,
                          stored_bytes=int(stored), mia_16gb_layer_budget=budget16,
                          budget_slack=budget16-stored, max_units_budget=max_units,
                          mean_rms=meta['mean_rms'], max_rms=meta['max_rms'],
                          norm_ratio_h_min=meta['norm_ratio_h_min'], norm_ratio_h_max=meta['norm_ratio_h_max'],
                          rms_min=meta['rms_min'], rms_max=meta['rms_max'],
                          quant_wall_s=round(time.time()-tq,2), expert_core_s=round(wall_q,2),
                          bit_error_max=0.0, cal_valid_tokens=int(n_valid),
                          cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)), cal_batches=int(len(batches)),
                          gdiag=float(gdiag), scores_sum=float(scores.sum()), rates=[float(x) for x in rates])
        log('QUANT DONE', tag=tag, units=units, counts=f"{meta['n_2_0']}/{meta['n_2_5']}/{meta['n_3_0']}",
            bytes=eb, stored=stored, mean_rms=meta['mean_rms'], wall_s=meta['expert_wall_s'],
            core_s=meta['expert_core_s'], elapsed=round(time.time()-t_all,1))
    # ---- hidden SQNR on cal_long at L25 (teacher on X_t25 vs candidate on X_q25) ----
    teacher_layer=make_bf16_layer(base_model,LSTAR,None)
    for tag in list(cands):
        tc=time.time()
        cand_layer=make_packed_layer(LSTAR,cands[tag],config,wm,ngram_module=None,device=dev)
        sig=0.0; err=0.0; nchk=0
        for bi,bm in enumerate(batches):
            h_t=load_hidden_gpu(xt,bi,dev).reshape(bm['B'],bm['Tmax'],8192)
            h_q=load_hidden_gpu(xq,bi,dev).reshape(bm['B'],bm['Tmax'],8192)
            inp=prep_batch(bm,config,rotary,dev)
            with torch.no_grad():
                out_t=teacher_layer(h_t,position_embeddings=inp['pos'],attention_mask=inp['comp'],
                                    conv_mask=inp['conv'],cache=None,ple_input_ids=inp['ple_ids']).float()
                out_q=cand_layer(h_q,position_embeddings=inp['pos'],attention_mask=inp['comp'],
                                 conv_mask=inp['conv'],cache=None,ple_input_ids=inp['ple_ids']).float()
            sig+=float((out_t*out_t).sum()); err+=float(((out_q-out_t).square()).sum()); nchk+=int(out_t.numel())
            del h_t,h_q,inp,out_t,out_q
            if (bi+1)%40==0:
                log(f'SQNR {tag} batch {bi+1}/{len(batches)}', elapsed=round(time.time()-tc,1))
        sqnr=10.0*math.log10(sig/max(err,1e-30)); rms_pct=100.0*math.sqrt(err/max(sig,1e-30))
        metrics[tag]['cal_hidden_sqnr_db']=round(sqnr,4)
        metrics[tag]['cal_hidden_rms_pct']=round(rms_pct,4)
        metrics[tag]['sqnr_wall_s']=round(time.time()-tc,2)
        log('SQNR DONE', tag=tag, sqnr_db=round(sqnr,4), rms_pct=round(rms_pct,4),
            wall_s=round(time.time()-tc,1))
        del cand_layer; gc.collect(); torch.cuda.empty_cache()
    del teacher_layer; gc.collect(); torch.cuda.empty_cache()
    # free streams
    del xq; gc.collect()
    shutil.rmtree(xt_path,ignore_errors=True); del xt; gc.collect(); torch.cuda.empty_cache()
    # save candidate files and proof dirs
    def link_or_copy(src,dst):
        if dst.exists() or dst.is_symlink(): dst.unlink()
        try: os.link(os.path.realpath(src),dst)
        except OSError: shutil.copyfile(os.path.realpath(src),dst)
    for tag,cand in cands.items():
        p=WORK/f'preflight_{tag}_L{LSTAR}.pt'; tmp=p.with_suffix('.pt.tmp')
        torch.save(cand,str(tmp)); os.replace(tmp,p)
        out=WORK/f'proof_ckpt_{tag}'
        shutil.rmtree(out,ignore_errors=True); out.mkdir(parents=True)
        for L in range(40):
            if L==LSTAR: link_or_copy(p,out/f'layer_{L:02d}.pt')
            else: link_or_copy(V118/f'layer_{L:02d}.pt',out/f'layer_{L:02d}.pt')
        for nm in ['fixed_text.pt','lm_head_meta.json','engram_nf4_lut.bin']:
            shutil.copyfile(V118/nm,out/nm)
        for nm in ['embed_tokens.bin','engram_had128_nf4.bin','lm_head_int6.bin']:
            dst=out/nm
            if dst.exists() or dst.is_symlink(): dst.unlink()
            os.symlink(os.path.realpath(V118/nm),dst)
        assert not (out/'delta_scale_sidecar.json').exists()
        metrics[tag]['candidate_file']=str(p); metrics[tag]['proof_dir']=str(out)
        log('SAVED', tag=tag, file=str(p), bytes=p.stat().st_size)
    with open(RES/'step0_preflight_quant123.jsonl','w') as f:
        for tag in ('A1_Unif25_plus_30','A2_OptMix_20_25_30'):
            f.write(json.dumps(metrics[tag],sort_keys=True)+'\n')
    tour=dict(kind='preflight_summary123', layer=LSTAR, wall_s=round(time.time()-t_all,1),
              teacher_s=t_teacher, counts_t_sum=int(counts_t.sum()), counts_q_sum=int(counts_q.sum()),
              gdiag=float(gdiag), n_valid=int(n_valid), budget16=budget16,
              spine_bytes=spine_bytes, expert_budget=expert_budget, max_units=max_units,
              candidates={t:{k:metrics[t][k] for k in ('n_2_0','n_2_5','n_3_0','stored_bytes',
                           'cal_hidden_sqnr_db','cal_hidden_rms_pct','quant_wall_s','expert_core_s')} for t in metrics})
    with open(RES/'step0_preflight_summary123.jsonl','w') as f:
        f.write(json.dumps(tour,sort_keys=True)+'\n')
    log('PREFLIGHT QUANT/SQNR DONE', wall_s=tour['wall_s'], summary=tour['candidates'])

if __name__=='__main__':
    main()
