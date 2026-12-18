"""exp125 Step1: full 40-layer crash-resumable sequential WELQ-Qwen4-35B-16GB v125 build.
Locked fast TB_circ recipe from Step0 on cal_long (1,047,890 valid tokens), H_seq=0.8H_q+0.2H_t,
4.0bpw TB_circ spine P2B16, WELQ-Engram-v2 at layer1 (0-based; Layer 2 1-based), bit_error 0."""
from __future__ import annotations
import sys, os, json, time, math, gc, shutil, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from common125 import (EXP, WORK as W125, RES as R125, V121 as V121_125, V123 as V123_125, V125 as CKPT_125,
    ENG_V2_FULL, NGRAM_CAL_V2, P2_GAMMAS, make_codecs125, make_spine_codec, allocate_rates125,
    expected_expert_bytes, quantize_experts125, quantize_spine125, CalLongNgramV2)
from stream123 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
                       load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream,
                       HessCapture, blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       prep_batch, BASE, HC, EOS, LayerCapture, capture_stream_pass,
                       forward_packed_stream)
from quant121 import (compute_scores, expert_gdiag, expert_bytes_of, N_PRIOR_DEFAULT)
from packed118 import (layer_key_sets, load_base_keys, BASE_LAYER_EXPERTS, UPGRADE_UNIT,
                       count_layer_tensor_bytes, tensor_nbytes)
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from welq.quant.moe_quant import GAM_R0
# patch packed decode to TB_circ/v2-aware decoder for live forward replays
import qwen4_packed118
from decode_v2_125 import decode_layer_state_v2
qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)

EXP = ROOT/'exp_opt/exp_opt123'; WORK = EXP/'work'; RES = EXP/'results'
V121 = ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
CKPT = CKPT_125
VPCK = CKPT_125
XTS = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/stream_xt_build125')
PROGRESS = VPCK/'progress.json'
BUILD_LOG = R125/'step1_build125.jsonl'
EXPKEYS = ['mlp.experts.gate_up_proj','mlp.experts.down_proj']
P2_G = P2_GAMMAS
N_PRIOR = 2048.0

def log(msg, **kw):
    print('[build125]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)

def link_or_copy(src,dst):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    src=Path(src)
    if src.is_symlink():
        tgt=Path(os.path.realpath(str(src)))
        assert tgt.exists(), tgt
        os.symlink(str(tgt),str(dst))
        return
    try:
        os.link(src,dst)
    except OSError:
        shutil.copyfile(src,dst)

def init_ckpt_dir(reset=False):
    if reset and CKPT.exists():
        for p in CKPT.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
        if PROGRESS.exists(): PROGRESS.unlink()
    CKPT.mkdir(parents=True,exist_ok=True)
    assert not (CKPT/'delta_scale_sidecar.json').exists(), 'forbidden sidecar'
    for name in ['lm_head_int6.bin','embed_tokens.bin','fixed_text.pt','lm_head_meta.json']:
        dst=CKPT/name; src=V121/name
        if dst.exists(): continue
        real=Path(os.path.realpath(src))
        if name in ('lm_head_int6.bin','embed_tokens.bin'):
            try: os.link(real,dst)
            except OSError: shutil.copyfile(real,dst)
        else:
            shutil.copyfile(real,dst)
    # WELQ-Engram-v2 hardlink (10,560,236,544 B <= 10,560,240,920 ceiling)
    dst=CKPT/'engram_had128_nf4.bin'
    if not dst.exists():
        os.link(str(ENG_V2_FULL.resolve()),str(dst))
    lm_meta=json.loads((CKPT/'lm_head_meta.json').read_text())
    lm_meta['file']=str(CKPT/'lm_head_int6.bin')
    lm_meta['path_in_checkpoint']=str(CKPT/'lm_head_int6.bin')
    (CKPT/'lm_head_meta.json').write_text(json.dumps(lm_meta,indent=1,sort_keys=True))
    assert (CKPT/'engram_had128_nf4.bin').stat().st_size == 10560236544
    assert (CKPT/'lm_head_int6.bin').stat().st_size == 381916160
    assert (CKPT/'embed_tokens.bin').stat().st_size == 1017118720
    assert (CKPT/'fixed_text.pt').stat().st_size == 8407228
    assert not (CKPT/'delta_scale_sidecar.json').exists()

@torch.no_grad()
def rates_for_policy(policy, U, scores, order_hi, order_lo):
    U=int(max(0,min(512,U)))
    if policy.startswith('A1'):
        rates=[2.5]*256
        if U>=256:
            extra=min(256,U-256)
            for e in order_hi[:extra]: rates[e]=3.0
        else:
            dem=256-U
            for e in order_lo[:dem]: rates[e]=2.0
    elif policy.startswith('A2'):
        n20=min(51,256)
        n30=U-256+n20
        if n30<0:
            # extremely tight layer fallback (should not occur on 16GB budget U>=279)
            n30=0; n20=min(256,256-U)
        assert 0<=n30<=256-n20, (U,n20,n30)
        rates=[2.5]*256
        for e in order_lo[:n20]: rates[e]=2.0
        for e in order_hi[:n30]:
            assert rates[e]!=2.0, (e,U,n20,n30)
            rates[e]=3.0
    else: raise ValueError(policy)
    units=sum(1 for r in rates if abs(r-2.5)<1e-9)+2*sum(1 for r in rates if abs(r-3.0)<1e-9)
    assert units==U, (policy,U,units)
    return rates, units

def save_progress(next_layer, cum_stored, cum_budget):
    tmp=PROGRESS.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(next_layer=int(next_layer), cumulative_stored=int(cum_stored),
                                   cumulative_mia=int(cum_budget), carry_bytes=int(cum_budget-cum_stored)),
                              indent=1,sort_keys=True))
    os.replace(tmp,PROGRESS)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=40)
    args=ap.parse_args()
    t_all=time.time(); dev='cuda:0'
    # metadata budgets
    metas=[json.loads(l) for l in open(RES/'step0_mia_meta123.jsonl') if l.strip()]
    budgets={r['layer']:r['bytes'] for r in metas if r.get('kind')=='mia_layer123' and r['tag']=='v3-16GB'}
    assert len(budgets)==40
    v118_build=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt123/results/step1_build123.jsonl') if l.strip()]
    v118_spine={int(r['layer']):int(r['spine_bytes']) for r in v118_build}
    assert len(v118_spine)==40
    # locked winner from exp125 Step0 L25 fast-recipe bake-off
    lock=[json.loads(l) for l in open(R125/'step0_lock125.jsonl') if l.strip()][-1]
    policy=lock['policy']; gammas=tuple(float(x) for x in lock['gammas']); gamma_tag=lock['gamma_tag']; recipe_tag=lock['tag']
    assert policy in ('F1_Floor25_TB','F2_A2_Mix_TB','F3_Floor25_275_TB'),policy
    log('LOCKED recipe', tag=recipe_tag, policy=policy, gamma_tag=gamma_tag, gammas=list(gammas))
    init_ckpt_dir(reset=args.reset)
    batches=build_batches(); n_valid=sum(b['n_valid'] for b in batches)
    log('cal_long batches', n_batches=len(batches), n_valid=n_valid,
        padded=sum(b['n_tokens'] for b in batches))
    from qwen4_stream117 import Qwen4StreamModel
    base_model=Qwen4StreamModel(str(BASE),device=dev,dtype=torch.bfloat16,max_layers=1)
    config,rotary=base_model.config,base_model.rotary_emb
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    ngram_bf=CalLongNgramBF16(device=dev); ngram_nf=CalLongNgramV2(device=dev)
    # resume scan
    start=0; cum_stored=0; cum_budget=0
    if PROGRESS.exists() and not args.reset:
        pr=json.loads(PROGRESS.read_text()); start=int(pr['next_layer'])
        cum_stored=int(pr['cumulative_stored']); cum_budget=int(pr['cumulative_mia'])
        for L in range(start):
            assert (CKPT/f'layer_{L:02d}.pt').exists(), (L,start)
        log('RESUME', start=start, cum_stored=cum_stored, cum_budget=cum_budget, carry=cum_budget-cum_stored)
    else:
        if PROGRESS.exists(): PROGRESS.unlink()
        if BUILD_LOG.exists(): BUILD_LOG.unlink()
    # streams: X_t DiskStream on /run/media, X_q MemStream in RAM
    if start==0:
        xt=DiskStream(XTS,create=True,clear=True)
        xq=MemStream()
        t0=time.time(); init_streams_from_embeddings(batches,disk_stream=xt,mem_stream=xq,device=dev)
        log('streams initialized', wall_s=round(time.time()-t0,1))
    else:
        # crash-resume: rebuild both streams by replaying completed layers (rare path)
        xt=DiskStream(XTS,create=True,clear=True); xq=MemStream()
        init_streams_from_embeddings(batches,disk_stream=xt,mem_stream=xq,device=dev)
        log('resume rebuild streams through layers', n=start)
        for Lr in range(start):
            lay=make_bf16_layer(base_model,Lr,ngram_bf if Lr==1 else None)
            run_layer_stream(lay,xt,batches,config,rotary,update=True,valid_t=True,label=f'resume teacher L{Lr}')
            del lay; gc.collect(); torch.cuda.empty_cache()
            ld=torch.load(str(CKPT/f'layer_{Lr:02d}.pt'),map_location='cpu',weights_only=False)
            r=forward_packed_stream(ld,xq,batches,config,rotary,wm,ngram_module=ngram_nf if Lr==1 else None,
                                    device=dev,compare_stream=None,label=f'resume quant L{Lr}')
            del ld; gc.collect(); torch.cuda.empty_cache()
        log('resume streams ready', wall_s=round(time.time()-t_all,1))
    carry=cum_budget-cum_stored; assert carry>=0
    codecs=make_codecs125(dev)
    codec4=make_spine_codec(dev)
    for L in range(start,min(40,start+args.max_layers)):
        tl0=time.time(); ltype='GDN' if (L%4!=3) else 'QSA'
        budget=int(budgets[L])
        log(f'=== LAYER {L} {ltype}', budget=budget, carry=carry, elapsed=round(time.time()-t_all,1))
        ks=layer_key_sets(L,wm)
        # teacher layer
        lay_t=make_bf16_layer(base_model,L,ngram_bf if L==1 else None)
        # 1) teacher H_t + X_t update
        cap_t,t_teacher=capture_stream_pass(lay_t,xt,batches,config,rotary,ltype,
                                            output_stream=xt,update=True,device=dev,label=f'Ht L{L}')
        Ht_gu,Ht_dn,Hin_t,counts_t=cap_t.expert_means_gpu(n_valid)
        dense_t=cap_t.dense_means(n_valid)
        cap_t.free_sums(); del cap_t; gc.collect(); torch.cuda.empty_cache()
        log(f'H_t captured L{L}', wall_s=t_teacher, counts_sum=int(counts_t.sum()), nonzero=int((counts_t>0).sum()))
        # 2) quant H_q (same BF16 teacher layer on X_q; L1 NF4 ngram)
        if L==1:
            lay_t.ple.ple_embedding.ngram_embedding=ngram_nf
        cap_q,t_qcap=capture_stream_pass(lay_t,xq,batches,config,rotary,ltype,
                                         output_stream=None,update=False,device=dev,label=f'Hq L{L}')
        counts_q=cap_q.counts()
        Hin_q=(cap_q.hess.H_layer_in/float(n_valid)).float()
        dense_q=cap_q.dense_means(n_valid)
        # relative expert H_q vs H_t before blend
        vt=torch.from_numpy(counts_t>0).to(dev); vq=torch.from_numpy(counts_q>0).to(dev)
        Hgu_t=Ht_gu.float(); rel_sq=0.0; rel_n=0
        for e0 in range(0,256,16):
            e1=min(256,e0+16); m=vt[e0:e1]&vq[e0:e1]
            if not m.any(): continue
            ht=Hgu_t[e0:e1][m]; hq=(cap_q.hess.H_ex[e0:e1][m]/torch.from_numpy(counts_q[e0:e1].astype(np.float32)).to(dev)[m][:,None,None])
            rel_sq+=float(((hq-ht).square().sum(dim=(1,2)).sqrt()/ht.square().sum(dim=(1,2)).sqrt().clamp_min(1e-30)).square().sum()); rel_n+=int(m.sum())
        hq_ht_gu_rel=round((rel_sq/max(rel_n,1))**0.5,6)
        del Hgu_t, ht, hq
        blend_quant_into_ht(Ht_gu,Ht_dn,cap_q.hess,counts_t,counts_q)
        cap_q.free_sums(); del cap_q; gc.collect(); torch.cuda.empty_cache()
        Hin_seq=(0.8*Hin_q+0.2*Hin_t).float()
        dense_seq={k:(0.8*dense_q[k]+0.2*dense_t[k]).float() for k in dense_t}
        assert set(dense_seq)==set(dense_q), (set(dense_seq),set(dense_q))
        del dense_q,dense_t,Hin_q,Hin_t
        Hgu,Hdn=Ht_gu,Ht_dn
        gdiag=expert_gdiag(Hdn,counts_t)
        log(f'H_q captured + blended L{L}', wall_s=t_qcap, counts_sum=int(counts_q.sum()),
            hq_ht_gu_rel=hq_ht_gu_rel, gdiag=gdiag)
        # base tensors for spine from layer state_dict (fallback base checkpoint)
        sdict=lay_t.state_dict()
        base_all={}
        for rel in ks['welq']+ks['int8']+ks['raw']:
            if rel in sdict:
                base_all[rel]=sdict[rel].detach().to('cpu',copy=True)
            else:
                v=load_base_keys(L,[rel])[rel]
                base_all[rel]=v.to('cpu',copy=True)
        del sdict, lay_t; gc.collect(); torch.cuda.empty_cache()
        # 3) spine quantization P2B16
        ts=time.time()
        spine_entries,spine_rms,spine_core_s,spine_recs=quantize_spine125(
            L,ltype,ks,dense_seq,base_all,codec4,P2_GAMMAS)
        def ent_bytes(e):
            if e['kind']=='raw': return tensor_nbytes(e['tensor'])
            if e['kind']=='int8': return tensor_nbytes(e['q'])+tensor_nbytes(e['scale'])
            return sum(tensor_nbytes(e[f]) for f in ('packed','su','sv','Delta'))
        spine_bytes=sum(ent_bytes(e) for e in spine_entries.values())
        t_spine=time.time()-ts
        assert spine_bytes==v118_spine[L], (L,spine_bytes,v118_spine[L])
        log(f'spine L{L}', wall_s=round(t_spine,2), core_s=spine_core_s, bytes=spine_bytes)
        del dense_seq, base_all; gc.collect(); torch.cuda.empty_cache()
        # 4) expert scores + policy allocation + quant
        ex=load_base_keys(L,EXPKEYS); Wgu=ex[EXPKEYS[0]].contiguous(); Wdn=ex[EXPKEYS[1]].contiguous(); del ex
        slack_layer=budget-spine_bytes-BASE_LAYER_EXPERTS
        funds=carry+slack_layer
        U=max(0,min(512,int(funds//UPGRADE_UNIT)))
        assert U>0, (L, funds, slack_layer, carry)
        scores=compute_scores(Hgu,Hdn,Wgu,Wdn,counts_t,Hin_seq,gdiag,dev,n_prior=N_PRIOR)
        rates,counts,units=allocate_rates125(policy,U,scores,codecs)
        n20=counts.get('2.0',0); n25=counts.get('2.5',0); n275=counts.get('2.75',0); n30=counts.get('3.0',0)
        expected_eb=expected_expert_bytes(rates,codecs)
        tq=time.time()
        experts_new,rms_all,wall_q,qrecs,diag=quantize_experts125(
            L,Wgu,Wdn,rates,Hgu,Hdn,counts_t,Hin_seq,gdiag,codecs,dev,gammas=gammas,n_prior=N_PRIOR)
        eb=expert_bytes_of(experts_new)
        assert eb==expected_eb,(L,eb,expected_eb)
        stored_meta=spine_bytes+eb
        cum_stored_new=cum_stored+stored_meta; cum_budget_new=cum_budget+budget
        assert cum_stored_new<=cum_budget_new,(L,cum_stored_new,cum_budget_new)
        assert stored_meta<=budget+carry,(L,stored_meta,budget,carry)
        assert len(rms_all)==512 and all(np.isfinite(x) and x>0 for x in rms_all)
        all_rms=list(spine_rms)+list(rms_all)
        mean_rms=round(float(np.mean(all_rms)),6); max_rms=round(float(np.max(all_rms)),6)
        meta=dict(type=ltype,mia_layer_bytes=budget,spine_bytes=int(spine_bytes),expert_bytes=int(eb),
                  stored_bytes=int(stored_meta),n_2_0=int(n20),n_2_5=int(n25),n_2_75=int(n275),n_3_0=int(n30),
                  rate_counts=counts,recipe_tag=recipe_tag,gamma_tag=gamma_tag,tb_mode=2,wrap_steps=32,
                  cumulative_stored=int(cum_stored_new),cumulative_mia=int(cum_budget_new),
                  carry_after=int(cum_budget_new-cum_stored_new),
                  rates=[float(x) for x in rates],increments=[],
                  counts_t=[int(x) for x in counts_t],counts_q=[int(x) for x in counts_q],
                  mean_rms=mean_rms,max_rms=max_rms,bit_error_max=0.0,bit_error=0.0,
                  cal_source='cal_long_qwen4',cal_valid_tokens=int(n_valid),
                  cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),cal_batches=int(len(batches)),
                  n_prior=N_PRIOR,allocation_policy=policy,target_units=int(units),
                  gdiag=float(gdiag),gammas=list(gammas),p2b16_chosen=gamma_tag,p2b16_gammas=list(gammas),spine_gammas=list(P2_GAMMAS),
                  hq_ht_gu_rel_rms=hq_ht_gu_rel,
                  expert_wall_s=round(time.time()-tq,2),expert_core_s=round(wall_q,2),
                  spine_wall_s=round(t_spine,2),capture_teacher_s=round(t_teacher,2),
                  capture_quant_s=round(t_qcap,2),build_source='exp_opt125')
        cand={'format':'welq_qwen4_35b_16gb_v125_layer_v1','layer':L,'type':ltype,
              'tensors':spine_entries,'experts':experts_new,'meta':meta}
        actual=count_layer_tensor_bytes(cand)
        assert actual==stored_meta,(L,actual,stored_meta)
        assert n20+n25+n275+n30==256 and n25+2*n30+int(round(1.5*n275))==units
        for direction in ('gateup','down'):
            ids=[]
            for g in experts_new[direction].values(): ids+=list(g['expert_ids'])
            assert sorted(ids)==list(range(256)), (L,direction)
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids']==experts_new['down'][r]['expert_ids']
        log(f'experts L{L}', wall_s=round(time.time()-tq,2), core_s=round(wall_q,2),
            n=f'{n20}/{n25}/{n275}/{n30}', bytes=eb, mean_rms=mean_rms, max_rms=max_rms)
        # free quant buffers / base weights (cand retains spine/experts dicts)
        del qrecs, diag, rms_all, Wgu, Wdn, Hgu, Hdn, Hin_seq, Ht_gu, Ht_dn
        gc.collect(); torch.cuda.empty_cache()
        # 5) atomic save
        tsave=time.time()
        dst=CKPT/f'layer_{L:02d}.pt'; tmp=CKPT/f'layer_{L:02d}.pt.tmp'
        torch.save(cand,str(tmp)); os.replace(str(tmp),str(dst))
        t_save=time.time()-tsave; file_bytes=dst.stat().st_size
        del cand
        gc.collect()
        # 6) reload + forward X_q update + hidden SQNR vs X_t
        tr0=time.time(); ld_saved=torch.load(str(dst),map_location='cpu',weights_only=False); t_load=time.time()-tr0
        assert ld_saved['layer']==L and count_layer_tensor_bytes(ld_saved)==stored_meta
        fwd=forward_packed_stream(ld_saved,xq,batches,config,rotary,wm,
                                  ngram_module=ngram_nf if L==1 else None,device=dev,
                                  compare_stream=xt,label=f'v125 L{L}')
        del ld_saved; gc.collect(); torch.cuda.empty_cache()
        cum_stored=cum_stored_new; cum_budget=cum_budget_new; carry=cum_budget-cum_stored
        wall=time.time()-tl0
        assert fwd['sqnr_db'] is not None
        rec=dict(kind='build_layer125', layer=L, type=ltype, policy=policy, recipe_tag=recipe_tag, gamma_tag=gamma_tag,
                 stored_bytes=int(stored_meta), mia_layer_bytes=int(budget),
                 budget_slack=int(budget-stored_meta), spine_bytes=int(spine_bytes),
                 expert_bytes=int(eb), n_2_0=int(n20), n_2_5=int(n25), n_2_75=int(n275), n_3_0=int(n30),
                 units=int(units), cumulative_stored=int(cum_stored), cumulative_mia=int(cum_budget),
                 carry_after=int(carry), mean_rms_pct=round(100*mean_rms,4),
                 max_rms_pct=round(100*max_rms,4), bit_error=0.0, bit_error_max=0.0,
                 cal_hidden_sqnr_db=fwd['sqnr_db'], cal_hidden_rms_pct=fwd['rms_pct'],
                 cal_valid_tokens=int(n_valid), cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                 cal_batches=int(len(batches)), n_prior=N_PRIOR, gdiag=float(gdiag),
                 hq_ht_gu_rel_rms=hq_ht_gu_rel, gammas=list(gammas),
                 p2b16_chosen=gamma_tag, p2b16_gammas=list(gammas), spine_gammas=list(P2_GAMMAS),
                 t_teacher=round(t_teacher,2), t_qcap=round(t_qcap,2),
                 t_spine=round(t_spine,2), t_expert=round(time.time()-tq,2),
                 expert_core_s=round(wall_q,2), t_save=round(t_save,2),
                 reload_load_s=round(t_load,2), reload_fwd_s=fwd['forward_s'],
                 sqnr_s=round(fwd['total_s']-fwd['forward_s'],2), wall_s=round(wall,2),
                 file_bytes=int(file_bytes), elapsed=round(time.time()-t_all,1))
        with open(BUILD_LOG,'a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
        save_progress(L+1,cum_stored,cum_budget)
        log(f'LAYER {L} DONE', stored=stored_meta, n=f'{n20}/{n25}/{n275}/{n30}', sqnr_db=fwd['sqnr_db'],
            mean_rms=rec['mean_rms_pct'], wall_s=rec['wall_s'], carry=carry)
    shutil.rmtree(XTS,ignore_errors=True)
    log('BUILD125 DONE', cum_stored=cum_stored, cum_budget=cum_budget, carry=carry,
        wall_s=round(time.time()-t_all,1))

if __name__=='__main__':
    main()
