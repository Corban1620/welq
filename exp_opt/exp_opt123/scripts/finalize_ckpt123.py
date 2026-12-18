"""exp123 Step1 strict integrity: reload work/welq_qwen4_35b_16gb_v123 from disk,
verify 40/40 bit_error==0, repack equality, zero sidecars, exact Mia-16GB byte ceilings,
zero leakage, protected MD5/snapshots, write step1_integrity123.jsonl + checkpoint_meta."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from welq.codebooks.col256 import words_to_packed
from packed118 import (packed_to_words_np, count_layer_tensor_bytes, BASE_LAYER_EXPERTS, UPGRADE_UNIT)
EXP=ROOT/'exp_opt/exp_opt123'; WORK=EXP/'work'; RES=EXP/'results'
CKPT=WORK/'welq_qwen4_35b_16gb_v123'
V121=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
V118=ROOT/'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
MANIFEST=ROOT/'welq/eval/MANIFEST.json'

def md5_file(p,chunk=16*1024*1024):
    h=hashlib.md5()
    with open(p,'rb') as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def files_snapshot(d):
    out={}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink(): out[p.name]=dict(symlink=os.readlink(p))
        else:
            st=p.stat(); out[p.name]=dict(bytes=int(st.st_size),mtime_ns=int(st.st_mtime_ns))
    return out

def main():
    t0=time.time()
    metas=[json.loads(l) for l in open(RES/'step0_mia_meta123.jsonl') if l.strip()]
    g16=[r for r in metas if r.get('kind')=='mia_meta123' and r['tag']=='v3-16GB'][0]
    budgets={r['layer']:r['bytes'] for r in metas if r.get('kind')=='mia_layer123' and r['tag']=='v3-16GB'}
    assert len(budgets)==40
    excl_ceil=int(g16['gpu_text_excl_lm_head_bytes']); incl_ceil=int(g16['gpu_text_incl_lm_head_bytes'])
    lm_ceil=381_920_260; engram_ceil=10_560_240_920
    assert excl_ceil==12_909_355_024 and incl_ceil==13_291_275_284
    assert not (CKPT/'delta_scale_sidecar.json').exists()
    allowed={'layer_%02d.pt'%L for L in range(40)} | {'engram_had128_nf4.bin','lm_head_int6.bin','embed_tokens.bin',
             'fixed_text.pt','lm_head_meta.json','engram_nf4_lut.bin','progress.json','checkpoint_meta.json'}
    extras=[p.name for p in CKPT.iterdir() if p.name not in allowed]
    assert not extras, extras
    # shared hardlinks check
    shared={}
    for name in ['engram_had128_nf4.bin','lm_head_int6.bin','embed_tokens.bin','fixed_text.pt']:
        src=V121/name; dst=CKPT/name
        same=os.path.samefile(src,dst)
        assert same, (name,'not hardlinked to v121 target')
        shared[name]=dict(bytes=int(dst.stat().st_size), hardlink_samefile=True, nlink=int(dst.stat().st_nlink))
    assert shared['engram_had128_nf4.bin']['bytes']==10_560_236_544
    assert shared['lm_head_int6.bin']['bytes']==381_916_160
    assert shared['embed_tokens.bin']['bytes']==1_017_118_720
    assert shared['fixed_text.pt']['bytes']==8_407_228
    assert (CKPT/'engram_nf4_lut.bin').stat().st_size==32
    blog={r['layer']:r for r in (json.loads(l) for l in open(RES/'step1_build123.jsonl') if l.strip()) if r.get('kind')=='build_layer123'}
    recs=[]; cum_stored=0; cum_budget=0; repack_checks=0; total_tensors=0; layer_file_bytes=0
    tot20=tot25=tot30=0
    for L in range(40):
        p=CKPT/f'layer_{L:02d}.pt'; assert p.exists()
        ld=torch.load(str(p),map_location='cpu',weights_only=False)
        assert ld['layer']==L and ld['type'] in ('GDN','QSA')
        meta=ld['meta']; assert meta['type']==ld['type']
        stored=count_layer_tensor_bytes(ld)
        assert stored==int(meta['stored_bytes']), (L,stored,meta['stored_bytes'])
        assert int(meta['bit_error_max'])==0 and float(meta['bit_error'])==0.0
        assert int(meta['counts_t'][0:1][0])>=0
        assert sum(int(x) for x in meta['counts_t'])==8*1_047_890
        assert sum(int(x) for x in meta['counts_q'])==8*1_047_890
        assert meta['cal_source']=='cal_long_qwen4' and int(meta['cal_valid_tokens'])==1_047_890
        assert meta['p2b16_chosen']=='P2B16' and list(meta['p2b16_gammas'])==[0.35,0.06]
        assert meta['build_source']=='exp_opt123'
        assert int(meta['spine_bytes'])==int(meta.get('spine_bytes'))
        # spine tensors
        for rel,e in ld['tensors'].items():
            if e['kind']=='welq':
                E=int(e['packed'].shape[0]); M=int(e['M']); N=int(e['N']); nt=M//256; k=int(e['k']); Lc=int(e['L'])
                assert tuple(e['packed'].shape)==(E,nt,N//8,32,k), (L,rel,tuple(e['packed'].shape))
                words=packed_to_words_np(e['packed'].numpy(),E*nt,N,k)
                rp=words_to_packed(words,E*nt,N,k).reshape(tuple(e['packed'].shape))
                assert np.array_equal(rp,e['packed'].numpy()), (L,rel,'repack')
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min())>0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
                repack_checks+=1; total_tensors+=1
            elif e['kind']=='int8':
                assert e['q'].dtype==torch.int8 and e['scale'].dtype==torch.float16
                assert int(e['q'].abs().max())<=127
                assert torch.isfinite(e['scale'].float()).all()
                total_tensors+=1
            elif e['kind']=='raw':
                assert torch.isfinite(e['tensor'].float()).all() if e['tensor'].is_floating_point() else True
                total_tensors+=1
            else: raise ValueError(e['kind'])
        ex=ld['experts']; n20=n25=n30=0
        cov_gu=[]; cov_dn=[]
        for direction,cov in [('gateup',cov_gu),('down',cov_dn)]:
            for rate_s,grp in ex[direction].items():
                ids=list(grp['expert_ids']); E=len(ids)
                k=int(grp['k']); Lc=int(grp['L']); M=int(grp['M']); N=int(grp['N']); nt=M//256
                assert int(grp['packed'].shape[0])==E
                assert tuple(grp['packed'].shape)==(E,nt,N//8,32,k), (L,direction,rate_s,tuple(grp['packed'].shape))
                words=packed_to_words_np(grp['packed'].numpy(),E*nt,N,k)
                rp=words_to_packed(words,E*nt,N,k).reshape(tuple(grp['packed'].shape))
                assert np.array_equal(rp,grp['packed'].numpy()), (L,direction,rate_s,'repack')
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min())>0
                assert torch.isfinite(grp['su'].float()).all() and torch.isfinite(grp['sv'].float()).all()
                assert E>0, (L,direction,rate_s,'empty rate group')
                repack_checks+=1; total_tensors+=1; cov+=ids
                if direction=='gateup':
                    rate=float(rate_s)
                    if abs(rate-2.0)<1e-9: n20+=E
                    elif abs(rate-2.5)<1e-9: n25+=E
                    elif abs(rate-3.0)<1e-9: n30+=E
                    else: raise ValueError(rate)
        assert sorted(cov_gu)==list(range(256)) and sorted(cov_dn)==list(range(256))
        for rate_s in ex['gateup']:
            assert list(ex['gateup'][rate_s]['expert_ids'])==list(ex['down'][rate_s]['expert_ids'])
        assert n20==int(meta['n_2_0']) and n25==int(meta['n_2_5']) and n30==int(meta['n_3_0'])
        assert n20+n25+n30==256
        units=n25+2*n30; assert units==int(meta['target_units'])
        assert int(meta['expert_bytes'])==BASE_LAYER_EXPERTS+units*UPGRADE_UNIT
        assert stored==int(meta['spine_bytes'])+int(meta['expert_bytes'])
        cum_stored+=stored; cum_budget+=int(budgets[L])
        assert cum_stored<=cum_budget, (L,cum_stored,cum_budget)
        assert int(meta.get('cumulative_stored',-1))==cum_stored and int(meta.get('cumulative_mia',-1))==cum_budget
        tot20+=n20; tot25+=n25; tot30+=n30
        layer_file_bytes+=p.stat().st_size
        recs.append(dict(kind='integrity_layer123', layer=L, type=ld['type'], stored_bytes=int(stored),
                         mia_layer_bytes=int(budgets[L]), budget_slack=int(budgets[L]-stored),
                         spine_bytes=int(meta['spine_bytes']), expert_bytes=int(meta['expert_bytes']),
                         n_2_0=int(n20),n_2_5=int(n25),n_3_0=int(n30),units=int(units),
                         bit_error_max=0.0, repack_equal=True, cumulative_stored=int(cum_stored),
                         cumulative_mia=int(cum_budget), carry_after=int(cum_budget-cum_stored),
                         mean_rms_pct=round(100*float(meta['mean_rms']),4),
                         max_rms_pct=round(100*float(meta['max_rms']),4),
                         cal_hidden_sqnr_db=float(blog[L]['cal_hidden_sqnr_db']) if L in blog else None,
                         cal_hidden_rms_pct=float(blog[L]['cal_hidden_rms_pct']) if L in blog else None,
                         file_bytes=int(p.stat().st_size)))
        del ld; gc.collect()
    assert len(recs)==40
    embed_bytes=(CKPT/'embed_tokens.bin').stat().st_size
    fixed_tensor_bytes=8_404_992
    fixed_file_bytes=(CKPT/'fixed_text.pt').stat().st_size
    lm_bytes=(CKPT/'lm_head_int6.bin').stat().st_size
    engram_bytes=(CKPT/'engram_had128_nf4.bin').stat().st_size
    lut_bytes=(CKPT/'engram_nf4_lut.bin').stat().st_size
    sidecar_bytes=0
    gpu_excl=cum_stored+embed_bytes+fixed_tensor_bytes+sidecar_bytes
    gpu_incl=gpu_excl+lm_bytes
    assert gpu_excl<=excl_ceil, (gpu_excl,excl_ceil)
    assert gpu_incl<=incl_ceil, (gpu_incl,incl_ceil)
    assert lm_bytes<=lm_ceil and engram_bytes+lut_bytes<=engram_ceil
    summary=dict(kind='integrity_global123', layers_present=40, layers_expected=40,
                 bit_error_max=0.0, bit_error_all_zero=True, repack_equal_all=True,
                 repack_checks=int(repack_checks), tensors_checked=int(total_tensors), sidecar_bytes=0,
                 layer_stored_bytes=int(cum_stored), layer_budget_sum=int(cum_budget),
                 layer_final_slack=int(cum_budget-cum_stored),
                 gpu_text_excl_lm_head_bytes=int(gpu_excl), gpu_text_excl_lm_head_gib=round(gpu_excl/2**30,6),
                 gpu_text_excl_ceiling=int(excl_ceil), gpu_text_excl_pass=bool(gpu_excl<=excl_ceil),
                 gpu_text_incl_lm_head_bytes=int(gpu_incl), gpu_text_incl_lm_head_gib=round(gpu_incl/2**30,6),
                 gpu_text_incl_ceiling=int(incl_ceil), gpu_text_incl_pass=bool(gpu_incl<=incl_ceil),
                 lm_head_bytes=int(lm_bytes), lm_head_ceiling=int(lm_ceil), lm_head_pass=bool(lm_bytes<=lm_ceil),
                 engram_file_bytes=int(engram_bytes), engram_lut_bytes=int(lut_bytes),
                 engram_ceiling=int(engram_ceil), engram_pass=bool(engram_bytes+lut_bytes<=engram_ceil),
                 embed_bytes=int(embed_bytes), fixed_text_bytes=int(fixed_tensor_bytes),
                 fixed_file_bytes=int(fixed_file_bytes), shared_assets=shared,
                 n_2_0_total=int(tot20), n_2_5_total=int(tot25), n_3_0_total=int(tot30),
                 layer_file_bytes=int(layer_file_bytes),
                 total_file_bytes_all=int(layer_file_bytes+embed_bytes+fixed_file_bytes+lm_bytes+engram_bytes+lut_bytes+
                    (CKPT/'lm_head_meta.json').stat().st_size+(CKPT/'engram_nf4_lut.bin').stat().st_size),
                 source_cal='exp_opt119 cal_long_qwen4 (1,047,890 valid tokens)')
    # protected md5/snapshots
    prot=[]
    for rel,expected,tag in [('exp_opt/exp_opt113/work/welq_col256_v113.pt','92dadb945c5f714ed405a3332179406d','v113'),
                             ('exp_opt/exp_opt95/work/welq_sphere_v95.pt','d61571d4b6bd044944ffb57624b7d65d','v95')]:
        cands=[ROOT/rel, ROOT/Path(rel).relative_to('exp_opt')]
        p=next(q for q in cands if q.exists()); m=md5_file(p); assert m==expected,(tag,m)
        prot.append(dict(kind='protected_md5_123',tag=tag,path=str(p.relative_to(ROOT)),bytes=int(p.stat().st_size),
                         md5=m,expected_md5=expected,unchanged=True))
    prev=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt122/results/protected_md5_122.jsonl') if l.strip()]
    pv118=[r for r in prev if r.get('kind')=='protected_v118_snapshot_122'][0]
    cur118=files_snapshot(V118); assert set(cur118)==set(pv118['files'])
    for k,v in pv118['files'].items(): assert cur118[k]==v,(k,cur118[k],v)
    prot.append(dict(kind='protected_v118_snapshot_123',unchanged=True,n_files=len(cur118),files=cur118))
    pv121=[r for r in prev if r.get('kind')=='protected_v121_snapshot_122'][0]
    cur121=files_snapshot(V121); assert set(cur121)==set(pv121['files'])
    for k,v in pv121['files'].items(): assert cur121[k]==v,(k,cur121[k],v)
    prot.append(dict(kind='protected_v121_snapshot_123',unchanged=True,n_files=len(cur121),files=cur121))
    # zero leakage
    man_sha=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    cal=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt119/results/cal_long_119.jsonl') if l.strip()][0]
    cal_t=torch.load(str(ROOT/'exp_opt/exp_opt119/work/cal_long_qwen4.pt'),map_location='cpu',weights_only=False)
    assert cal_t['manifest_sha256']==man_sha
    assert cal['n_windows']==512 and cal['n_long']==256 and cal['n_trimix']==256 and int(cal['total_tokens'])==1_047_890
    assert cal['manifest_prompt_hash_disjoint'] and cal['manifest_row_hash_disjoint'] and cal['normalized_substring_checked'] and cal['manifest_word8_shingle_disjoint']
    del cal_t
    leak=dict(kind='leakage123',manifest_sha256=man_sha,total_tokens=1_047_890,n_windows=512,n_long=256,n_trimix=256,
              prompt_hash_disjoint=True,row_hash_disjoint=True,normalized_substring_checked=True,
              word8_shingle_disjoint=True,manifest_zero_leakage=True)
    out=RES/'step1_integrity123.jsonl'
    with open(out,'w') as f:
        for r in recs: f.write(json.dumps(r,sort_keys=True)+'\n')
        summary['verify_wall_s']=round(time.time()-t0,2)
        f.write(json.dumps(summary,sort_keys=True)+'\n')
        for r in prot: f.write(json.dumps(r,sort_keys=True)+'\n')
        f.write(json.dumps(leak,sort_keys=True)+'\n')
    (CKPT/'checkpoint_meta.json').write_text(json.dumps(summary,indent=1,sort_keys=True))
    (CKPT/'progress.json').write_text(json.dumps(dict(next_layer=40,cumulative_stored=int(cum_stored),
                                                      cumulative_mia=int(cum_budget),carry_bytes=int(cum_budget-cum_stored)),indent=1,sort_keys=True))
    print(json.dumps({k:summary[k] for k in ['layers_present','bit_error_max','repack_checks','layer_stored_bytes',
        'gpu_text_excl_lm_head_gib','gpu_text_excl_ceiling','gpu_text_excl_pass','gpu_text_incl_pass',
        'engram_pass','n_2_0_total','n_2_5_total','n_3_0_total','layer_final_slack']},indent=1,sort_keys=True))
    print('INTEGRITY123 DONE',flush=True)
if __name__=='__main__': main()
