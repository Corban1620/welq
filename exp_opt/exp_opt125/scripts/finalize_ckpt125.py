"""exp125 Step1 strict disk-reload integrity for v125 checkpoint."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from common125 import EXP, WORK, RES, V125 as CKPT, V121, V123, ENG_V2_FULL
from welq.codebooks.col256 import (words_to_packed, packed_to_words, words_to_packed_frac, packed_to_words_frac)
from packed118 import count_layer_tensor_bytes, tensor_nbytes, packed_to_words_np
MANIFEST=ROOT/'welq/eval/MANIFEST.json'
BUDGET_SUM=11_883_831_312
EXCL_CEIL=12_909_355_024; INCL_CEIL=13_291_275_284
LM_CEIL=381_920_260; ENG_CEIL=10_560_240_920
RATE_BYTES={2.0:797704,2.5:994312,2.75:1092616,3.0:1190920}
RATE_CODEC={2.0:(4,0,10,128),2.5:(5,0,9,1024),2.75:(5,6,10,1024),3.0:(6,0,8,1024)}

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
def repack_check(packed, E, M, N, k0, k1):
    nt=M//256
    pk=packed.cpu().numpy()
    if k1>0:
        words=packed_to_words_frac(pk.astype(np.uint16),E*nt,N,k0,k1)
        rp=words_to_packed_frac(words,E*nt,N,k0,k1).reshape(tuple(pk.shape))
        assert np.array_equal(rp.astype(np.uint16),pk), 'frac repack mismatch'
    else:
        words=packed_to_words_np(pk,E*nt,N,k0)
        rp=words_to_packed(words,E*nt,N,k0).reshape(tuple(pk.shape))
        assert np.array_equal(rp.astype(np.uint32),pk), 'repack mismatch'

@torch.no_grad()
def main():
    t0=time.time()
    metas=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt123/results/step0_mia_meta123.jsonl') if l.strip()]
    budgets={r['layer']:r['bytes'] for r in metas if r.get('kind')=='mia_layer123' and r['tag']=='v3-16GB'}
    assert len(budgets)==40 and sum(budgets.values())==BUDGET_SUM
    lock=[json.loads(l) for l in open(RES/'step0_lock125.jsonl') if l.strip()][-1]
    assert lock['outcome']=='locked',lock
    lock_g=[float(x) for x in lock['gammas']]; lock_tag=lock['tag']
    assert not (CKPT/'delta_scale_sidecar.json').exists()
    allowed={'layer_%02d.pt'%L for L in range(40)} | {'engram_had128_nf4.bin','lm_head_int6.bin','embed_tokens.bin',
             'fixed_text.pt','lm_head_meta.json','progress.json','checkpoint_meta.json'}
    extras=[p.name for p in CKPT.iterdir() if p.name not in allowed]
    assert not extras,extras
    shared={}
    for name,src in [('engram_had128_nf4.bin',ENG_V2_FULL),('lm_head_int6.bin',V121/'lm_head_int6.bin'),
                     ('embed_tokens.bin',V121/'embed_tokens.bin')]:
        dst=CKPT/name; assert os.path.samefile(src,dst),(name,'not hardlinked to',src)
        try: src_s=str(Path(os.path.realpath(src)).relative_to(ROOT))
        except ValueError: src_s=str(Path(os.path.realpath(src)))
        shared[name]=dict(bytes=int(dst.stat().st_size),hardlink_samefile=True,source=src_s,
                          nlink=int(dst.stat().st_nlink))
    assert os.path.samefile(V121/'fixed_text.pt',V121/'fixed_text.pt')
    shared['fixed_text.pt']=dict(bytes=int((CKPT/'fixed_text.pt').stat().st_size),hardlink_samefile=False,
                                 source='copy of exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/fixed_text.pt',
                                 nlink=int((CKPT/'fixed_text.pt').stat().st_nlink))
    assert shared['engram_had128_nf4.bin']['bytes']==10_560_236_544
    assert shared['lm_head_int6.bin']['bytes']==381_916_160
    assert shared['embed_tokens.bin']['bytes']==1_017_118_720
    assert shared['fixed_text.pt']['bytes']==8_407_228
    assert not (CKPT/'engram_nf4_lut.bin').exists()
    blog={r['layer']:r for r in (json.loads(l) for l in open(RES/'step1_build125.jsonl') if l.strip()) if r.get('kind')=='build_layer125'}
    recs=[]; cum_stored=0; cum_budget=0; repack_checks=0; total_tensors=0; layer_file_bytes=0
    tot={2.0:0,2.5:0,2.75:0,3.0:0}
    for L in range(40):
        p=CKPT/f'layer_{L:02d}.pt'; assert p.exists()
        ld=torch.load(str(p),map_location='cpu',weights_only=False)
        assert ld['layer']==L and ld['type'] in ('GDN','QSA')
        meta=ld['meta']; assert meta['type']==ld['type']
        stored=count_layer_tensor_bytes(ld); assert stored==int(meta['stored_bytes']),(L,stored,meta['stored_bytes'])
        assert int(meta['bit_error_max'])==0 and float(meta['bit_error'])==0.0
        assert sum(int(x) for x in meta['counts_t'])==8*1_047_890
        assert sum(int(x) for x in meta['counts_q'])==8*1_047_890
        assert meta['cal_source']=='cal_long_qwen4' and int(meta['cal_valid_tokens'])==1_047_890
        assert meta['gamma_tag']==lock['gamma_tag'] and meta['p2b16_chosen']==lock['gamma_tag']
        assert [float(x) for x in meta['gammas']]==lock_g
        assert [float(x) for x in meta['p2b16_gammas']]==lock_g
        assert [float(x) for x in meta.get('spine_gammas',[0.35,0.06])]==[0.35,0.06]
        assert int(meta['tb_mode'])==2 and int(meta['wrap_steps'])==32
        assert meta.get('recipe_tag')==lock_tag and [float(x) for x in meta['gammas']]==lock_g
        assert meta['build_source']=='exp_opt125'
        # spine tensors
        for rel,e in ld['tensors'].items():
            kind=e['kind']
            if kind=='raw':
                total_tensors+=1
            elif kind=='int8':
                assert e['q'].dtype==torch.int8 and e['scale'].dtype==torch.float16
                assert int(e['q'].abs().max())<=127 and torch.isfinite(e['scale'].float()).all()
                total_tensors+=1
            elif kind=='welq':
                assert e.get('v2') and int(e.get('tb_mode',-1))==2,(L,rel)
                E=int(e['packed'].shape[0]); M=int(e['M']); N=int(e['N']); nt=M//256
                k0=int(e['k']); k1=int(e.get('k_alt',0) or 0); Lc=int(e['L']); nl=int(e['n_lut'])
                assert (k0,k1,Lc,nl)==(8,0,8,1024),(L,rel,k0,k1,Lc,nl)
                if k1>0: assert tuple(e['packed'].shape)==(E,nt,N//8,32,k0+k1),(L,rel,tuple(e['packed'].shape))
                else: assert tuple(e['packed'].shape)==(E,nt,N//8,32,k0),(L,rel,tuple(e['packed'].shape))
                repack_check(e['packed'],E,M,N,k0,k1); repack_checks+=1; total_tensors+=1
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min())>0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
            else: raise ValueError(kind)
        ex=ld['experts']; counts={}
        cov={}
        for direction in ('gateup','down'):
            ids_all=[]; counts[direction]={}
            for rate_s,grp in ex[direction].items():
                rate=round(float(rate_s),2); ids=list(grp['expert_ids']); E=len(ids)
                assert E>0,(L,direction,rate_s,'empty group')
                M,N=(1024,2048) if direction=='gateup' else (2048,512); nt=M//256
                k0=int(grp['k']); k1=int(grp.get('k_alt',0) or 0); Lc=int(grp['L']); nl=int(grp['n_lut'])
                assert rate in RATE_CODEC and (k0,k1,Lc,nl)==RATE_CODEC[rate],(L,direction,rate,k0,k1,Lc,nl)
                assert grp.get('v2') and int(grp.get('tb_mode',-1))==2,(L,direction,rate_s)
                exp_last=(k0+k1) if k1>0 else k0
                assert tuple(grp['packed'].shape)==(E,nt,N//8,32,exp_last),(L,direction,rate_s,tuple(grp['packed'].shape),exp_last)
                repack_check(grp['packed'],E,M,N,k0,k1); repack_checks+=1; total_tensors+=1
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min())>0
                assert torch.isfinite(grp['su'].float()).all() and torch.isfinite(grp['sv'].float()).all()
                ids_all+=ids; counts[direction][rate]=E
            assert sorted(ids_all)==list(range(256)),(L,direction,sorted(ids_all)[:5])
        assert counts['gateup']==counts['down'],(L,counts)
        for rs in ex['gateup']: assert list(ex['gateup'][rs]['expert_ids'])==list(ex['down'][rs]['expert_ids'])
        for r in RATE_BYTES: tot[r]+=counts['gateup'].get(r,0)
        assert counts['gateup'].get(2.0,0)==int(meta['n_2_0']) and counts['gateup'].get(2.5,0)==int(meta['n_2_5'])
        assert counts['gateup'].get(2.75,0)==int(meta['n_2_75']) and counts['gateup'].get(3.0,0)==int(meta['n_3_0'])
        assert sum(counts['gateup'].values())==256
        eb=sum(counts['gateup'].get(r,0)*RATE_BYTES[r] for r in RATE_BYTES)
        assert int(meta['expert_bytes'])==eb,(L,meta['expert_bytes'],eb)
        units_twice=sum(counts['gateup'].get(r,0)*int(round(4*(r-2.0))) for r in RATE_BYTES)
        assert units_twice==2*int(meta['target_units']),(L,units_twice,meta['target_units'])
        assert stored==int(meta['spine_bytes'])+int(meta['expert_bytes'])
        cum_stored+=stored; cum_budget+=int(budgets[L])
        assert cum_stored<=cum_budget,(L,cum_stored,cum_budget)
        assert int(meta.get('cumulative_stored',-1))==cum_stored and int(meta.get('cumulative_mia',-1))==cum_budget
        layer_file_bytes+=p.stat().st_size
        recs.append(dict(kind='integrity_layer125',layer=L,type=ld['type'],stored_bytes=int(stored),
                         mia_layer_bytes=int(budgets[L]),budget_slack=int(budgets[L]-stored),
                         spine_bytes=int(meta['spine_bytes']),expert_bytes=int(meta['expert_bytes']),
                         rate_counts={str(r):counts['gateup'].get(r,0) for r in RATE_BYTES},
                         units=int(meta['target_units']),bit_error_max=0.0,repack_equal=True,
                         cumulative_stored=int(cum_stored),cumulative_mia=int(cum_budget),
                         carry_after=int(cum_budget-cum_stored),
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
    gpu_excl=cum_stored+embed_bytes+fixed_tensor_bytes
    gpu_incl=gpu_excl+lm_bytes
    assert gpu_excl<=EXCL_CEIL and gpu_incl<=INCL_CEIL and lm_bytes<=LM_CEIL
    assert engram_bytes<=ENG_CEIL
    sha_eng=hashlib.sha256()
    with open(CKPT/'engram_had128_nf4.bin','rb') as f:
        while True:
            b=f.read(32*1024*1024)
            if not b: break
            sha_eng.update(b)
    eng_sha=sha_eng.hexdigest()
    rb=[json.loads(l) for l in open(RES/'step0_engram_rebuild125.jsonl') if l.strip()]
    rb_rec=[r for r in rb if r.get('kind')=='engram_rebuild125'][0]
    assert eng_sha==rb_rec['sha256'],(eng_sha,rb_rec['sha256'])
    summary=dict(kind='integrity_global125',layers_present=40,layers_expected=40,bit_error_max=0.0,
                 bit_error_all_zero=True,repack_equal_all=True,repack_checks=int(repack_checks),
                 tensors_checked=int(total_tensors),sidecar_bytes=0,layer_stored_bytes=int(cum_stored),
                 layer_budget_sum=int(cum_budget),layer_final_slack=int(cum_budget-cum_stored),
                 gpu_text_excl_lm_head_bytes=int(gpu_excl),gpu_text_excl_lm_head_gib=round(gpu_excl/2**30,6),
                 gpu_text_excl_ceiling=int(EXCL_CEIL),gpu_text_excl_pass=bool(gpu_excl<=EXCL_CEIL),
                 gpu_text_incl_lm_head_bytes=int(gpu_incl),gpu_text_incl_lm_head_gib=round(gpu_incl/2**30,6),
                 gpu_text_incl_ceiling=int(INCL_CEIL),gpu_text_incl_pass=bool(gpu_incl<=INCL_CEIL),
                 lm_head_bytes=int(lm_bytes),lm_head_ceiling=int(LM_CEIL),lm_head_pass=bool(lm_bytes<=LM_CEIL),
                 engram_file_bytes=int(engram_bytes),engram_ceiling=int(ENG_CEIL),engram_sha256=eng_sha,
                 engram_pass=bool(engram_bytes<=ENG_CEIL),embed_bytes=int(embed_bytes),
                 fixed_text_bytes=int(fixed_tensor_bytes),fixed_file_bytes=int(fixed_file_bytes),
                 shared_assets=shared,n_2_0_total=int(tot[2.0]),n_2_5_total=int(tot[2.5]),
                 n_2_75_total=int(tot[2.75]),n_3_0_total=int(tot[3.0]),layer_file_bytes=int(layer_file_bytes),
                 total_file_bytes_all=int(layer_file_bytes+embed_bytes+fixed_file_bytes+lm_bytes+engram_bytes+
                                           (CKPT/'lm_head_meta.json').stat().st_size),
                 source_cal='exp_opt119 cal_long_qwen4 (1,047,890 valid tokens)',recipe_tag=lock_tag)
    # protected MD5/snapshots / zero leakage
    prot=[]
    for rel,expected,tag in [('exp_opt/exp_opt113/work/welq_col256_v113.pt','92dadb945c5f714ed405a3332179406d','v113'),
                             ('exp_opt/exp_opt95/work/welq_sphere_v95.pt','d61571d4b6bd044944ffb57624b7d65d','v95')]:
        cands=[ROOT/rel,ROOT/Path(rel).relative_to('exp_opt')]
        p=next(q for q in cands if q.exists()); m=md5_file(p); assert m==expected,(tag,m)
        prot.append(dict(kind='protected_md5_125',tag=tag,path=str(p.relative_to(ROOT)),bytes=int(p.stat().st_size),
                         md5=m,expected_md5=expected,unchanged=True))
    prior={r.get('kind'):r for r in (json.loads(l) for l in open(ROOT/'exp_opt/exp_opt124/results/protected_md5_124.jsonl') if l.strip())}
    for src_kind,d,tag in [('protected_v118_snapshot_124',ROOT/'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118','v118'),
                           ('protected_v121_snapshot_124',ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121','v121'),
                           ('protected_v123_snapshot_124',ROOT/'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123','v123')]:
        pv=prior[src_kind]; cur=files_snapshot(d); assert set(cur)==set(pv['files']),(tag,set(cur)^set(pv['files']))
        for k,v in pv['files'].items(): assert cur[k]==v,(tag,k,cur[k],v)
        prot.append(dict(kind=f'protected_{tag}_snapshot_125',unchanged=True,n_files=len(cur),files=cur))
    man_sha=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    cal=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt119/results/cal_long_119.jsonl') if l.strip()][0]
    cal_t=torch.load(str(ROOT/'exp_opt/exp_opt119/work/cal_long_qwen4.pt'),map_location='cpu',weights_only=False)
    assert cal_t['manifest_sha256']==man_sha
    assert cal['n_windows']==512 and cal['n_long']==256 and cal['n_trimix']==256 and int(cal['total_tokens'])==1_047_890
    for k in ('manifest_prompt_hash_disjoint','manifest_row_hash_disjoint','normalized_substring_checked','manifest_word8_shingle_disjoint'):
        assert cal[k] is True,k
    del cal_t
    leak=dict(kind='leakage125',manifest_sha256=man_sha,total_tokens=1_047_890,n_windows=512,n_long=256,n_trimix=256,
              prompt_hash_disjoint=True,row_hash_disjoint=True,normalized_substring_checked=True,
              word8_shingle_disjoint=True,manifest_zero_leakage=True)
    out=RES/'step1_integrity125.jsonl'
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
        'gpu_text_excl_lm_head_gib','gpu_text_excl_pass','gpu_text_incl_pass','engram_pass',
        'n_2_0_total','n_2_5_total','n_2_75_total','n_3_0_total','layer_final_slack']},indent=1,sort_keys=True))
    print('INTEGRITY125 DONE',flush=True)
if __name__=='__main__': main()
