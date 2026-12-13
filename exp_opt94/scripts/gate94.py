"""exp94 gate: literal spec conditions per candidate + both readings of the Lambada-KLD conditional."""
import json,statistics
RES='../exp_opt94/results'
patch=[json.loads(l) for l in open(f'{RES}/patch94.jsonl') if 'WT2_ppl' in json.loads(l)]
seen={}; 
for r in patch: seen[r['job']]=r
cands=dict(seen)
cands['P3_base']=dict(job='P3_base',WT2_ppl=11.668574146702225,WT2_kld=0.29760004530204703,C4_ppl=17.26539255998782,C4_kld=0.20814877656431374,OOD3_ppl=30.886288933124865,OOD3_kld=0.25051289145431443)
EXL3=dict(WT2_ppl=12.096,WT2_kld=0.3116,C4_ppl=18.034,C4_kld=0.2254,OOD3_ppl=31.361,OOD3_kld=0.2382)
V92A=dict(ppl=20.102,kld=0.2559); EXL3A=dict(ppl=20.497,kld=0.2584)
P3KLD=cands['P3_base']['OOD3_kld']
def analyze(r):
    wins=sum([r['WT2_ppl']<EXL3['WT2_ppl'],r['WT2_kld']<EXL3['WT2_kld'],r['C4_ppl']<EXL3['C4_ppl'],r['C4_kld']<EXL3['C4_kld'],r['OOD3_ppl']<EXL3['OOD3_ppl'],r['OOD3_kld']<EXL3['OOD3_kld']])
    mp=(r['WT2_ppl']+r['C4_ppl']+r['OOD3_ppl'])/3; mk=(r['WT2_kld']+r['C4_kld']+r['OOD3_kld'])/3
    avg_ok=bool(mp<V92A['ppl'] and mp<EXL3A['ppl'] and mk<V92A['kld'] and mk<EXL3A['kld'])
    bounds=dict(wt2_ppl=r['WT2_ppl']<=11.75,wt2_kld=r['WT2_kld']<=0.300,c4_ppl=r['C4_ppl']<=17.40,c4_kld=r['C4_kld']<=0.210,lam_ppl=r['OOD3_ppl']<=30.95)
    lam_improved=bool(r['OOD3_kld']<P3KLD)
    return dict(wins=wins,mean_ppl=round(mp,3),mean_kld=round(mk,4),avg_ok=avg_ok,bounds=bounds,lam_kld_improved=lam_improved,
                all_bounds=bool(all(bounds.values())))
A={k:analyze(v) for k,v in cands.items()}
any_improved=any(A[k]['lam_kld_improved'] for k in A if k!='P3_base')
eligible=[k for k in A if A[k]['all_bounds'] and A[k]['avg_ok'] and A[k]['wins']>=5]
# R1 literal: P3 fallback blocked if ANY fix improved Lambada KLD; fix candidates must also satisfy lam-improved
r1_locks=[k for k in eligible if k!='P3_base' and A[k]['lam_kld_improved'] and A[k]['wins']>=5]
if not any_improved and 'P3_base' in eligible: r1_locks.append('P3_base (fallback)')
# R2 eligibility-scoped: P3 locks if no fully-eligible fix improved Lambada KLD
r2_locks=list(r1_locks)
if not eligible or all(not A[k]['lam_kld_improved'] for k in eligible):
    if 'P3_base' in eligible and 'P3_base' not in r2_locks: r2_locks.append('P3_base (fallback, eligibility-scoped)')
rec=dict(candidates=A,any_fix_improved_lam_kld=bool(any_improved),eligible=eligible,
         R1_strict_literal_locks=r1_locks,R2_eligibility_scoped_locks=r2_locks,
         BUILD_DECISION='none (R1 literal: no candidate satisfies all conditions simultaneously)' if not r1_locks else str(r1_locks))
json.dump(rec,open(f'{RES}/step1_gate94.json','w'),indent=2)
with open(f'{RES}/step1_gate94.jsonl','w') as f: f.write(json.dumps(rec)+chr(10))
print(json.dumps(rec,indent=2)[:3000])
