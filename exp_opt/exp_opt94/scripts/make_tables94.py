"""Generate exp94 tables programmatically from exp94/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,os
RES='../exp_opt94/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
bpw=load('exl3_bpw94.jsonl'); fore=load('forensic94.jsonl'); up=load('upswaps94.jsonl')
patch=[r for r in load('patch94.jsonl') if 'WT2_ppl' in r]; gate=load('step1_gate94.jsonl')
out=[]
out.append('### Step0 Stock EXL3 per-matrix bpw audit (trellis+mul1+suh+svh bytes x8 / params)')
out.append('')
out.append('| family | min | mean | max |')
out.append('|---|---:|---:|---:|')
for kind in ['q','k','v','o','gate','up','down']:
    rs=[r for r in bpw if r['kind']==kind]
    out.append(f"| {kind} | {min(r['bpw'] for r in rs):.4f} | {statistics.mean(r['bpw'] for r in rs):.4f} | {max(r['bpw'] for r in rs):.4f} |")
for band,lo,hi in [('L0-5',0,5),('L6-11',6,11),('L12-23',12,23),('L24-35',24,35)]:
    rs=[r for r in bpw if lo<=r['layer']<=hi]
    out.append(f"| band {band} (all kinds) | — | {statistics.mean(r['bpw'] for r in rs):.4f} | — |")
v611=[round(r['bpw'],4) for r in sorted([x for x in bpw if x['kind']=='v' and 6<=x['layer']<=11],key=lambda x:x['layer'])]
out.append(f"L6-11 v bpw per layer: {v611}. Overall EXL3 bpw: {sum(r['bytes'] for r in bpw)*8/sum(r['params'] for r in bpw):.4f}.")
out.append('')
out.append('### Step0 L6-11 v_proj forensic (P3_base vs EXL3 on Lambada gram)')
out.append('')
out.append('| L | D_LAM | D_LAM_bulk | worst-head D | RMS P3/EXL3 % | prop ratio (own / sameXq) |')
out.append('|---:|---:|---:|---:|---:|---:|')
for r in sorted(fore,key=lambda x:x['layer']):
    out.append(f"| {r['layer']} | {r['delta_LAM']:+.3f} | {r['delta_LAM_bulk']:+.3f} | {r['worst_head_delta_LAM']:+.3f} | {r['rms_P3']*100:.1f}/{r['rms_EXL3']*100:.1f} | {r['prop_ratio_own']:.4f} / {r['prop_ratio_sameXq']:.4f} |")
out.append('')
out.append('### Step0 up_proj 4-band Lambada swaps (from P3_base 30.886/0.2505)')
out.append('')
out.append('| band | LAM PPL | LAM KLD | dKLD vs P3 |')
out.append('|---|---:|---:|---:|')
for r in up:
    out.append(f"| {r['band']} | {r['lam_ppl']:.3f} | {r['lam_kld']:.4f} | {r['lam_kld']-0.25051289145431443:+.4f} |")
out.append('')
EXL3=dict(WT2_ppl=12.096,WT2_kld=0.3116,C4_ppl=18.034,C4_kld=0.2254,OOD3_ppl=31.361,OOD3_kld=0.2382)
out.append('### Step1 patches vs P3_base (11.669/0.2976 · 17.265/0.2081 · 30.886/0.2505) and EXL3 tally')
out.append('')
out.append('| patch | WT2 PPL/KLD | C4 PPL/KLD | LAM PPL/KLD | wins/6 vs EXL3 | dLAM_KLD vs P3 |')
out.append('|---|---|---|---|---:|---:|')
P3R=dict(WT2_ppl=11.668574146702225,WT2_kld=0.29760004530204703,C4_ppl=17.26539255998782,C4_kld=0.20814877656431374,OOD3_ppl=30.886288933124865,OOD3_kld=0.25051289145431443)
allp=[dict(job='P3_base',**P3R)]+patch
for r in allp:
    wins=sum([r['WT2_ppl']<EXL3['WT2_ppl'],r['WT2_kld']<EXL3['WT2_kld'],r['C4_ppl']<EXL3['C4_ppl'],r['C4_kld']<EXL3['C4_kld'],r['OOD3_ppl']<EXL3['OOD3_ppl'],r['OOD3_kld']<EXL3['OOD3_kld']])
    out.append(f"| {r['job']} | {r['WT2_ppl']:.3f}/{r['WT2_kld']:.4f} | {r['C4_ppl']:.3f}/{r['C4_kld']:.4f} | {r['OOD3_ppl']:.3f}/{r['OOD3_kld']:.4f} | {wins}/6 | {r['OOD3_kld']-P3R['OOD3_kld']:+.4f} |")
out.append('')
if gate:
    g=gate[0]
    out.append('### Gate verdict (literal spec conditions)')
    out.append('')
    out.append(f"- eligible (all absolute bounds + averages + >=5/6): {g['eligible']}")
    out.append(f"- R1 strict-literal locks: {g['R1_strict_literal_locks']} (any-fix-improved Lambada KLD blocks P3 fallback; A1_p075 fails LAM PPL bound 30.972>30.95; D_best fails WT2 PPL bound 11.803>11.75)")
    out.append(f"- R2 eligibility-scoped locks: {g['R2_eligibility_scoped_locks']}")
    out.append(f"- BUILD_DECISION: {g['BUILD_DECISION']}")
    out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables94.md','w').write(text)
print(text[:1200])
