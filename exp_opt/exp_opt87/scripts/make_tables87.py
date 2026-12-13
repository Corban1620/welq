"""Generate exp87 tables programmatically from exp87/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,math
RES='../exp_opt87/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
spec=load('spectrum87.jsonl'); a2=load('partA2_v87.jsonl')
patch=load('patch87.jsonl'); layers=load('patch87_layers.jsonl'); proto=load('proto87.jsonl')
out=[]
def bandstats(kind,lo,hi,f='eff_rank'):
    es=sorted(r[f] for r in spec if r['kind']==kind and lo<=r['layer']<=hi)
    return es[0],statistics.median(es),es[-1]
out.append('### A1 eff_rank(H_cal256) spectrum map')
out.append('')
for kind in ['attn_in','mlp_in']:
    out.append(f'**{kind}** (band min/median/max eff_rank):')
    out.append('')
    out.append('| band | min | median | max |')
    out.append('|---|---:|---:|---:|')
    for name,lo,hi in [('L0-3',0,3),('L4-11',4,11),('L12-23',12,23),('L24-35',24,35)]:
        mn,md,mx=bandstats(kind,lo,hi)
        out.append(f'| {name} | {mn:.1f} | {md:.1f} | {mx:.1f} |')
    out.append('')
out.append('| layer | attn eff_rank | attn top1 | mlp eff_rank | mlp top1 |')
out.append('|---:|---:|---:|---:|---:|')
for L in list(range(0,12))+list(range(24,36)):
    a=[r for r in spec if r['kind']=='attn_in' and r['layer']==L][0]
    m=[r for r in spec if r['kind']=='mlp_in' and r['layer']==L][0]
    out.append(f"| {L} | {a['eff_rank']:.1f} | {a['top1_share']:.3f} | {m['eff_rank']:.1f} | {m['top1_share']:.3f} |")
out.append('')
out.append('### A2 L0-11 v_proj forensic (model_v83 vs Stock EXL3, on fresh H_eval20)')
out.append('')
out.append('| L | WELQ_eval | EXL3_eval | D_eval | D_bulk | WELQ_RMS% | EXL3_RMS% | maxd | diagH max/med |')
out.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in sorted(a2,key=lambda x:x['layer'])[:12]:
    assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002, r
    out.append(f"| {r['layer']} | {r['welq_evl']:.2f} | {r['exl3_evl']:.2f} | {r['delta_evl']:+.3f} | {r['delta_bulk']:+.3f} | {r['welq_rms']*100:.1f} | {r['exl3_rms']*100:.1f} | {r['maxd']:.3f} | {r['diag_max']/max(r['diag_median'],1e-30):.3g} |")
out.append('')
worst=sorted(a2[:12],key=lambda x:x['delta_evl'])[:3]
out.append('Worst L0-11 by D_eval: '+', '.join(f"L{r['layer']} ({r['delta_evl']:+.3f})" for r in worst)+'. Full 36 in partA2_v87.jsonl.')
out.append('')
out.append('### B 36-matrix strictly-packed v_proj patches into model_v83 (paired WT2 20x1024)')
out.append('')
out.append('| job | PPL | KLD | L0-11 D_evl/D_bulk/RMS% | L12-23 D_evl/D_bulk/RMS% | L24-35 D_evl/D_bulk/RMS% | max_parity | bpw/mod |')
out.append('|---|---:|---:|---|---|---|---:|---:|')
REFS=[('model_v83 (prior-exp ref)',12.788,0.3496),('exp86 band-split (prior-exp ref)',12.227,0.3325),('swap_v EXL3 v (prior-exp ref)',12.220,0.3191)]
for nm,p,k in REFS: out.append(f'| {nm} | {p:.3f} | {k:.4f} | - | - | - | - | - |')
for r in sorted(patch,key=lambda x:x['job']):
    b=r['bands']
    def bf(bn): 
        x=b[bn]; return f"{x['delta_evl']:+.3f}/{x['delta_bulk']:+.3f}/{x['rms']*100:.1f}"
    out.append(f"| {r['job']} | {r['student_ppl']:.3f} | {r['kld']:.4f} | {bf('band0_11')} | {bf('band12_23')} | {bf('band24_35')} | {r['max_parity']:.2e} | {r['mean_bpw_module']:.4f} |")
out.append('')
gate=[r for r in patch if r['job'] in ('V1','V2','V3','V4','HadI_V1') and r['student_ppl']<=12.24 and r['kld']<=0.324]
out.append(f"Part B gate (PPL<=12.24 AND KLD<=0.324): {'PASS '+str([g['job'] for g in gate]) if gate else 'FAIL — no candidate meets both legs'}.")
v1=[r for r in patch if r['job']=='V1']
if v1: out.append(f"Closest: V1 {v1[0]['student_ppl']:.3f}/{v1[0]['kld']:.4f} (KLD miss by {v1[0]['kld']-0.324:.4f}).")
out.append('')
out.append('### C gate/up 8-module Stage 1 bake-off (means over 8 modules)')
out.append('')
seen=set(); pr=[]
for r in proto:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
out.append('| run | mean D_eval | mean D_bulk | mean RMS% | max BCD_s | biterr_ok |')
out.append('|---|---:|---:|---:|---:|---|')
for run in ['G0','G1','G2','G3','G4','G5','G6']:
    rs=[r for r in pr if r['run']==run]
    if not rs: continue
    for r in rs: assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
    ok=all(r.get('bit_error',0.0)==0.0 for r in rs)
    out.append(f"| {run} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {statistics.mean(r['delta_bulk'] for r in rs):+.3f} | {statistics.mean(r['rms'] for r in rs)*100:.2f} | {max((r.get('bcd_sec') or 0) for r in rs):.2f} | {ok} |")
out.append('')
out.append('Per-module detail:')
out.append('')
out.append('| module | run | D_eval | D_bulk | RMS% | maxd | iter0_s | BCD_s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for r in sorted(pr,key=lambda x:(x['key'],x['run'])):
    out.append(f"| {r['key']} | {r['run']} | {r['delta_evl']:+.3f} | {r['delta_bulk']:+.3f} | {r['rms']*100:.2f} | {r['maxd']:.3f} | {r.get('iter0_s')} | {r.get('bcd_sec')} |")
text='\n'.join(out)+'\n'
open(f'{RES}/tables87.md','w').write(text)
print(text[:3000])
