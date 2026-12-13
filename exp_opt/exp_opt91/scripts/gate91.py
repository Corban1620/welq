"""exp91 Stage1 gate: selection policy + 4 legs -> results/step1_gate91.json"""
import json,statistics
RES='../exp_opt91/results'
rows=[json.loads(l) for l in open(f'{RES}/bakeoff91.jsonl')]
seen=set(); pr=[]
for r in rows:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
def summ(run):
    rs=[r for r in pr if r['run']==run]
    d={dom:dict(mean=round(statistics.mean(r[f'delta_{dom}'] for r in rs),3),wins=sum(r[f'delta_{dom}']>0 for r in rs),
               meanb=round(statistics.mean(r[f'delta_{dom}_bulk'] for r in rs),3)) for dom in ['WT2','C4','OOD3']}
    return dict(n=len(rs),doms=d,
        mean3=round(statistics.mean((r['delta_WT2']+r['delta_C4']+r['delta_OOD3'])/3 for r in rs),3),
        mean3b=round(statistics.mean((r['delta_WT2_bulk']+r['delta_C4_bulk']+r['delta_OOD3_bulk'])/3 for r in rs),3),
        worstOID3=round(min(r['delta_OOD3'] for r in rs),3),maxRMS=max(r['rms'] for r in rs),
        maxBCD=max(r['bcd_sec'] for r in rs),biterr0=all(r['bit_error']==0.0 for r in rs))
S={run:summ(run) for run in ['M_C4','M_StrictOOD','M_Mix','M_p65']}
def legs_of(run):
    s=S[run]
    leg1=bool(s['biterr0'] and s['maxRMS']<=0.335)
    wins=[s['doms'][d]['wins'] for d in ['WT2','C4','OOD3']]
    leg2=bool(all(s['doms'][d]['mean']>=0.20 for d in ['WT2','C4','OOD3']) and s['mean3']>=0.35 and s['mean3b']>=0.15
              and all(w>=6 for w in wins) and sum(w>=7 for w in wins)>=2)
    leg3=bool(s['worstOID3']>=-0.60)
    return leg1,leg2,leg3,wins
fp=json.loads(open(f'{RES}/fastpack91.jsonl').readline())
wmma=[json.loads(l) for l in open(f'{RES}/wmma91.jsonl')]
cap_fast_per_layer=statistics.mean(r['t_fast_s'] for r in wmma)/1e9  # placeholder replaced below
# measured: t_fast_s in wmma91 rows is summed hook time for 2 layers? rows store per-row t_fast_s = total for that row's layer hooks across 256w: use per-row values directly
down_fast_total=sum(r['t_fast_s'] for r in wmma)*18  # 2 layers measured -> x18 = 36 layers
capture_s=260+down_fast_total
groups_total=6945767424/64; codes_total=6945767424/8
pack_s=groups_total/786432*fp['fast_pack_s']; enc_s=codes_total/6291456*fp['fast_encode_s']
proj=capture_s+449+461+enc_s+pack_s
speed=dict(capture_s=round(capture_s),down_fast_total_36L=round(down_fast_total),iter0_s=449,bcd_s=461,
           encode_s=round(enc_s),pack_s=round(pack_s),projected_total_s=round(proj))
leg4=bool(proj<=1800)
alllegs={}
for run in S:
    l1,l2,l3,wins=legs_of(run)
    alllegs[run]=dict(leg1=l1,leg2=l2,leg3=bool(l3),leg4=leg4,wins=wins)
passing=[r for r in S if all(alllegs[r][k] for k in ('leg1','leg2','leg3','leg4'))]
mix3=S['M_Mix']['mean3']
strict_ok=('M_StrictOOD' in passing or 'M_p65' in passing)
prefer_strict = (S['M_StrictOOD']['mean3']>=mix3-0.10) and all(alllegs['M_StrictOOD'][k] for k in ('leg1','leg2','leg3','leg4'))
if prefer_strict: winner='M_StrictOOD'
elif passing: winner=max(passing,key=lambda r:S[r]['mean3'])
else: winner=max(S,key=lambda r:S[r]['mean3'])
rec=dict(summaries=S,legs=alllegs,speed=speed,leg4=leg4,passing=passing,
         prefer_strict_policy=bool(prefer_strict),winner_best_effort=winner,
         STAGE2_TRIGGERED=bool(passing))
json.dump(rec,open(f'{RES}/step1_gate91.json','w'),indent=2)
with open(f'{RES}/step1_gate91.jsonl','w') as f: f.write(json.dumps(rec)+'\n')
print(json.dumps({k:rec[k] for k in ('winner_best_effort','passing','legs','speed','STAGE2_TRIGGERED')},indent=2))
