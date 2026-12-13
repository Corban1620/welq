"""exp92 Stage1 gate: selection policy + 3 legs (format / 3-domain dominance / speed) -> results/step1_gate92.json"""
import json,statistics
RES='../exp_opt92/results'
rows=[json.loads(l) for l in open(f'{RES}/bakeoff92.jsonl')]
seen=set(); pr=[]
for r in rows:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
def summ(run):
    rs=[r for r in pr if r['run']==run]
    if not rs: return None
    d={dom:dict(mean=round(statistics.mean(r[f'delta_{dom}'] for r in rs),3),wins=sum(r[f'delta_{dom}']>0 for r in rs),
               meanb=round(statistics.mean(r[f'delta_{dom}_bulk'] for r in rs),3)) for dom in ['WT2','C4','OOD3']}
    return dict(n=len(rs),doms=d,
        mean3=round(statistics.mean((r['delta_WT2']+r['delta_C4']+r['delta_OOD3'])/3 for r in rs),3),
        mean3b=round(statistics.mean((r['delta_WT2_bulk']+r['delta_C4_bulk']+r['delta_OOD3_bulk'])/3 for r in rs),3),
        worstOID3=round(min(r['delta_OOD3'] for r in rs),3),maxRMS=max(r['rms'] for r in rs),
        maxBCD=max(r['bcd_sec'] for r in rs),biterr0=all(r['bit_error']==0.0 for r in rs))
runs=['M_Mix_p0.65','M_Mix_p0.55','M_Mix_p0.45','M_StrictOOD_p0.65','M_TriMix_p0.65']
S={run:summ(run) for run in runs}
def legs_of(run):
    s=S[run]
    if s is None: return None
    leg1=bool(s['biterr0'] and s['maxRMS']<=0.335)
    wins=[s['doms'][d]['wins'] for d in ['WT2','C4','OOD3']]
    leg2=bool(all(s['doms'][d]['mean']>=0.30 for d in ['WT2','C4','OOD3']) and s['mean3']>=0.65 and s['mean3b']>=0.45
              and sum(w>=6 for w in wins)>=2 and all(w>=5 for w in wins) and s['worstOID3']>=-0.50)
    return dict(leg1=leg1,leg2=leg2,wins=wins)
# speed projection from measured components
enc=json.loads(open('/dev/null').read()) if False else None
encrows=[json.loads(l) for l in open(f'{RES}/encode92.jsonl')]
enc_per_down=statistics.mean(r['gpu_encode_s_warm'] for r in encrows)
codes_total=6945767424/8; groups_total=6945767424/64
enc_s=codes_total/6291456*enc_per_down
fp=json.loads(open('../exp_opt90/results/fastpack90.jsonl').readline())
pack_s=groups_total/786432*fp['fast_pack_s']
wmma=[json.loads(l) for l in open(f'{RES}/wmma92.jsonl')]
hook_per_layer=sum(r['t_fast_s'] for r in wmma)  # attn+mlp+o+down for 1 layer, 256w
capture_s=36*hook_per_layer+70  # + forwards estimate (batch4 256w single pass ~70s measured in step1_92 wall components)
proj=capture_s+449+461+enc_s+pack_s
speed=dict(capture_s=round(capture_s),down_hook_per_layer_s=round([r['t_fast_s'] for r in wmma if r['gram']=='down'][0],1),
           iter0_s=449,bcd_s=461,encode_s=round(enc_s),pack_s=round(pack_s),projected_total_s=round(proj))
leg3=bool(proj<=1800)
alllegs={}
for run in runs:
    L=legs_of(run)
    if L: alllegs[run]=dict(**L,leg3_speed=leg3)
passing=[r for r in runs if r in alllegs and all(alllegs[r][k] for k in ('leg1','leg2','leg3_speed'))]
mix3=S['M_Mix_p0.65']['mean3'] if S.get('M_Mix_p0.65') else -9e9
strict=S.get('M_StrictOOD_p0.65')
prefer_strict=bool(strict and strict['mean3']>=mix3-0.15 and 'M_StrictOOD_p0.65' in passing)
if prefer_strict: winner='M_StrictOOD_p0.65'
elif passing: winner=max(passing,key=lambda r:S[r]['mean3'])
else: winner=max([r for r in runs if S.get(r)],key=lambda r:S[r]['mean3'])
rec=dict(summaries=S,legs=alllegs,speed=speed,passing=passing,prefer_strict_policy=prefer_strict,
         winner=winner,STAGE2_TRIGGERED=bool(passing))
json.dump(rec,open(f'{RES}/step1_gate92.json','w'),indent=2)
with open(f'{RES}/step1_gate92.jsonl','w') as f: f.write(json.dumps(rec)+'\n')
print(json.dumps({k:rec[k] for k in ('winner','passing','legs','speed','STAGE2_TRIGGERED')},indent=2))
