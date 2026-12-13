"""exp90 Stage1 gate: 4 legs from exp90 jsonls + measured fastpack/capture timings -> results/step1_gate90.json"""
import json,statistics
RES='../exp_opt90/results'
rows=[json.loads(l) for l in open(f'{RES}/bakeoff90.jsonl')]
seen=set(); pr=[]
for r in rows:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
def summ(run):
    rs=[r for r in pr if r['run']==run]
    return dict(n=len(rs),
        meanWT2=round(statistics.mean(r['delta_WT2'] for r in rs),3),winsWT2=sum(r['delta_WT2']>0 for r in rs),
        meanWT2b=round(statistics.mean(r['delta_WT2_bulk'] for r in rs),3),
        meanC4=round(statistics.mean(r['delta_C4'] for r in rs),3),winsC4=sum(r['delta_C4']>0 for r in rs),
        meanC4b=round(statistics.mean(r['delta_C4_bulk'] for r in rs),3),
        maxRMS=max(r['rms'] for r in rs),maxBCD=max(r['bcd_sec'] for r in rs),
        biterr0=all(r['bit_error']==0.0 for r in rs))
sums={run:summ(run) for run in ['C0','C1','C2','C3']}
def score(run):
    s=sums[run]; return (s['meanWT2']+s['meanC4'])+(s['meanWT2b']+s['meanC4b'])
win=max(['C0','C1','C2','C3'],key=score)
if sums[win]['maxRMS']>0.335:  # constraint: best RMS-clean config by score
    cands=[r for r in ['C0','C1','C2','C3'] if sums[r]['maxRMS']<=0.335]
    win=max(cands,key=score)
# cal512 check (4 modules): mean (dWT2+dC4)/2 diff vs C0 >= +0.20 ?
c0={r['key']:r for r in pr if r['run']=='C0'}
c4=[r for r in pr if r['run']=='C4cal512']
cal512_gain=statistics.mean(((r['delta_WT2']-c0[r['key']]['delta_WT2'])+(r['delta_C4']-c0[r['key']]['delta_C4']))/2 for r in c4) if c4 else 0.0
cal_mode='cal512' if cal512_gain>=0.20 else 'cal256'
# speed projection (measured components)
fp=json.loads(open(f'{RES}/fastpack90.jsonl').readline())
cap_down=[json.loads(l) for l in open(f'{RES}/cap_down90.jsonl')]
cap_s=260+sum(r['sec'] for r in cap_down)  # PassA measured 260s (attn/o/mlp all layers batch2) + down groups batch4
groups_total=6945767424/64; codes_total=6945767424/8
pack_s=groups_total/786432*fp['fast_pack_s']
enc_s=codes_total/6291456*fp['fast_encode_s']
iter0_s=449.0; bcd_s=461.0  # exp89 measured 252-scale sums (iter0 291+158, BCD 255+206 from exp89 tables/results)
proj_total=cap_s+iter0_s+bcd_s+enc_s+pack_s
legs=dict(
  leg1_biterr_rms=(sums[win]['biterr0'] and sums[win]['maxRMS']<=0.335),
  leg2_WT2=(sums[win]['meanWT2']>=0.30 and sums[win]['winsWT2']>=8 and sums[win]['meanWT2b']>=0.10),
  leg3_C4=(sums[win]['meanC4']>=0.30 and sums[win]['winsC4']>=8 and sums[win]['meanC4b']>=0.15),
  leg4_speed=(proj_total<=1800 and sums[win]['maxBCD']<=4.5))
rec=dict(winner=win,scores={r:round(score(r),3) for r in sums},summaries=sums,
         cal512_gain_vs_cal256=round(cal512_gain,3),cal_mode=cal_mode,
         speed=dict(capture_s=round(cap_s,0),iter0_s=iter0_s,bcd_s=bcd_s,encode_s=round(enc_s,0),pack_s=round(pack_s,0),projected_total_s=round(proj_total,0)),
         legs=legs,STAGE2_TRIGGERED=bool(all(legs.values())))
json.dump(rec,open(f'{RES}/step1_gate90.json','w'),indent=2)
with open(f'{RES}/step1_gate90.jsonl','w') as f: f.write(json.dumps(rec)+'\n')
print(json.dumps(rec,indent=2))
