"""exp88 Step1 gate: V_win selection, G_win selection rule, ALL Step-1 gate legs -> results/step1_gate88.jsonl"""
import json,statistics
RES='../exp_opt88/results'
v=[json.loads(l) for l in open(f'{RES}/v88.jsonl')]
cand=[r for r in v if r['student_ppl']<=12.22]
vwin=min(cand,key=lambda r:r['kld'])
s=[json.loads(l) for l in open(f'{RES}/safety88.jsonl')]
by={(r['key'],r['run']):r for r in s}
gatekeys=[f'model.layers.{L}.mlp.gate_proj' for L in range(4)]
def mean_run(keys,run,f): return statistics.mean(by[(k,run)][f] for k in keys)
d_eval=mean_run(gatekeys,'S8_p0.75','delta_evl')-mean_run(gatekeys,'S8_p1.0','delta_evl')
d_bulk=mean_run(gatekeys,'S8_p0.75','delta_bulk')-mean_run(gatekeys,'S8_p1.0','delta_bulk')
gate_modules=[f'model.layers.{L}.mlp.gate_proj' for L in range(4)]
up_modules=[f'model.layers.{L}.mlp.up_proj' for L in range(4)]
all8=gate_modules+up_modules
p075_rows=[by[(k,'S8_p0.75')] for k in gate_modules]
rms_ok=all(r['rms']<=0.335 for r in p075_rows); maxd_ok=all(r['maxd']<=0.35 for r in p075_rows)
if d_eval>=-0.20 and rms_ok and maxd_ok: mode='uniform_p075'
elif d_eval<=-0.30: mode='hybrid_gate_p1_L0_3_up_p075'
else: mode='hybrid_gate_p1_L0_3_up_p075'  # conservative middle-zone choice (documented)
def grows_for(key):
    if mode=='uniform_p075': return by[(key,'S8_p0.75')]
    return by[(key,'S8_p1.0')] if key in gate_modules else by[(key,'S8_p0.75')]
grows=[grows_for(k) for k in all8]
g_legs=dict(mean_delta_evl_ge_015=statistics.mean(r['delta_evl'] for r in grows)>=0.15,
            rms_le_335_all8=all(r['rms']<=0.335 for r in grows),
            maxd_le_035=all(r['maxd']<=0.35 for r in grows),
            biterr0=all(r['bit_error']==0.0 for r in grows),
            bcd_le_4s=all(r['bcd_sec']<=4.0 for r in grows))
v_legs=dict(ppl_le_1222=vwin['student_ppl']<=12.22,kld_le_0329=vwin['kld']<=0.329,biterr0=vwin['max_biterr']==0.0)
rec=dict(V_win=vwin['job'],V_win_ppl=vwin['student_ppl'],V_win_kld=vwin['kld'],
         G_mode=mode,G_gate_degradation_eval=round(d_eval,3),G_gate_degradation_bulk=round(d_bulk,3),
         V_legs=v_legs,G_legs=g_legs,
         G_mean_delta_evl=round(statistics.mean(r['delta_evl'] for r in grows),3),
         G_mean_delta_bulk=round(statistics.mean(r['delta_bulk'] for r in grows),3),
         G_max_rms=round(max(r['rms'] for r in grows),4),G_max_maxd=round(max(r['maxd'] for r in grows),4),
         G_max_bcd=round(max(r['bcd_sec'] for r in grows),2),
         STEP1_PASS=bool(all(v_legs.values()) and all(g_legs.values())))
json.dump(rec,open(f'{RES}/step1_gate88.json','w'),indent=2)
with open(f'{RES}/step1_gate88.jsonl','w') as f: f.write(json.dumps(rec)+'\n')
print(json.dumps(rec,indent=2))
