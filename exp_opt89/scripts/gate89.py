"""exp89 Step1 gate: selection rules + all legs -> results/step1_gate89.json"""
import json,statistics
RES='../exp_opt89/results'
s=[json.loads(l) for l in open(f'{RES}/safety89.jsonl')]
by={(r['key'],r['run']):r for r in s}
attn=[json.loads(l) for l in open(f'{RES}/attn89.jsonl')]
A=[r for r in attn if r['job']=='Attn-A'][0]; B=[r for r in attn if r['job']=='Attn-B'][0]
attn_pick='Attn-A' if (A['kld']<=B['kld']+0.0010 and A['kld']<=0.2915) else 'Attn-B'
win=A if attn_pick=='Attn-A' else B
# down selection: all 4 tested p0.75 beat p1.0 on De & Db, RMS<=33.5, maxd<=0.35 ?
down_ok=True; drows={}
for L in (0,1,4,5):
    k=f'model.layers.{L}.mlp.down_proj'
    r75=by[(k,'S8_p0.75')]; r10=by[(k,'S8_p1.0')]
    ok=(r75['delta_evl']>r10['delta_evl'] and r75['delta_bulk']>r10['delta_bulk'] and r75['rms']<=0.335 and r75['maxd']<=0.35)
    drows[L]=dict(p075_De=r75['delta_evl'],p10_De=r10['delta_evl'],p075_Db=r75['delta_bulk'],p10_Db=r10['delta_bulk'],ok=bool(ok))
    down_ok=down_ok and ok
down_mode='uniform_p075' if down_ok else 'p1_L0_5_rest_p075'
attn_sched='uniform_p075' if attn_pick=='Attn-A' else 'p1_L0_5_p085_L6_11_p075_L12_35'
# gate legs on winning-config safety rows (all 16 modules, winning p per family: attn pick, down mode)
winrows=[]
for (k,run),r in by.items():
    fam=k.split('.')[-1]
    if fam=='down_proj' and down_mode!='uniform_p075' and int(k.split('.')[2])<6:
        if run=='S8_p1.0': winrows.append(r)
    elif fam in ('q_proj','k_proj','o_proj'):
        want='S8_p0.75' if attn_pick=='Attn-A' else 'S8_p1.0'
        if run==want: winrows.append(r)
    else:
        if run=='S8_p0.75': winrows.append(r)
legs=dict(biterr0=all(r['bit_error']==0.0 for r in winrows),
          parity_le_1e3=all(r['parity']<=1e-3 for r in winrows),
          rms_le_335_all=all(r['rms']<=0.335 for r in winrows),
          bcd_down_le_45=all(r['bcd_sec']<=4.5 for r in winrows if r['key'].endswith('down_proj')),
          bcd_qko_le_20=all(r['bcd_sec']<=2.0 for r in winrows if not r['key'].endswith('down_proj')),
          attn_patch_ppl_le_1173=win['student_ppl']<=11.73,
          attn_patch_kld_le_02915=win['kld']<=0.2915)
rec=dict(attn_pick=attn_pick,attn_sched=attn_sched,down_mode=down_mode,down_rows=drows,
         AttnA=dict(ppl=A['student_ppl'],kld=A['kld']),AttnB=dict(ppl=B['student_ppl'],kld=B['kld']),
         legs=legs,n_winrows=len(winrows),STEP1_PASS=bool(all(legs.values())))
json.dump(rec,open(f'{RES}/step1_gate89.json','w'),indent=2)
with open(f'{RES}/step1_gate89.jsonl','w') as f: f.write(json.dumps(rec)+'\n')
print(json.dumps(rec,indent=2))
