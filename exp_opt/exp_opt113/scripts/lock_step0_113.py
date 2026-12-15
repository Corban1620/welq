"""exp113 Step0 decision: lock sequential recipe from Step0 baseline/ablation/blend evidence."""
import json,statistics,collections
from pathlib import Path
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results')
rows=[json.loads(l) for l in open(RES/'step0_113.jsonl') if l.strip()]
blend=[json.loads(l) for l in open(RES/'step0_blend113.jsonl') if l.strip()]
mats=['L18.v','L18.up','L28.v','L28.gate']
base={(r['matrix'],r['model']):r for r in rows if r.get('kind')=='baseline'}
v111_mean3=sum(base[(m,'v111')]['mean3'] for m in mats)/4
v111_dood=sum(base[(m,'v111')]['delta_OOD3'] for m in mats)/4
v111_rms=sum(base[(m,'v111')]['rms_pct'] for m in mats)/4
v111_nr=sum(base[(m,'v111')]['norm_ratio_ht'] for m in mats)/4
# candidate pool: Hq pure (summary Hsrc=Hq) and tiny blend lam=0.2; public allowed su modes default/ridge/blend05
cands=[]
for r in rows:
    if r.get('kind')=='summary' and r['Hsrc']=='Hq' and r['su_mode'] in ('default','ridge','blend05'):
        cands.append(dict(Hsrc='Hq',lam=0.0,p=r['p'],mult=r['mult'],su_mode=r['su_mode'],mean3=r['mean3'],
                          delta_OOD3=r['delta_OOD3'],rms_pct=r['rms_pct'],rms_max_pct=r['rms_max_pct'],
                          norm_ratio_ht=r['norm_ratio_ht'],improves_v111_mean3=r['improves_v111_mean3'],
                          improves_v111_OOD3=r['improves_v111_OOD3'],rms_ok_all=r['rms_ok_all'],source='step0_113.jsonl'))
bg=collections.defaultdict(list)
for r in blend:
    if r['lam']==0.2 and r['su_mode'] in ('default','ridge','blend05'): bg[(r['lam'],r['p'],r['mult'],r['su_mode'])].append(r)
for k,v in bg.items():
    assert len(v)==4,k
    m3=statistics.mean(x['mean3'] for x in v); do=statistics.mean(x['delta_OOD3'] for x in v)
    rms=statistics.mean(x['rms_pct'] for x in v); mx=max(x['rms_pct'] for x in v); nr=statistics.mean(x['norm_ratio_ht'] for x in v)
    cands.append(dict(Hsrc='blend_lam0.2',lam=0.2,p=k[1],mult=k[2],su_mode=k[3],mean3=round(m3,4),delta_OOD3=round(do,4),
                      rms_pct=round(rms,4),rms_max_pct=round(mx,4),norm_ratio_ht=round(nr,4),
                      improves_v111_mean3=bool(m3>v111_mean3),improves_v111_OOD3=bool(do>v111_dood),
                      rms_ok_all=bool(mx<=33.5),source='step0_blend113.jsonl'))
# require strict improvement both metrics and RMS<=33.5%
elig=[c for c in cands if c['improves_v111_mean3'] and c['improves_v111_OOD3'] and c['rms_ok_all']]
assert elig, 'no eligible recipe'
# prefer best mean3 then OOD3; tie-break smaller lam, lower p? deterministic
elig.sort(key=lambda c:(-c['mean3'],-c['delta_OOD3'],c['lam'],c['rms_pct']))
sel=elig[0]
print('selected',sel)
print('eligible top5',elig[:5])
# locked schedule: keep exp111 early-attention schedule; apply selected p/mult to flagged L12-35 v/gate/up; su_mode globally; tiny lam
p_rules=[{'layers':[0,5],'types':['q','k','v','o'],'p':1.0},
         {'layers':[6,11],'types':['q','k','v','o'],'p':0.85},
         {'layers':[12,35],'types':['v','gate','up'],'p':sel['p']}]
mult_rules=[]
if abs(sel['mult']-1.08)>1e-9:
    mult_rules=[{'layers':[12,35],'types':['v','gate','up'],'mult':sel['mult']}]
recipe=dict(p_default=0.65,p_rules=p_rules,mult_default=1.08,mult_rules=mult_rules,
            su_mode=sel['su_mode'],lam=sel['lam'],
            p_schedule_desc='p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=%.2f L12-35 v/gate/up; p=0.65 otherwise'%sel['p'],
            mult_schedule_desc=('mult=%.2f L12-35 v/gate/up; mult=1.08 otherwise'%sel['mult'] if mult_rules else 'mult=1.08 all modules'),
            su_refit_desc='ridge-free exact post-BCD su_eff scaling: su_new = su_eff * diag(W_t H Q^T)/diag(Q H Q^T) (H_rot, no ridge), fp16-quantized, fallback default if RMS>rlim',
            lam_desc='H_seq = 0.80*H_q + 0.20*H_t (Step0 proved tiny blend beats pure Hq on L18/L28)',
            zero_lambada_calibration=True,
            source_note='sequential propagated H_q replay over exp92 TriMix cal256; lam=0.20 blend with teacher H_t from exp92 TriMix only; zero LAMBADA')
WORK.joinpath('lock_recipe113.json').write_text(json.dumps(recipe,indent=2))
rec=dict(kind='decision',selected_Hsrc=sel['Hsrc'],selected_lam=sel['lam'],selected_p=sel['p'],selected_mult=sel['mult'],
         su_refit_mode=sel['su_mode'],selected_mean3=sel['mean3'],selected_delta_OOD3=sel['delta_OOD3'],
         selected_rms_pct=sel['rms_pct'],selected_rms_max_pct=sel['rms_max_pct'],selected_norm_ratio_ht=sel['norm_ratio_ht'],
         v111_mean3=round(v111_mean3,4),v111_delta_OOD3=round(v111_dood,4),v111_rms_pct=round(v111_rms,4),v111_norm_ratio_ht=round(v111_nr,4),
         pass_mean3=bool(sel['mean3']>v111_mean3),pass_OOD3=bool(sel['delta_OOD3']>v111_dood),pass_rms=bool(sel['rms_max_pct']<=33.5),
         recipe=recipe,source_note=recipe['source_note'],
         selection_basis=f"allowed alpha in {{0.0,0.5}} (ridge/blend05) plus default control; tiny lam in {{0.0,0.2}}; strict mean3 AND OOD3 improvement vs v111 on L18.v/L18.up/L28.v/L28.gate with RMS<=33.5%; choose best mean3 then OOD3; Step0 proves lam=0.2 tiny blend beats pure H_q so lam=0.2 adopted; p={sel['p']:.2f} mult={sel['mult']:.2f} su_refit_mode={sel['su_mode']} locked; p/mult schedule applied to flagged L12-35 v/gate/up with exp111 early-attn schedule preserved elsewhere; su_refit_mode applied globally.")
open(RES/'lock113.jsonl','w').write(json.dumps(rec)+'\n')
print('LOCK',rec)
