"""exp123 Step0 pre-flight gate: lock strictly better L25 16GB expert allocation A1 vs A2
from cal_long hidden SQNR, Agentic Coding KL, and --smoke KL (both cached exp118 teacher)."""
from __future__ import annotations
import json, math
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES=ROOT/'exp_opt/exp_opt123/results'

def load(name, kind=None):
    rows=[json.loads(l) for l in open(RES/name) if l.strip()]
    return [r for r in rows if kind is None or r.get('kind')==kind]

def main():
    q={r['candidate']:r for r in load('step0_preflight_quant123.jsonl','preflight_quant123')}
    ev={(r['label'],r['split']):r for r in load('step0_preflight_eval123.jsonl','variant_run120')}
    tags=['A1_Unif25_plus_30','A2_OptMix_20_25_30']
    assert set(q)==set(tags), (set(q),set(tags))
    for t in tags:
        for sp in ('agentic','smoke'): assert (t,sp) in ev, (t,sp,sorted(ev))
    metrics={}
    for t in tags:
        ea=ev[(t,'agentic')]; es=ev[(t,'smoke')]
        metrics[t]=dict(tag=t, n_2_0=q[t]['n_2_0'], n_2_5=q[t]['n_2_5'], n_3_0=q[t]['n_3_0'],
            stored_bytes=q[t]['stored_bytes'], expert_bytes=q[t]['expert_bytes'],
            budget=q[t]['mia_16gb_layer_budget'], budget_slack=q[t]['budget_slack'],
            quant_wall_s=q[t]['quant_wall_s'], expert_core_s=q[t]['expert_core_s'],
            mean_rms=q[t]['mean_rms'], max_rms=q[t]['max_rms'],
            cal_hidden_sqnr_db=q[t]['cal_hidden_sqnr_db'], cal_hidden_rms_pct=q[t]['cal_hidden_rms_pct'],
            agentic_kl=ea['overall']['kl_nats_per_token'], agentic_top1=ea['overall']['top1_agreement_pct'],
            agentic_ppl=ea['overall']['quant_ppl'], agentic_wall_s=ea['wall_s'],
            smoke_kl=es['overall']['kl_nats_per_token'], smoke_top1=es['overall']['top1_agreement_pct'],
            smoke_ppl=es['overall']['quant_ppl'], smoke_wall_s=es['wall_s'],
            bit_error_max=q[t]['bit_error_max'])
    A1,A2=metrics[tags[0]],metrics[tags[1]]
    a1_both=(A1['agentic_kl']<A2['agentic_kl']) and (A1['smoke_kl']<A2['smoke_kl'])
    a2_both=(A2['agentic_kl']<A1['agentic_kl']) and (A2['smoke_kl']<A1['smoke_kl'])
    if A2['agentic_kl']==A1['agentic_kl'] or A2['smoke_kl']==A1['smoke_kl']:
        a1_both=a2_both=False
    if a2_both:
        winner=tags[1]; rule='A2 strictly lower Agentic KL and lower smoke KL than A1'
    elif a1_both:
        winner=tags[0]; rule='A1 strictly lower Agentic KL and lower smoke KL than A2'
    else:
        # fallback: Jensen-weighted proxy (same 0.91 smoke / 0.09 agentic convention as exp121)
        j1=0.91*A1['smoke_kl']+0.09*A1['agentic_kl']
        j2=0.91*A2['smoke_kl']+0.09*A2['agentic_kl']
        winner=tags[1] if j2<j1 else tags[0]
        rule=f'no strict dominance on both KLs; lower J_proxy=0.91*smoke+0.09*agentic (A1 {j1:.6f}, A2 {j2:.6f})'
    rec=dict(kind='preflight_gate123', layer=25, winner_policy=winner,
             winner=('A2' if winner==tags[1] else 'A1'), rule=rule,
             A1=tags[0], A2=tags[1], metrics=metrics,
             a1_strict_dom=bool(a1_both), a2_strict_dom=bool(a2_both),
             budgets_equal=bool(A1['stored_bytes']==A2['stored_bytes']),
             bit_error_all_zero=bool(A1['bit_error_max']==0.0 and A2['bit_error_max']==0.0))
    with open(RES/'step0_preflight_gate123.jsonl','w') as f:
        f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps({k:rec[k] for k in ['winner_policy','winner','rule','budgets_equal','bit_error_all_zero']},indent=1,sort_keys=True))
    for t in tags:
        m=metrics[t]
        print(t, 'n',f"{m['n_2_0']}/{m['n_2_5']}/{m['n_3_0']}", 'stored',m['stored_bytes'],
              'SQNR',m['cal_hidden_sqnr_db'],'AgenticKL',round(m['agentic_kl'],6),'smokeKL',round(m['smoke_kl'],6),
              'quant_wall',m['quant_wall_s'],'core',m['expert_core_s'])
if __name__=='__main__': main()
