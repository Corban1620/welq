"""exp125 Step0 lock: assemble L25 recipe bake-off table, select F* by hard lock rule
(wall<=240s/layer, J_proxy<v123 L25 ref, max RMS<=31%, bit_error==0)."""
import sys, json, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); RES=ROOT/'exp_opt/exp_opt125/results'
def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]
def main():
    recipes=[r for r in load(RES/'step0_l25_recipes125.jsonl') if r.get('kind')=='l25_quant125']
    sq={r['tag']:r for r in load(RES/'step0_l25_recipes125.jsonl') if r.get('kind')=='l25_sqnr125'}
    ev={}
    for r in load(RES/'step0_l25_eval125.jsonl'):
        if r.get('kind')=='l25_eval125': ev[(r['label'],r['split'])]=r
    refs=load(RES/'refs125.jsonl')
    base_ev={}
    mia_ev={}
    for r in refs:
        if r.get('ref_kind')!='l25_eval': continue
        if r['role']=='v123_L25_baseline': base_ev[r['split']]=r['overall']
        elif r['role']=='Mia_v2_16GB_L25': mia_ev[r['split']]=r['overall']
    assert all(s in base_ev and s in mia_ev for s in ('smoke','agentic'))
    def jp(o_s,o_a): return 0.91*float(o_s['kl_nats_per_token'])+0.09*float(o_a['kl_nats_per_token'])
    J_base=jp(base_ev['smoke'],base_ev['agentic']); J_mia=jp(mia_ev['smoke'],mia_ev['agentic'])
    rows=[]
    for r in recipes:
        tag=r['tag']
        assert (tag,'smoke') in ev and (tag,'agentic') in ev,tag
        os_=ev[(tag,'smoke')]['overall']; oa=ev[(tag,'agentic')]['overall']
        J=jp(os_,oa)
        s=sq.get(tag,{})
        wall=float(r['work_s'])
        row=dict(kind='l25_bakeoff125',tag=tag,policy=r['policy'],gamma_tag=r['gamma_tag'],gammas=r['gammas'],
                 stored_bytes=int(r['stored_bytes']),mia_budget=int(r['mia_budget']),slack=int(r['slack']),
                 spine_bytes=int(r['spine_bytes']),expert_bytes=int(r['expert_bytes']),
                 rate_counts=r['rate_counts'],units=int(r['units']),
                 mean_rms_pct=float(r['mean_rms_pct']),max_rms_pct=float(r['max_rms_pct']),bit_error=float(r['bit_error']),
                 quant_wall_s=float(r['quant_wall_s']),expert_core_s=float(r['expert_core_s']),
                 spine_wall_s=float(r['spine_wall_s']),work_s=wall,proj40_h=float(r['proj40_h']),
                 hidden_sqnr_db=s.get('sqnr_db'),hidden_rms_pct=s.get('hidden_rms_pct'),
                 smoke_kl=float(os_['kl_nats_per_token']),agentic_kl=float(oa['kl_nats_per_token']),
                 smoke_top1=float(os_['top1_agreement_pct']),agentic_top1=float(oa['top1_agreement_pct']),
                 smoke_ppl=float(os_['quant_ppl']),agentic_ppl=float(oa['quant_ppl']),
                 J_proxy=J,
                 pass_wall=bool(wall<=240.0),pass_rms=bool(float(r['max_rms_pct'])<=31.0),
                 pass_bit_error=bool(float(r['bit_error'])==0.0),pass_J=bool(J<J_base),
                 pass_all=bool(wall<=240.0 and float(r['max_rms_pct'])<=31.0 and float(r['bit_error'])==0.0 and J<J_base))
        rows.append(row)
    rows.sort(key=lambda x:(not x['pass_all'],x['J_proxy'],x['work_s']))
    passing=[r for r in rows if r['pass_all']]
    winner=passing[0] if passing else None
    lock=dict(kind='lock125',v123_J_proxy_ref=J_base,mia_v2_16GB_J_proxy_ref=J_mia,
              rule='wall<=240s/layer and J_proxy<v123 and max_rms<=31 and bit_error==0',
              winner=winner['tag'] if winner else None,outcome='locked' if winner else 'stop_no_pass',
              policy=winner['policy'] if winner else None,gamma_tag=winner['gamma_tag'] if winner else None,
              gammas=winner['gammas'] if winner else None,tag=winner['tag'] if winner else None,
              J_proxy=winner['J_proxy'] if winner else None,work_s=winner['work_s'] if winner else None,
              max_rms_pct=winner['max_rms_pct'] if winner else None,
              n_candidates=len(rows),n_pass=len(passing))
    with open(RES/'step0_l25_bakeoff125.jsonl','w') as f:
        for r in rows: f.write(json.dumps(r,sort_keys=True)+'\n')
    with open(RES/'step0_lock125.jsonl','w') as f: f.write(json.dumps(lock,sort_keys=True)+'\n')
    print(json.dumps(lock,sort_keys=True))
    for r in rows:
        print(r['tag'],'J',round(r['J_proxy'],6),'wall',r['work_s'],'rmsmax',r['max_rms_pct'],
              'sqnr',r['hidden_sqnr_db'],'pass',r['pass_all'])
if __name__=='__main__': main()
