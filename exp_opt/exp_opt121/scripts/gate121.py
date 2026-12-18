"""exp121 Step 0 selection: J_proxy = 0.91*smoke_KL + 0.09*agentic_KL over R1,R1b,R1c
with mandatory J_proxy(R*) < J_proxy(v118) and agentic_KL(R*) < agentic_KL(v118)."""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt121'; RES = EXP / 'results'
R120 = ROOT / 'exp_opt/exp_opt120/results'

def loadj(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def main():
    v118_a = loadj(R120/'check_eval118.jsonl')[0]['overall']
    v118_s = loadj(R120/'check_eval118_smoke.jsonl')[0]['overall']
    # Prefer exp118 smoke reference if present (same rooted cache result)
    p18s = ROOT/'exp_opt/exp_opt118/results/step2_welq_smoke118.jsonl'
    if p18s.exists():
        v118_s = loadj(p18s)[0]['overall']
    v118_ag = v118_a['kl_nats_per_token']; v118_sm = v118_s['kl_nats_per_token']
    pe120 = {(r['label'], r['split']): r for r in loadj(R120/'proof_eval120.jsonl')}
    pe121 = {(r['label'], r['split']): r for r in loadj(RES/'step0_eval121.jsonl')}
    q120 = {r['candidate'].split('_')[0]: r for r in loadj(R120/'proof_quant120.jsonl') if r.get('layer')==25}
    q121 = {r['candidate'].split('_')[0]: r for r in loadj(RES/'step0_quant121.jsonl') if r.get('layer')==25}
    rows = {}
    for tag in ('R1','R1b','R1c'):
        ev = pe120 if tag == 'R1' else pe121
        q = q120[tag] if tag == 'R1' else q121[tag]
        ka = ev[(tag,'agentic')]['overall']['kl_nats_per_token']
        ks = ev[(tag,'smoke')]['overall']['kl_nats_per_token']
        J = 0.91*ks + 0.09*ka
        rows[tag] = dict(tag=tag, n_prior=float(q['n_prior']),
                         alloc='score_alloc' if tag=='R1b' else 'v118_rates',
                         agentic_kl=ka, smoke_kl=ks, J_proxy=J,
                         d_agentic_vs_v118=ka-v118_ag, d_smoke_vs_v118=ks-v118_sm,
                         d_J_vs_v118=J-(0.91*v118_sm+0.09*v118_ag),
                         agentic_top1=ev[(tag,'agentic')]['overall']['top1_agreement_pct'],
                         smoke_top1=ev[(tag,'smoke')]['overall']['top1_agreement_pct'],
                         n_2_0=q['n_2_0'], n_2_5=q['n_2_5'], n_3_0=q['n_3_0'],
                         quant=q)
    J18 = 0.91*v118_sm + 0.09*v118_ag
    eligible = [t for t in ('R1','R1b','R1c')
                if rows[t]['J_proxy'] < J18 and rows[t]['agentic_kl'] < v118_ag]
    winner = min(eligible, key=lambda t: rows[t]['J_proxy']) if eligible else None
    play = dict(v118_J_proxy=J18, v118_agentic_kl=v118_ag, v118_smoke_kl=v118_sm,
                eligible=eligible, winner=winner,
                winner_n_prior=float(rows[winner]['n_prior']) if winner else None,
                winner_alloc=rows[winner]['alloc'] if winner else None,
                rows=rows)
    with open(RES/'step0_gate121.jsonl','w') as f: f.write(json.dumps(play,sort_keys=True)+'\n')
    print(json.dumps(play, indent=1, sort_keys=True))
    assert winner is not None, 'no eligible R* under J_proxy/agentic rules'
if __name__ == '__main__': main()
