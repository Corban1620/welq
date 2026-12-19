"""exp133: compare 24-prompt T=0.6 K0/K2 tok/s with exp132 (<=1% regression gate)."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt133/results'


def mean(xs):
    xs = list(xs); return sum(xs) / max(1, len(xs))


def main():
    bench = [json.loads(l) for l in open(RES / 'step1_bench133.jsonl') if l.strip()]
    bench = [r for r in bench if r.get('kind') == 'step1_bench133']
    prev = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt132/results/step1_summary132.jsonl')
            if l.strip()]
    prev = { (r['ckpt'], int(r['K'])): r for r in prev if r.get('kind') == 'step1_summary132' }
    rows = []
    gate = True
    for ck in ('v127', 'v128'):
        for K in (0, 2):
            ar = [r for r in bench if r['ckpt'] == ck and int(r['K']) == K]
            assert len(ar) == 24, (ck, K, len(ar))
            after = mean(float(r['tok_s']) for r in ar)
            before = float(prev[(ck, K)]['after_tok_s'])
            delta = (after - before) / before * 100.0
            ok = bool(delta >= -1.0)
            gate = gate and ok
            rows.append(dict(kind='text_regression133', ckpt=ck, K=K, n_prompts=24,
                             exp132_tok_s=round(before, 3), exp133_tok_s=round(after, 3),
                             delta_pct=round(delta, 3), max_regression_pct=1.0,
                             tau=round(mean(float(r['tau']) for r in ar), 4),
                             acceptance_pct=round(mean(float(r['acceptance_pct']) for r in ar), 2),
                             fallbacks_total=int(sum(int(r.get('fallbacks', 0)) for r in ar)),
                             pass_all=ok))
    rows.append(dict(kind='text_regression_gate133', pass_all=bool(gate)))
    with open(RES / 'step1_text_reg133.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    for r in rows:
        print(json.dumps(r, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
