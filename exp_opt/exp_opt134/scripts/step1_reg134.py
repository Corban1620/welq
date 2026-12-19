"""exp134 Step 1 regression audit: B=1 T=0.6 K=0/K=2 24-prompt tok/s vs exp133
(and exp132 baseline); assert <=1% regression on BOTH v127 and v128."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt134/results'
NEW = RES / 'step1_bench134_raw.jsonl'
OLD = ROOT / 'exp_opt/exp_opt133/results/step1_bench133.jsonl'
OUT = RES / 'step1_reg134.jsonl'


def mean(xs):
    xs = list(xs); return sum(xs) / max(1, len(xs))


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rows if r.get('kind') == 'step1_bench133']


def main():
    new = load(NEW); old = load(OLD)
    rows = []; gate = True
    for ck in ('v127', 'v128'):
        for K in (0, 2):
            ar = [r for r in new if r['ckpt'] == ck and int(r['K']) == K]
            br = [r for r in old if r['ckpt'] == ck and int(r['K']) == K]
            assert len(ar) == 24 and len(br) == 24, (ck, K, len(ar), len(br))
            after = mean(float(r['tok_s']) for r in ar)
            before = mean(float(r['tok_s']) for r in br)
            delta = (after - before) / before * 100.0
            ok = bool(delta >= -1.0)
            gate = gate and ok
            rows.append(dict(kind='reg134', ckpt=ck, K=K, n_prompts=24,
                             exp133_tok_s=round(before, 3), exp134_tok_s=round(after, 3),
                             delta_pct=round(delta, 3), max_regression_pct=1.0,
                             tau=round(mean(float(r['tau']) for r in ar), 4),
                             acceptance_pct=round(mean(float(r['acceptance_pct']) for r in ar), 2),
                             fallbacks_total=int(sum(int(r.get('fallbacks', 0)) for r in ar)),
                             pass_all=ok))
            print(json.dumps(rows[-1], sort_keys=True), flush=True)
    rows.append(dict(kind='reg_gate134', pass_all=bool(gate)))
    with open(OUT, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('REG134 DONE', gate, flush=True)
    if not gate:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
