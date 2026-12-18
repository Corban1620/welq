"""exp120: collect read-only exp118/exp119 reference records into exp_opt/exp_opt120/results/refs120.jsonl
so make_tables120.py reads exclusively exp_opt/exp_opt120/results/*.jsonl."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt120/results'

def main():
    lines = []
    for rel in ['exp_opt/exp_opt118/results/step2_teacher_full118.jsonl',
                'exp_opt/exp_opt118/results/step2_mia_full118.jsonl',
                'exp_opt/exp_opt118/results/step2_welq_full118.jsonl',
                'exp_opt/exp_opt118/results/step2_welq_smoke118.jsonl']:
        p = ROOT / rel
        for l in open(p):
            if not l.strip(): continue
            r = json.loads(l)
            r['ref_source'] = rel
            lines.append(r)
    for l in open(ROOT / 'exp_opt/exp_opt119/results/stepA1_runs.jsonl'):
        if not l.strip(): continue
        r = json.loads(l)
        r['ref_source'] = 'exp_opt/exp_opt119/results/stepA1_runs.jsonl'
        lines.append(r)
    with open(RES / 'refs120.jsonl', 'w') as f:
        for r in lines:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('wrote refs120.jsonl lines', len(lines))

if __name__ == '__main__':
    main()
