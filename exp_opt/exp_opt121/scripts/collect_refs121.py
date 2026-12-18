"""exp121: copy read-only cached exp118/exp120 reference records into
exp_opt/exp_opt121/results/refs121.jsonl so make_tables121.py reads only exp121 results jsonl."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt121/results'
SRCS = [
    'exp_opt/exp_opt118/results/step2_teacher_full118.jsonl',
    'exp_opt/exp_opt118/results/step2_mia_full118.jsonl',
    'exp_opt/exp_opt118/results/step2_welq_full118.jsonl',
    'exp_opt/exp_opt118/results/step2_welq_smoke118.jsonl',
    'exp_opt/exp_opt120/results/check_eval118.jsonl',
    'exp_opt/exp_opt120/results/check_eval118_smoke.jsonl',
    'exp_opt/exp_opt120/results/proof_eval120.jsonl',
    'exp_opt/exp_opt120/results/proof_quant120.jsonl',
    'exp_opt/exp_opt120/results/proof_expert_rms120.jsonl',
    'exp_opt/exp_opt120/results/proof_capture120.jsonl',
    'exp_opt/exp_opt120/results/step0_swaps120.jsonl',
    'exp_opt/exp_opt120/results/step0_routing120.jsonl',
    'exp_opt/exp_opt120/results/step0_summary120.jsonl',
    'exp_opt/exp_opt121/results/step0_eval121.jsonl',
    'exp_opt/exp_opt121/results/step0_quant121.jsonl',
    'exp_opt/exp_opt121/results/step0_gate121.jsonl',
]
def main():
    lines = []
    for rel in SRCS:
        p = ROOT / rel
        assert p.exists(), p
        for l in open(p):
            if not l.strip(): continue
            r = json.loads(l); r['ref_source'] = rel; lines.append(r)
    with open(RES / 'refs121.jsonl', 'w') as f:
        for r in lines: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('wrote refs121.jsonl lines', len(lines))
if __name__ == '__main__': main()
