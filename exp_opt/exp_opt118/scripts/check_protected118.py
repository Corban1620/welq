"""exp118: verify protected checkpoint md5s unchanged and record JSONL."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt118' / 'results'
items = [
    ('exp_opt/exp_opt113/work/welq_col256_v113.pt', '92dadb945c5f714ed405a3332179406d'),
    ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', 'd61571d4b6bd044944ffb57624b7d65d'),
]
out = []
for rel, exp in items:
    p = ROOT / rel
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    md5 = h.hexdigest()
    rec = dict(kind='protected_md5', path=rel, expected_md5=exp, md5=md5,
               bytes=int(p.stat().st_size), unchanged=bool(md5 == exp))
    out.append(rec)
    print(rel, md5, rec['unchanged'], flush=True)
assert all(r['unchanged'] for r in out)
with open(RES / 'protected_md5_118.jsonl', 'w') as f:
    for r in out: f.write(json.dumps(r, sort_keys=True) + '\n')
