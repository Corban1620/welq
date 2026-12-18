"""exp117 protected artifact md5 verification record."""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt117' / 'results'
expect = {
    'exp_opt/exp_opt113/work/welq_col256_v113.pt': '92dadb945c5f714ed405a3332179406d',
    'exp_opt/exp_opt95/work/welq_sphere_v95.pt': 'd61571d4b6bd044944ffb57624b7d65d',
}
recs = []
for rel, want in expect.items():
    p = ROOT / rel
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    got = h.hexdigest()
    assert got == want, (rel, got, want)
    recs.append(dict(kind='protected_md5', path=rel, md5=got, expected_md5=want, unchanged=True, bytes=p.stat().st_size))
with open(RES / 'protected_md5_117.jsonl', 'w') as f:
    for r in recs: f.write(json.dumps(r, sort_keys=True) + '\n')
print(json.dumps(recs, indent=1))
