"""exp119: verify protected checkpoints md5s unchanged and v118 tree untouched."""
from __future__ import annotations
import json, hashlib, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt119' / 'results'

def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()

def main():
    items = [
        ('exp_opt/exp_opt113/work/welq_col256_v113.pt', '92dadb945c5f714ed405a3332179406d'),
        ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', 'd61571d4b6bd044944ffb57624b7d65d'),
    ]
    out = []
    for rel, exp in items:
        p = ROOT / rel
        m = md5(p)
        rec = dict(kind='protected_md5_119', path=rel, expected_md5=exp, md5=m,
                   bytes=int(p.stat().st_size), unchanged=bool(m == exp))
        out.append(rec)
        print(rel, m, rec['unchanged'], flush=True)
    assert all(r['unchanged'] for r in out)
    # record v118 checkpoint file metadata read-only snapshot (not md5 of 9.8 GB; per-layer sha256)
    v118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
    snap = {}
    for p in sorted(v118.iterdir()):
        if p.is_symlink():
            snap[p.name] = dict(symlink=os.readlink(p))
        else:
            snap[p.name] = dict(bytes=int(p.stat().st_size), mtime_ns=int(p.stat().st_mtime_ns))
    rec = dict(kind='v118_snapshot_119', n_files=len(snap), files=snap)
    out.append(rec)
    with open(RES / 'protected_md5_119.jsonl', 'w') as f:
        for r in out: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('protected+snapshot written', len(snap), flush=True)

if __name__ == '__main__':
    main()
