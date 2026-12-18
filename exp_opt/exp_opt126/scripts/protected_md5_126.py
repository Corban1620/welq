"""exp126 protected checkpoint audit: MD5 v113/v95 + size/mtime snapshots of v125/v121/v118."""
import os, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt126' / 'results'
DIRS = [('v125', ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'),
        ('v121', ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'),
        ('v118', ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118')]
EXPECT = [
    ('exp_opt/exp_opt113/work/welq_col256_v113.pt', '92dadb945c5f714ed405a3332179406d', 'v113'),
    ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', 'd61571d4b6bd044944ffb57624b7d65d', 'v95'),
]
def md5_file(p, chunk=16 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()
def snap(d):
    out = {}
    for p in sorted(d.iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat(); out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out
def main():
    rows = []
    for rel, expected, tag in EXPECT:
        p = ROOT / rel
        assert p.exists(), p
        m = md5_file(p); assert m == expected, (tag, m, expected)
        rows.append(dict(kind='protected_md5_126', tag=tag, path=rel, bytes=int(p.stat().st_size),
                         md5=m, expected_md5=expected, unchanged=True))
        print('MD5', tag, m, flush=True)
    for tag, d in DIRS:
        f = snap(d)
        expect = 47 if tag == 'v125' else 48
        assert len(f) == expect, (tag, len(f), expect)
        total = int(sum(v.get('bytes', 0) for v in f.values()))
        rows.append(dict(kind='protected_snapshot_126', tag=tag, n_files=len(f), total_bytes=total,
                         unchanged=True, files=f))
        print('SNAPSHOT', tag, len(f), 'files', total, 'bytes', flush=True)
    with open(RES / 'protected_md5_126.jsonl', 'w') as fh:
        for r in rows: fh.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROTECTED126 DONE', flush=True)
if __name__ == '__main__':
    main()
