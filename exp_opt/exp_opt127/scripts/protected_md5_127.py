"""exp127 protected asset audit: MD5 v113/v95, size/mtime snapshots of v125/v121/v118/v123,
and proof that the exp126 engine files are byte-identical to commit 4a5f6d0."""
import os, json, hashlib, subprocess
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt127/results'
import sys
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt127/scripts'))
from common127 import V113_MD5, V95_MD5, sha256_file

EXPECT = [
    ('exp_opt/exp_opt113/work/welq_col256_v113.pt', V113_MD5, 'v113'),
    ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', V95_MD5, 'v95'),
]
DIRS = [('v125', ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'),
        ('v121', ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'),
        ('v118', ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'),
        ('v123', ROOT / 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123')]
ENGINE_FILES = ['welq/engine/qwen4_engine.py', 'welq/engine/qwen4_prefill.py', 'welq/engine/__init__.py',
                'welq/kernels/qwen4_decode.hip', 'welq/kernels/gemv_col256.hip', 'welq/cli.py']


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
        rows.append(dict(kind='protected_md5_127', tag=tag, path=rel, bytes=int(p.stat().st_size),
                         md5=m, expected_md5=expected, unchanged=True))
        print('MD5', tag, m, flush=True)
    for tag, d in DIRS:
        cur = snap(d)
        if tag == 'v125':
            src_file = ROOT / 'exp_opt/exp_opt126/results/protected_md5_126.jsonl'
            pv = next(json.loads(l) for l in open(src_file) if l.strip()
                      and json.loads(l).get('kind') == 'protected_snapshot_126'
                      and json.loads(l).get('tag') == 'v125')
            expect_n = 47
        elif tag in ('v121', 'v118'):
            src_file = ROOT / 'exp_opt/exp_opt126/results/protected_md5_126.jsonl'
            pv = next(json.loads(l) for l in open(src_file) if l.strip()
                      and json.loads(l).get('kind') == 'protected_snapshot_126'
                      and json.loads(l).get('tag') == tag)
            expect_n = 48
        else:
            src_file = ROOT / 'exp_opt/exp_opt125/results/step1_integrity125.jsonl'
            pv = next(json.loads(l) for l in open(src_file) if l.strip()
                      and json.loads(l).get('kind') == 'protected_v123_snapshot_125')
            expect_n = 48
        assert len(cur) == expect_n, (tag, len(cur), expect_n)
        assert set(cur) == set(pv['files']), (tag, set(cur) ^ set(pv['files']))
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        total = int(sum(v.get('bytes', 0) for v in cur.values()))
        rows.append(dict(kind='protected_snapshot_127', tag=tag, n_files=len(cur), total_bytes=total,
                         unchanged=True, files=cur))
        print('SNAPSHOT', tag, len(cur), 'files', total, 'bytes', flush=True)
    # engine byte-identical to exp126 commit 4a5f6d0
    base = subprocess.run(['git', 'rev-parse', '4a5f6d0^{commit}'], cwd=str(ROOT),
                          capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', 'diff', '--quiet', base, '--'] + ENGINE_FILES,
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, ('engine modified vs 4a5f6d0', r.stderr, r.stdout)
    hashes = {rel: sha256_file(ROOT / rel) for rel in ENGINE_FILES}
    rows.append(dict(kind='engine_unchanged127', base_commit_short='4a5f6d0', base_commit=base,
                     paths=ENGINE_FILES, sha256=hashes, unchanged_vs_4a5f6d0=True))
    print('ENGINE unchanged vs', base[:12], hashes['welq/engine/qwen4_engine.py'][:16], flush=True)
    with open(RES / 'protected_md5_127.jsonl', 'w') as fh:
        for r in rows: fh.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROTECTED127 DONE', flush=True)


if __name__ == '__main__':
    main()
