"""exp128 protected asset audit: MD5 v113/v95, size/mtime snapshots of
v127/v125/v121 vs exp128 baseline and v118/v123 vs exp125/126 records, and proof
that the exp126 engine files are byte-identical to commit 4a5f6d0."""
import os, json, hashlib, subprocess, sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt128/results'
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt128/scripts'))
from common128 import V113_MD5, V95_MD5, sha256_file, md5_file, files_snapshot

ENGINE_FILES = ['welq/engine/qwen4_engine.py', 'welq/engine/qwen4_prefill.py', 'welq/engine/__init__.py',
                'welq/kernels/qwen4_decode.hip', 'welq/kernels/gemv_col256.hip', 'welq/cli.py']


def main():
    rows = []
    for rel, expected, tag in [('exp_opt/exp_opt113/work/welq_col256_v113.pt', V113_MD5, 'v113'),
                               ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', V95_MD5, 'v95')]:
        p = ROOT / rel
        assert p.exists(), p
        m = md5_file(p); assert m == expected, (tag, m, expected)
        rows.append(dict(kind='protected_md5_128', tag=tag, path=rel,
                         bytes=int(p.stat().st_size), md5=m, expected_md5=expected, unchanged=True))
        print('MD5', tag, m, flush=True)
    base = [json.loads(l) for l in open(RES / 'protected_baseline128.jsonl') if l.strip()]
    for tag, d in [('v127', ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'),
                   ('v125', ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'),
                   ('v121', ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121')]:
        pv = next(r for r in base if r.get('kind') == 'protected_baseline128_snapshot' and r.get('tag') == tag)
        cur = files_snapshot(d)
        assert len(cur) == int(pv['n_files']), (tag, len(cur), pv['n_files'])
        assert set(cur) == set(pv['files']), (tag, set(cur) ^ set(pv['files']))
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        total = int(sum(v.get('bytes', 0) for v in cur.values()))
        rows.append(dict(kind='protected_snapshot_128', tag=tag, n_files=len(cur),
                         total_bytes=total, unchanged=True, files=cur))
        print('SNAPSHOT', tag, len(cur), 'files', total, 'bytes', flush=True)
    for tag, d, kind in [
        ('v118', ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118', 'protected_v118_snapshot_125'),
        ('v123', ROOT / 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123', 'protected_v123_snapshot_125')]:
        src_file = ROOT / 'exp_opt/exp_opt125/results/step1_integrity125.jsonl'
        pv = next(r for r in (json.loads(l) for l in open(src_file) if l.strip())
                  if r.get('kind') == kind)
        cur = files_snapshot(d)
        assert len(cur) == 48, (tag, len(cur))
        assert set(cur) == set(pv['files']), (tag, set(cur) ^ set(pv['files']))
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        total = int(sum(v.get('bytes', 0) for v in cur.values()))
        rows.append(dict(kind='protected_snapshot_128', tag=tag, n_files=len(cur),
                         total_bytes=total, unchanged=True, files=cur))
        print('SNAPSHOT', tag, len(cur), 'files', total, 'bytes', flush=True)
    base_commit = subprocess.run(['git', 'rev-parse', '4a5f6d0^{commit}'], cwd=str(ROOT),
                                 capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', 'diff', '--quiet', base_commit, '--'] + ENGINE_FILES,
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, ('engine modified vs 4a5f6d0', r.stderr, r.stdout)
    hashes = {rel: sha256_file(ROOT / rel) for rel in ENGINE_FILES}
    eng_base = next(x for x in base if x.get('kind') == 'protected_baseline128_engine')
    assert hashes == eng_base['sha256'], 'engine sha changed vs exp128 baseline'
    rows.append(dict(kind='engine_unchanged128', base_commit_short='4a5f6d0',
                     base_commit=base_commit, paths=ENGINE_FILES, sha256=hashes,
                     unchanged_vs_4a5f6d0=True, unchanged_vs_exp128_baseline=True))
    print('ENGINE unchanged vs', base_commit[:12], hashes['welq/engine/qwen4_engine.py'][:16], flush=True)
    with open(RES / 'protected_md5_128.jsonl', 'w') as fh:
        for r in rows: fh.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROTECTED128 DONE', flush=True)


if __name__ == '__main__':
    main()
