"""exp134 protected asset audit: verify v113/v95 MD5 + v127/v128/v125/v121/v118/v123
snapshots + mtp_welq.pt unchanged against the exp133 frozen baseline."""
import os, json, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt134/results'; RES.mkdir(parents=True, exist_ok=True)
BASE = ROOT / 'exp_opt/exp_opt133/results/protected_baseline133.jsonl'
OUT = RES / 'protected_md5_134.jsonl'


def md5_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def files_snapshot(d):
    out = {}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat()
            out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out


CKPTS = [('v127', 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'),
         ('v128', 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'),
         ('v125', 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'),
         ('v121', 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'),
         ('v118', 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'),
         ('v123', 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123')]


def main():
    base = [json.loads(l) for l in open(BASE) if l.strip()]
    rows = []
    for r in base:
        if r.get('kind') != 'protected_baseline133_md5':
            continue
        p = ROOT / r['path']
        m = md5_file(p)
        assert m == r['md5'], (r['tag'], m, r['md5'])
        rows.append(dict(kind='protected_md5_134', tag=r['tag'], path=r['path'],
                         bytes=int(p.stat().st_size), md5=m, expected_md5=r['md5'],
                         unchanged=True))
        print('MD5', r['tag'], m, 'unchanged', flush=True)
    bm = next(r for r in base if r.get('kind') == 'protected_baseline133_mtp')
    p = ROOT / bm['path']
    st = p.stat(); m = md5_file(p)
    assert m == bm['md5'] and int(st.st_size) == int(bm['bytes']) and int(st.st_mtime_ns) == int(bm['mtime_ns']), (m, bm)
    rows.append(dict(kind='protected_mtp_134', tag='mtp_welq', path=bm['path'],
                     bytes=int(st.st_size), md5=m, unchanged=True))
    print('MTP', m, 'unchanged', flush=True)
    for tag, rel in CKPTS:
        pv = next(r for r in base if r.get('kind') == 'protected_baseline133_snapshot' and r['tag'] == tag)
        cur = files_snapshot(ROOT / rel)
        assert len(cur) == int(pv['n_files']), (tag, len(cur), pv['n_files'])
        assert set(cur) == set(pv['files'])
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        rows.append(dict(kind='protected_snapshot_134', tag=tag, n_files=len(cur),
                         total_bytes=int(sum(v.get('bytes', 0) for v in cur.values())),
                         unchanged=True))
        print('SNAPSHOT', tag, len(cur), 'unchanged', flush=True)
    with open(OUT, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROTECTED134 DONE', flush=True)


if __name__ == '__main__':
    main()
