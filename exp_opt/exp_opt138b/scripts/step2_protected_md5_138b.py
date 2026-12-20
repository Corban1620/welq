"""exp137 protected asset audit: v127/v128 snapshots (incl. WELQ-Engram-v2 + INT6 lmhead),
mtp_welq.pt and shared vision_welq.pt unchanged vs frozen baseline; v113/v95 MD5 unchanged."""
import os, json, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt138b/results'; RES.mkdir(parents=True, exist_ok=True)
BASE = ROOT / 'exp_opt/exp_opt133/results/protected_baseline133.jsonl'
OUT = RES / 'step2_protected_md5_138b.jsonl'
VISION_MD5 = '23db3f26649d4aed0485fa40c8f5e43e'
CKPTS = [('v127', 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'),
         ('v128', 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128')]


def md5_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def files_snapshot(d):
    out = {}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat(); out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out


def main():
    base = [json.loads(l) for l in open(BASE) if l.strip()]
    rows = []
    for tag, rel in CKPTS:
        pv = next(r for r in base if r.get('kind') == 'protected_baseline133_snapshot' and r['tag'] == tag)
        cur = files_snapshot(ROOT / rel)
        assert len(cur) == int(pv['n_files']) and set(cur) == set(pv['files']), (tag, len(cur), pv['n_files'])
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        rows.append(dict(kind='protected_snapshot_138b', tag=tag, n_files=len(cur),
                         total_bytes=int(sum(v.get('bytes', 0) for v in cur.values())), unchanged=True))
        print('SNAPSHOT', tag, len(cur), 'unchanged', flush=True)
    bm = next(r for r in base if r.get('kind') == 'protected_baseline133_mtp')
    p = ROOT / bm['path']; st = p.stat(); m = md5_file(p)
    assert m == bm['md5'] and int(st.st_size) == int(bm['bytes']) and int(st.st_mtime_ns) == int(bm['mtime_ns'])
    rows.append(dict(kind='protected_mtp_138b', tag='mtp_welq', path=bm['path'],
                     bytes=int(st.st_size), md5=m, unchanged=True))
    print('MTP', m, 'unchanged', flush=True)
    vp = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
    vm = md5_file(vp)
    assert vm == VISION_MD5 and int(vp.stat().st_size) == 893244337, (vm, vp.stat().st_size)
    rows.append(dict(kind='protected_vision_138b', tag='vision_welq',
                     path='exp_opt/exp_opt132/work/vision_welq.pt',
                     bytes=int(vp.stat().st_size), md5=vm, expected_md5=VISION_MD5, unchanged=True))
    print('VISION', vm, 'unchanged', flush=True)
    for r in base:
        if r.get('kind') != 'protected_baseline133_md5':
            continue
        p = ROOT / r['path']
        if not p.exists():
            continue
        m = md5_file(p)
        assert m == r['md5'], (r['tag'], m, r['md5'])
        rows.append(dict(kind='protected_md5_138b', tag=r['tag'], path=r['path'],
                         bytes=int(p.stat().st_size), md5=m, expected_md5=r['md5'], unchanged=True))
        print('MD5', r['tag'], m, 'unchanged', flush=True)
    with open(OUT, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROTECTED138B DONE', flush=True)

if __name__ == '__main__':
    main()
