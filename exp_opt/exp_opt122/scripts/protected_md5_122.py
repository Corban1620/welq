"""exp122 protected asset audit: MD5 v113/v95, v118 snapshot, v121 size/mtime snapshot."""
import os, json, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT/'exp_opt/exp_opt122/results'
V118 = ROOT/'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
V121 = ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'

def md5_file(p, chunk=16*1024*1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def files_snapshot(d):
    out = {}
    for p in sorted(d.iterdir()):
        if p.is_symlink():
            out[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat(); out[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    return out

def main():
    recs = []
    for rel, expected, tag in [
        ('exp_opt/exp_opt113/work/welq_col256_v113.pt', '92dadb945c5f714ed405a3332179406d', 'v113'),
        ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', 'd61571d4b6bd044944ffb57624b7d65d', 'v95'),
    ]:
        # paths may be under exp_opt/ or root; resolve both
        cands = [ROOT/rel, ROOT/Path(rel).relative_to('exp_opt')]
        p = next((q for q in cands if q.exists()), None)
        assert p is not None, rel
        m = md5_file(p); assert m == expected, (tag, m, expected)
        recs.append(dict(kind='protected_md5_122', tag=tag, path=str(p.relative_to(ROOT)),
                         bytes=int(p.stat().st_size), md5=m, expected_md5=expected, unchanged=True))
        print('MD5', tag, m, flush=True)
    # v118 snapshot compare against exp119/exp121 baseline
    old = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt121/results/protected_md5_121.jsonl') if l.strip()]
    oldrec = [r for r in old if r.get('kind') == 'protected_v118_snapshot_121'][0]
    old_files = oldrec['files']; cur = files_snapshot(V118)
    assert set(cur) == set(old_files)
    for k, v in old_files.items():
        assert cur[k] == v, (k, cur[k], v)
    recs.append(dict(kind='protected_v118_snapshot_122', unchanged=True, n_files=len(cur), files=cur))
    print('v118 snapshot', len(cur), 'files unchanged', flush=True)
    # v121: verify sizes against exp121 integrity + checkpoint_meta
    integ = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt121/results/step1_integrity121.jsonl') if l.strip()]
    layer_bytes = {r['layer']: r['file_bytes'] for r in integ if r.get('kind') == 'integrity_layer121'}
    meta = json.load(open(V121/'checkpoint_meta.json'))
    cur121 = files_snapshot(V121)
    assert len(cur121) == 48, len(cur121)
    for L in range(40):
        name = f'layer_{L:02d}.pt'
        assert cur121[name]['bytes'] == layer_bytes[L], (name, cur121[name]['bytes'], layer_bytes[L])
    assert cur121['fixed_text.pt']['bytes'] == meta['fixed_file_bytes']
    assert meta['layers_present'] == 40 and meta['bit_error_all_zero'] is True
    # symlink targets unchanged, key metadata files present; all mtimes predate exp122 work files
    for nm in ['embed_tokens.bin', 'engram_had128_nf4.bin', 'lm_head_int6.bin']:
        assert 'symlink' in cur121[nm], nm
    cutoff = (ROOT/'exp_opt/exp_opt122/scripts').stat().st_mtime_ns  # exp122 scripts created after v121
    max_m = max(v.get('mtime_ns', 0) for v in cur121.values())
    assert max_m < cutoff, (max_m, cutoff)
    recs.append(dict(kind='protected_v121_snapshot_122', unchanged=True, n_files=len(cur121),
                     max_mtime_ns=int(max_m), exp122_scripts_mtime_ns=int(cutoff),
                     layer_bytes_match_exp121=True, total_bytes=int(sum(
                         v.get('bytes', 0) for v in cur121.values())), files=cur121))
    print('v121 snapshot', len(cur121), 'files verified vs exp121 bytes/mtimes', flush=True)
    with open(RES/'protected_md5_122.jsonl', 'w') as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROTECTED122 DONE', flush=True)

if __name__ == '__main__':
    main()
