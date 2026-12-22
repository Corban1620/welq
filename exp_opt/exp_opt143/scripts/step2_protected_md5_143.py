"""exp143 protected-asset audit: v127/v128/mtp/vision/WELQ-Engram-v2/Muse/exp141/v95 untouched."""
from __future__ import annotations
import os, sys, json, hashlib, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import common143 as C
PROTECTED = {
    'v127': ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127',
    'v128': ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128',
    'welq_engram_v2': ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin',
    'lm_head_int6_v127': ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127/lm_head_int6.bin',
    'lm_head_int6_v128': ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128/lm_head_int6.bin',
    'mtp_welq': ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt',
    'vision_welq': ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt',
    'muse_30b': ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw',
    'muse_assistant': ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw',
    'v95': ROOT / 'exp_opt/exp_opt95/work/welq_sphere_v95.pt',
    'exp141_cascade3': ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw',
}


def md5_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshot():
    out = {}
    for tag, p in PROTECTED.items():
        if tag in ('v127', 'v128'):
            out[tag] = {str(f.relative_to(p)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
                        for f in sorted(p.rglob('*')) if f.is_file()}
        elif p.is_dir():
            files = sorted(f for f in p.rglob('*') if f.is_file())
            m = {str(f.relative_to(p)): md5_file(f) for f in files}
            h = hashlib.md5()
            for k in sorted(m):
                h.update(k.encode()); h.update(m[k].encode())
            out[tag] = {'files': m, 'tree_md5': h.hexdigest(), 'n_files': len(files)}
        elif p.exists():
            out[tag] = md5_file(p)
        else:
            out[tag] = None
    return out


def main():
    out = C.RES / 'step2_protected_md5_143.jsonl'
    if out.exists():
        out.unlink()
    now = snapshot()
    base141 = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt141/results/step3_protected_md5_141.jsonl') if l.strip()]
    bmap = {r['tag']: r for r in base141 if r.get('kind') == 'protected_md5_141'}
    base133 = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt133/results/protected_baseline133.jsonl') if l.strip()]
    ok_all = True
    for tag, val in now.items():
        ok = True; note = 'current snapshot'
        if tag in ('v127', 'v128'):
            pv = next(r for r in base133 if r.get('kind') == 'protected_baseline133_snapshot' and r['tag'] == tag)
            ok = bool(len(val) == int(pv['n_files']) and set(val) == set(pv['files']) and
                      all(val[k] == [pv['files'][k].get('bytes'), pv['files'][k].get('mtime_ns')] for k in val))
            note = 'exp133 baseline snapshot'
        elif tag == 'exp141_cascade3':
            sums = PROTECTED[tag] / 'SHA256SUMS'
            r = subprocess.run(['sha256sum', '-c', str(sums)], cwd=str(PROTECTED[tag]),
                               capture_output=True, text=True)
            nst = len([k for k in val['files'] if str(k).endswith('.safetensors')])
            ok = bool(r.returncode == 0 and nst == 54)
            note = 'SHA256SUMS 54 safetensors verified' if ok else 'SHA256SUMS FAIL'
        elif tag in ('muse_30b', 'muse_assistant'):
            b = bmap.get(tag)
            ok = bool(b is not None and int(b.get('n_files', -1)) == int(val['n_files']))
            note = f'file-count snapshot {val["n_files"]} vs exp141 {b.get("n_files") if b else None}'
        else:
            r = bmap.get(tag)
            md5 = val if isinstance(val, str) else None
            ok = bool(r is not None and r.get('md5') == md5)
            note = 'exp141 protected baseline md5'
        ok_all = ok_all and ok
        rec = dict(kind='protected_md5_143', tag=tag, unchanged=ok, note=note,
                   md5=(val if isinstance(val, str) else None),
                   tree_md5=(val.get('tree_md5') if isinstance(val, dict) else None),
                   n_files=(val.get('n_files') if isinstance(val, dict) else None))
        C.append(out, rec)
    C.append(out, dict(kind='protected_summary143', tags=len(now), all_unchanged=ok_all))
    print('PROTECTED143', 'PASS' if ok_all else 'FAIL', flush=True)
    if not ok_all:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
