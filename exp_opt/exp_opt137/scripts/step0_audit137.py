"""exp137 Step0 follow-up: corrected read-only size audit of superseded v121/v123/v125
and hf_cache (after cleanup script) + disk/df summary. Does not delete anything."""
from __future__ import annotations
import json, os, subprocess, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt137/results'; OUT = RES / 'step0_disk137.jsonl'


def dir_bytes(p):
    p = Path(p)
    if not p.exists():
        return 0
    r = subprocess.run(['du', '-s', '--block-size=1', str(p.resolve())],
                       capture_output=True, text=True, timeout=300)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout.strip() else 0


def free_b(where):
    st = os.statvfs(str(where)); return int(st.f_bavail * st.f_frsize)


def main():
    # keep all original rows except the two broken 0-byte 121/123 audit rows
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    keep = []
    for r in rows:
        if (r.get('kind') == 'readonly_size_audit137' and
                r.get('path') in ('exp_opt/exp_opt121/work', 'exp_opt/exp_opt123/work')):
            continue
        keep.append(r)
    audit = [
        ('exp_opt/exp_opt121/work', '/home/corba/exp121_work', 'superseded v121 local files (shared asset symlinks dangling after exp118 cleanup)'),
        ('exp_opt/exp_opt123/work', '/home/corba/exp123_work', 'superseded v123 local files (shared asset symlinks dangling after exp118 cleanup)'),
        ('exp_opt/exp_opt125/work', '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work', 'superseded v125, not deleted per exp137 rule'),
        ('hf_cache', None, 'shared HF cache, read-only audit'),
    ]
    for rel, real, note in audit:
        p = ROOT / rel
        b = dir_bytes(real or p)
        keep.append(dict(kind='readonly_size_audit137', path=rel, realpath=(real or str(p)),
                         du_bytes=b, du_gib=round(b / 2**30, 3), deleted=False, note=note))
    # latest disk state
    repo_free = free_b(ROOT); home_free = free_b('/')
    keep.append(dict(kind='disk_audit137', repo_free_gib=round(repo_free / 2**30, 4),
                     home_fs_free_gib=round(home_free / 2**30, 4),
                     v127_bytes=dir_bytes(ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'),
                     v128_bytes=dir_bytes(ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128')))
    with open(OUT, 'w') as f:
        for r in keep:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('STEP0 AUDIT137 DONE', flush=True)


if __name__ == '__main__':
    main()
