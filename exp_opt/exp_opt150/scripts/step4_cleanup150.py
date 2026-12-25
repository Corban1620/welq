"""exp150: delete BF16 teacher download, Honkware downloads, teacher scratch; assert free >=390 GiB."""
from __future__ import annotations
import os, sys, json, time, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C

def dir_size(p):
    if not p.exists(): return 0
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())

def main():
    out = C.RES / 'step4_cleanup150.jsonl'
    if out.exists(): out.unlink()
    free0 = C.disk_free_gib()
    targets = [
        C.HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B',
        C.HFHUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-SC-2.0bpw',
        C.HFHUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw',
        C.TEACHER,
        C.WORK / 'cal' / 'gen',
        Path('/dev/shm/exp150_20_x_t.npy'), Path('/dev/shm/exp150_20_x_q.npy'),
        Path('/dev/shm/exp150_225_x_t.npy'), Path('/dev/shm/exp150_225_x_q.npy'),
        Path('/dev/shm/exp150_30_x_t.npy'), Path('/dev/shm/exp150_30_x_q.npy'),
    ]
    hub = C.HFHUB
    del_model_dirs = {str(p) for p in targets if p.parent == hub and p.name.startswith('models--')}
    # keep references of every model dir that remains (e.g. Qwen4)
    keep_real = set()
    for md in hub.glob('models--*'):
        if str(md) in del_model_dirs:
            continue
        for f in md.rglob('*'):
            if f.is_file() or f.is_symlink():
                try:
                    keep_real.add(str(f.resolve()))
                except Exception:
                    pass
    removed = []
    for p in targets:
        if not p.exists() and not p.is_symlink():
            continue
        sz = dir_size(p) if p.is_dir() else p.stat().st_size
        if p.is_dir() and not p.is_symlink(): shutil.rmtree(p)
        else: p.unlink()
        removed.append(dict(path=str(p.relative_to(ROOT) if str(p).startswith(str(ROOT)) else str(p)),
                            bytes=int(sz)))
    # sweep unreferenced shared HF blob files (new hub layout stores real bytes in hub/blobs)
    blob_dir = hub / 'blobs'
    freed_blobs = 0; n_blobs = 0
    if blob_dir.exists():
        for f in blob_dir.rglob('*'):
            if f.is_file() or f.is_symlink():
                try:
                    rp = str(f.resolve())
                except Exception:
                    rp = str(f)
                if rp not in keep_real and str(f.resolve()) not in keep_real:
                    try:
                        sz = f.stat().st_size if not f.is_symlink() else 0
                        f.unlink(); freed_blobs += sz; n_blobs += 1
                    except Exception:
                        pass
    removed.append(dict(path=str(blob_dir.relative_to(ROOT)), bytes=int(freed_blobs), n_files=int(n_blobs),
                        note='unreferenced shared HF blobs outside kept Qwen4 model'))
    free1 = C.disk_free_gib()
    rec = dict(kind='cleanup150', free_before_gib=free0, free_after_gib=free1,
               freed_gib=round(free1 - free0, 3), removed=removed,
               free_ge_390=bool(free1 >= 390.0), wall_s=round(time.time() * 0, 1))
    C.append(out, rec)
    print('CLEANUP150', json.dumps({k: rec[k] for k in ('free_before_gib','free_after_gib','freed_gib','free_ge_390')}, sort_keys=True), flush=True)
    if free1 < 390.0: raise SystemExit(1)

if __name__ == '__main__':
    main()
