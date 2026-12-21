"""exp140 Step 0 pre-flight: remove already-evaluated Honkware Nemotron hf_cache copies; verify >=82 GiB free."""
from __future__ import annotations
import os, sys, json, time, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import common140 as C

TAGS = ['models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-3.0bpw',
        'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-3.0bpw-H5']


def main():
    out = C.RES / 'step0_disk140.jsonl'
    if out.exists(): out.unlink()
    assert (C.EXP139 / 'results' / 'step2_eval_honk139.jsonl').exists()
    assert (C.EXP139 / 'results' / 'step2_eval_honksc139.jsonl').exists()
    free0 = C.disk_free_gib()
    C.append(out, dict(kind='disk_free_before140', free_gib=free0, ts=time.time()))
    HUB = C.HFHUB
    refs = {}
    for sn in HUB.glob('models--*/snapshots/*'):
        seen = set()
        for f in sn.iterdir():
            if f.is_file() or f.is_symlink():
                rp = os.path.realpath(f)
                if rp not in seen:
                    refs[rp] = refs.get(rp, 0) + 1; seen.add(rp)
    deleted = []
    for tag in TAGS:
        d = HUB / tag
        if not d.exists():
            continue
        blobs = []
        for sn in (d / 'snapshots').glob('*'):
            for f in sn.iterdir():
                if f.is_file() or f.is_symlink():
                    rp = os.path.realpath(f)
                    if (refs.get(rp, 0) <= 1 and rp.startswith(os.path.realpath(str(HUB / 'blobs')) + os.sep)
                            and os.path.exists(rp)):
                        blobs.append(rp)
        shutil.rmtree(d)
        nb = 0
        for rp in sorted(set(blobs)):
            sz = os.stat(rp).st_size; os.unlink(rp); nb += sz
        deleted.append(dict(tag=tag, blob_bytes=int(nb)))
        C.append(out, dict(kind='delete_honk_cache140', tag=tag, blob_bytes=int(nb)))
    for bd in (HUB / 'blobs').iterdir():
        if bd.is_dir() and not any(bd.iterdir()):
            bd.rmdir()
    free1 = C.disk_free_gib()
    rec = dict(kind='disk_gate140', free_before_gib=free0, free_after_gib=free1,
               reclaimed_gib=round(free1 - free0, 3), gate_gib=82.0,
               pass_free=bool(free1 >= 82.0), deleted=deleted)
    C.append(out, rec)
    print('DISK140', json.dumps(rec), flush=True)
    assert free1 >= 82.0, free1


if __name__ == '__main__':
    main()
