"""exp139: delete BF16 hf_cache shards immediately after teacher cache + WELQ reload integrity PASS."""
from __future__ import annotations
import os, sys, json, shutil, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import common139 as C


def main():
    out = C.RES / 'step1_delete_bf16_139.jsonl'
    if out.exists(): out.unlink()
    fin = [json.loads(l) for l in open(C.RES / 'step1_finalize139.jsonl') if l.strip()]
    assert any(r.get('kind') == 'finalize139' and r.get('pass_all') for r in fin)
    tc = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tc['status'] == 'PASS'
    hubdir = C.HFHUB / 'models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B'
    free0 = C.disk_free_gib()
    snap = C.find_snap(C.BF16_SNAP)
    # count blob references across all hub snapshots; delete only exclusive BF16 blobs
    refs = {}
    for sn in C.HFHUB.glob('models--*/snapshots/*'):
        seen = set()
        for f in sn.iterdir():
            if f.is_file() or f.is_symlink():
                rp = os.path.realpath(f)
                if rp not in seen:
                    refs[rp] = refs.get(rp, 0) + 1; seen.add(rp)
    blobs = set()
    if snap is not None:
        for f in snap.rglob('*'):
            if f.is_file():
                rp = os.path.realpath(f)
                if rp.startswith(os.path.realpath(str(C.HFHUB / 'blobs')) + os.sep) and refs.get(rp, 0) <= 1:
                    blobs.add(rp)
    bytes_del = 0
    if hubdir.exists():
        shutil.rmtree(hubdir)
    for rp in sorted(blobs):
        if os.path.exists(rp):
            sz = os.stat(rp).st_size
            os.unlink(rp); bytes_del += sz
    # clean empty blob dirs
    for d in (C.HFHUB / 'blobs').iterdir():
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    free1 = C.disk_free_gib()
    assert not hubdir.exists()
    rec = dict(kind='delete_bf16_139', free_before_gib=free0, free_after_gib=free1,
               reclaimed_gib=round(free1 - free0, 3), blob_bytes=int(bytes_del),
               snapshot_deleted=str(snap), status='PASS')
    C.append(out, rec)
    print('DELETE BF16 139', rec, flush=True)


if __name__ == '__main__':
    main()
