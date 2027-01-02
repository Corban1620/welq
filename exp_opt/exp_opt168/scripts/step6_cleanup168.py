"""exp168 closeout cleanup: delete BF16 source, competitor downloads, teacher caches,
and work scratch; keep only permanent checkpoints; report exact sizes + free disk."""
from __future__ import annotations
import os, sys, json, shutil, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C


def dir_bytes(p):
    p = Path(p)
    if not p.exists(): return 0
    if p.is_file(): return int(p.stat().st_size)
    tot = 0
    for f in p.rglob('*'):
        if f.is_file() and not f.is_symlink():
            tot += int(f.stat().st_size)
    return tot


def main():
    out = C.RES / 'step6_cleanup168.jsonl'
    out.unlink(missing_ok=True)
    work = C.EXP / 'work'
    keep = {'ckpt'}
    free0 = C.disk_free_gib()
    removed = []
    for child in sorted(work.iterdir()):
        if child.name in keep:
            continue
        b = dir_bytes(child)
        t0 = time.time()
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
        rec = dict(kind='cleanup168_item', path=str(child.relative_to(ROOT)), bytes=int(b),
                   gib=round(b / 2**30, 3), wall_s=round(time.time() - t0, 2))
        removed.append(rec); C.append(out, rec)
    # remove __pycache__ in exp scripts/results work leftovers
    for pc in list((C.SCRIPTS).glob('__pycache__')):
        shutil.rmtree(pc, ignore_errors=True)
    # permanent checkpoint sizes
    ck = {}
    for tier, d in C.CKPT.items():
        files = sorted(f for f in d.iterdir() if f.is_file())
        meta = json.loads((d / 'checkpoint_meta.json').read_text())
        ck[tier] = dict(path=str(d), n_files=len(files),
                        bytes_exact=int(sum(int(f.stat().st_size) for f in files)),
                        bytes_meta_total=int(meta['total_with_vision_bytes']),
                        bytes_meta_text=int(meta['text_bytes']),
                        vision_bytes=int(meta['vision_bytes']),
                        gib=round(sum(int(f.stat().st_size) for f in files) / 2**30, 3))
    total_removed = sum(r['bytes'] for r in removed)
    free_after = C.disk_free_gib()
    rec = dict(kind='cleanup168_summary', removed_total_bytes=int(total_removed),
               removed_total_gib=round(total_removed / 2**30, 3),
               disk_free_gib_before=free0, disk_free_gib_after=free_after,
               checkpoints=ck,
               ckpt_total_bytes=sum(v['bytes_exact'] for v in ck.values()),
               ckpt_total_gib=round(sum(v['bytes_exact'] for v in ck.values()) / 2**30, 3),
               work_children=[p.name for p in sorted(work.iterdir())], pass_=bool(free_after > free0))
    C.append(out, rec)
    print('CLEANUP168', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
