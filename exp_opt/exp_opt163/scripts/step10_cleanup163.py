"""exp163 cleanup: remove verification logs/temp only; keep results and locked checkpoints."""
from __future__ import annotations
import os, sys, json, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C


def nuke(p):
    p = Path(p)
    if not p.exists(): return 0
    b = int(sum(f.stat().st_size for f in p.rglob('*') if f.is_file())) if p.is_dir() else int(p.stat().st_size)
    if p.is_dir(): shutil.rmtree(p)
    else: p.unlink()
    return b


def main():
    out = C.RES / 'step10_cleanup163.jsonl'; out.unlink(missing_ok=True)
    free0 = C.disk_free_gib(); freed = {}
    w = C.WORK
    logs = 0
    if w.exists():
        for f in list(w.iterdir()):
            if f.is_file() and f.suffix in ('.log', '.out', '.json'):
                # keep no work json/log/out; work is scratch only
                logs += nuke(f)
            elif f.is_dir() and f.name in ('eval_logs', 'live_logs', 'tmp', 'offload'):
                logs += nuke(f)
    freed['work_scratch'] = logs
    # ensure no .pt anywhere under exp163 / locked exp162 checkpoints / welq
    pt = []
    for root in (C.EXP, C.EXP162 / 'work' / 'ckpt', ROOT / 'welq'):
        if root.exists():
            for pat in ('*.pt', '*.pth'):
                pt.extend(str(p.relative_to(ROOT)) for p in root.rglob(pat) if p.is_file())
    free1 = C.disk_free_gib()
    rec = dict(kind='cleanup163', freed_bytes=freed, total_freed_bytes=int(sum(freed.values())),
               disk_free_before_gib=free0, disk_free_after_gib=free1,
               disk_free_over_280gib=bool(free1 >= 280.0),
               exp162_ckpt_present=all(C.CKPT[t].exists() for t in C.TIERS),
               pt_files=pt[:20], zero_pt_files=bool(not pt),
               pass_all=bool(free1 >= 280.0 and all(C.CKPT[t].exists() for t in C.TIERS) and not pt))
    C.append(out, rec)
    print('CLEANUP163', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']: raise SystemExit(1)

if __name__ == '__main__':
    main()
