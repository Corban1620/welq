"""exp162 disk cleanup and final checkpoint retention decision (no downloads)."""
from __future__ import annotations
import os, sys, json, argparse, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import common162 as C


def nuke(p):
    p = Path(p)
    if not p.exists(): return 0
    b = C.dir_bytes(p)
    if p.is_dir(): shutil.rmtree(p)
    else: p.unlink()
    return int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', action='store_true')
    ap.add_argument('--teacher', action='store_true')
    ap.add_argument('--tmp', action='store_true')
    ap.add_argument('--logs', action='store_true')
    ap.add_argument('--ckpt-decision', choices=['keep-new', 'keep-old', 'none'], default='none')
    args = ap.parse_args()
    out = C.RES / 'step4_cleanup162.jsonl'
    free0 = C.disk_free_gib(); freed = {}
    if args.source:
        freed['source_shards'] = nuke(C.SRC)
    if args.teacher:
        freed['teacher_hidden'] = nuke(C.TEACHER)
    if args.tmp:
        freed['tmp'] = nuke(C.TMP)
        freed['offload_tmp'] = nuke(C.WORK / 'offload')
        cand = 0
        for f in (C.WORK).glob('stage3_candidates162_*'):
            cand += int(f.stat().st_size); f.unlink()
        freed['stage3_candidates'] = cand
    if args.logs:
        lg = 0
        for f in (C.WORK).glob('*.out'):
            lg += int(f.stat().st_size); f.unlink()
        for f in (C.WORK).glob('*.log'):
            lg += int(f.stat().st_size); f.unlink()
        for d in (C.WORK / 'eval_logs', C.WORK / 'live_logs'):
            if d.exists(): lg += nuke(d)
        freed['work_logs'] = lg
    removed_tree = None; removed_bytes = 0
    if args.ckpt_decision == 'keep-new':
        old = C.EXP159_WORK / 'ckpt'
        removed_tree = str(old); removed_bytes = nuke(old)
        freed['superseded_exp159_ckpt'] = removed_bytes
        active = str(C.CKPT_ROOT)
    elif args.ckpt_decision == 'keep-old':
        new = C.CKPT_ROOT
        removed_tree = str(new); removed_bytes = nuke(new)
        freed['regressed_exp162_ckpt'] = removed_bytes
        active = str(C.EXP159_WORK / 'ckpt')
    else:
        active = 'unchanged'
    free1 = C.disk_free_gib()
    prior = sum(int(r.get('cumulative_freed_bytes', r.get('total_freed_bytes', 0)))
                for r in C.rows(out))
    rec = dict(kind='cleanup162', freed_bytes=freed,
               total_freed_bytes=int(sum(freed.values())),
               cumulative_freed_bytes=int(prior + sum(freed.values())),
               disk_free_before_gib=free0, disk_free_after_gib=free1,
               source_shards_present=len(list(C.SRC.glob('model-*.safetensors'))) if C.SRC.exists() else 0,
               teacher_present=bool(C.TEACHER.exists() and any(C.TEACHER.iterdir())),
               ckpt_decision=args.ckpt_decision, removed_tree=removed_tree,
               removed_bytes=int(removed_bytes), active_ckpt_tree=active,
               exp159_ckpt_present=(C.EXP159_WORK / 'ckpt').exists(),
               exp162_ckpt_present=C.CKPT_ROOT.exists(),
               disk_free_over_280gib=bool(free1 >= 280.0))
    C.append(out, rec)
    print('CLEANUP162', json.dumps(rec, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
