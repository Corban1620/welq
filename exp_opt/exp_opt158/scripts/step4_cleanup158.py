"""exp158 disk choreography cleanup: source shards, teacher scratch, competitor caches."""
from __future__ import annotations
import os, sys, json, argparse, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import common158 as C


def nuke(p):
    p = Path(p)
    if not p.exists(): return 0
    b = C.dir_bytes(p)
    if p.is_dir():
        shutil.rmtree(p)
    else:
        p.unlink()
    return int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', action='store_true')
    ap.add_argument('--teacher', action='store_true')
    ap.add_argument('--comp', action='store_true')
    ap.add_argument('--tmp', action='store_true')
    args = ap.parse_args()
    if not any((args.source, args.teacher, args.comp, args.tmp)):
        args.source = args.teacher = args.comp = args.tmp = True
    out = C.RES / 'step4_cleanup158.jsonl'
    free0 = C.disk_free_gib()
    freed = {}
    if args.source:
        # remove all source weights (large mxfp4 shards) only; keep small config/tokenizer copies in src_root
        freed['source_shards'] = nuke(C.SRC)
        freed['source_root_copy'] = nuke(C.SRC_ROOT) if False else 0
    if args.teacher:
        freed['teacher_hidden'] = nuke(C.TEACHER)
    if args.comp:
        freed['comp_cache'] = nuke(C.WORK / 'comp_cache')
    if args.tmp:
        freed['tmp'] = nuke(C.TMP)
        freed['offload_tmp'] = nuke(C.WORK / 'offload')
        cand = 0
        for f in (C.WORK).glob('stage3_candidates158_*.pt'):
            cand += int(f.stat().st_size); f.unlink()
        freed['stage3_candidates'] = cand
    free1 = C.disk_free_gib()
    rec = dict(kind='cleanup158', freed_bytes=freed, total_freed_bytes=int(sum(freed.values())),
               disk_free_before_gib=free0, disk_free_after_gib=free1,
               source_shards_present=len(list(C.SRC.glob('model-*.safetensors'))) if C.SRC.exists() else 0,
               teacher_present=bool(C.TEACHER.exists()),
               comp_cache_present=bool((C.WORK / 'comp_cache').exists()))
    C.append(out, rec)
    print('CLEANUP158', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
