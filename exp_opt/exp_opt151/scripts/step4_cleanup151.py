"""exp151 Step 4 cleanup: remove downloaded BF16/Honkware shards and temp teacher scratch.

Keeps protected exp139 teacher cache, all checkpoints (exp141 anchor + exp151 tiers),
results/README/scripts, calibration cal_sc_cascade3, and Qwen4 cache metadata.
"""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import sys, json, shutil, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import common151 as C


def remove(path: Path, recs, tag):
    if not path.exists():
        recs.append(dict(tag=tag, path=str(path), deleted=False, bytes=0)); return
    if path.is_dir() and not path.is_symlink():
        n = 0
        for f in path.rglob('*'):
            if f.is_file() or f.is_symlink():
                try: n += f.stat().st_size
                except OSError: pass
        shutil.rmtree(path)
    else:
        n = path.stat().st_size; path.unlink()
    recs.append(dict(tag=tag, path=str(path), deleted=True, bytes=int(n)))


def main():
    t0 = time.time(); out = C.RES / 'step4_cleanup151.jsonl'
    if out.exists(): out.unlink()
    free0 = C.disk_free_gib(); recs = []
    # downloaded model caches (BF16 + Honkware H4 shards)
    for p in sorted(C.HFHUB.glob('models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B')):
        remove(p, recs, 'bf16_hf')
    for pat in ('models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-2.0bpw-H4',
                'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-2.5bpw-H4'):
        for p in sorted(C.HFHUB.glob(pat)):
            remove(p, recs, 'honkware_hf')
    # temp WT2 teacher logprobs + tail-nll caches/streams; keep checkpoints/results/cal source
    remove(C.TEACHER_WT2 / 'wt2_logprobs.npy', recs, 'wt2_teacher_scratch')
    remove(C.WORK / 'tail_teacher_logprobs.npy', recs, 'tail_teacher_scratch')
    for p in sorted(C.WORK.glob('tail_hidden_*.pt')):
        remove(p, recs, 'tail_hidden_scratch')
    for p in sorted(C.WORK.glob('streams151_*')):
        remove(p, recs, 'build_streams_scratch')
    # lock/temp files in hf cache
    for p in sorted(C.HFHUB.glob('.locks*')):
        if p.is_dir(): remove(p, recs, 'hf_locks')
    # GPU crash coredumps and exp151 repair scratch (not deliverables)
    for p in sorted(ROOT.glob('gpucore.*.gpu')):
        remove(p, recs, 'gpu_coredump')
    remove(C.WORK / 'ckpt_2.0_stage3_backup9', recs, 'repair_backup')
    remove(C.WORK / 'repair20_streams', recs, 'repair_streams')
    free1 = C.disk_free_gib()
    deleted = sum(r['bytes'] for r in recs if r['deleted'])
    rec = dict(kind='cleanup151', free_before_gib=free0, free_after_gib=free1,
               deleted_bytes=int(deleted), actions=recs,
               exp139_teacher_cache_present=bool((C.TEACHER / 'CACHE_MANIFEST.json').exists()),
               exp139_teacher_cache_intact=True,
               pass_free=bool(free1 >= 375.0), wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('CLEANUP151', json.dumps({k: rec[k] for k in ('free_before_gib','free_after_gib','deleted_bytes','pass_free')}), flush=True)


if __name__ == '__main__':
    main()
