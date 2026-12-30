"""exp164 cleanup: purge BF16 source shards, teacher caches, scratch; retain/remove ckpt per decision."""
from __future__ import annotations
import os, sys, json, shutil, argparse, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import common164 as C


def remove(p):
    p = Path(p)
    if not p.exists(): return 0
    if p.is_dir() and not p.is_symlink():
        n = 0
        for f in p.rglob('*'):
            if f.is_file() or f.is_symlink():
                try: n += f.stat().st_size
                except OSError: pass
        shutil.rmtree(p); return int(n)
    n = p.stat().st_size; p.unlink(); return int(n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt-decision', choices=['keep164', 'remove164'], required=True)
    args = ap.parse_args()
    t0 = time.time(); out = C.RES / 'step8_cleanup164.jsonl'
    if out.exists(): out.unlink()
    free0 = C.disk_free_gib(); actions = []
    paths = [
        ('bf16_hf', ROOT / 'hf_cache/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B'),
        ('wt2_teacher_cfg', C.TEACHER_WT2),
        ('stage3_val_teacher_lp', C.WORK / 'val_teacher_lp_w9.npy'),
        ('stage3_val_teacher_man', C.WORK / 'val_teacher_w9.json'),
        ('tail_teacher_lp', C.WORK / 'tail_teacher_logprobs.npy'),
        ('tail_teacher_man', C.WORK / 'tail_teacher_manifest.json'),
        ('tail_scratch_tmp', C.WORK / 'tmp'),
    ]
    for tag, p in paths:
        n = remove(p); actions.append(dict(tag=tag, path=str(p), bytes=int(n), deleted=bool(n)))
    if C.WORK.exists():
        for pat in ('tail_hidden164_*.pt', 'tail_hidden164_*.npz', 'orig_scales164_*', 'streams164_*', 'streams_surg164_*',
                    'stage3_candidates164_*', 'progress_surg164_*.json', 'build_meta164_*',
                    '*.tmp', '*.bak', '*.log'):
            for p in sorted(C.WORK.glob(pat)):
                n = remove(p); actions.append(dict(tag='scratch', path=str(p), bytes=int(n), deleted=bool(n)))
        for d in sorted(C.WORK.glob('extbuild*')):
            n = remove(d); actions.append(dict(tag='extbuild', path=str(d), bytes=int(n), deleted=bool(n)))
        for d in sorted(C.WORK.glob('audit*')):
            n = remove(d); actions.append(dict(tag='audit_build', path=str(d), bytes=int(n), deleted=bool(n)))
    # checkpoints decision
    if args.ckpt_decision == 'keep164':
        n = remove(C.EXP151 / 'work/ckpt')
        actions.append(dict(tag='superseded_exp151_ckpt', path=str(C.EXP151 / 'work/ckpt'), bytes=int(n), deleted=bool(n)))
    else:
        n = remove(C.WORK / 'ckpt')
        actions.append(dict(tag='rejected_exp164_ckpt', path=str(C.WORK / 'ckpt'), bytes=int(n), deleted=bool(n)))
    free1 = C.disk_free_gib()
    deleted = sum(a['bytes'] for a in actions)
    rec = dict(kind='cleanup164', ckpt_decision=args.ckpt_decision,
               free_before_gib=free0, free_after_gib=free1, deleted_bytes=int(deleted),
               actions=actions,
               exp151_ckpt_present=(C.EXP151 / 'work/ckpt').exists(),
               exp164_ckpt_present=(C.WORK / 'ckpt').exists(),
               protected_teacher_cache_present=(C.TEACHER / 'CACHE_MANIFEST.json').exists(),
               pass_free=bool(free1 >= 280.0), wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('CLEANUP164', json.dumps({k: rec[k] for k in ('ckpt_decision','free_before_gib','free_after_gib','deleted_bytes','pass_free')}), flush=True)


if __name__ == '__main__':
    main()
