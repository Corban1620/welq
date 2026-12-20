"""exp138 Step 2: download Honkware EXL3 2.5bpw baseline and assistant BF16 (after BF16 delete)."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import common138 as C
from huggingface_hub import snapshot_download


def dl(repo, tag, out):
    t0 = time.time(); free0 = C.disk_free_gib()
    p = snapshot_download(repo_id=repo, cache_dir=str(C.HFHUB), max_workers=8)
    snap = Path(p)
    total = 0
    for f in snap.glob('*'):
        try:
            if f.resolve().is_file():
                total += f.resolve().stat().st_size
        except Exception:
            pass
    rec = dict(kind='download138', tag=tag, repo=repo, snapshot=str(snap),
               total_bytes=int(total), total_gib=round(total / 2**30, 3),
               free_before_gib=free0, free_after_gib=C.disk_free_gib(),
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('DL138', tag, rec, flush=True)
    return snap


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--which', default='honk,assistant')
    args = ap.parse_args()
    out = C.RES / 'step2_download138.jsonl'
    # requirement: only after BF16 teacher cache + reload integrity pass and BF16 deleted
    assert not (C.HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B').exists(), 'delete BF16 first'
    tc = json.load(open('/dev/shm/exp138_teacher/CACHE_MANIFEST.json'))
    assert tc['status'] == 'PASS'
    for w in args.which.split(','):
        if w == 'honk':
            dl(C.HONK_REPO, 'honk', out)
        elif w == 'assistant':
            dl(C.ASSIST_REPO, 'assistant', out)


if __name__ == '__main__':
    main()
