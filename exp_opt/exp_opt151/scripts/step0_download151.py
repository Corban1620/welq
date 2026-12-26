"""exp151 Step 0: single shared BF16 pull + Honkware SC-2.0/2.5-H4 weight pulls."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import sys, json, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import common151 as C


def main():
    from huggingface_hub import snapshot_download
    out = C.RES / 'step0_download151.jsonl'
    if out.exists(): out.unlink()
    repos = [(C.BF16_REPO, 'bf16'), (C.HONK20_REPO, 'honk20'), (C.HONK25_REPO, 'honk25')]
    for repo, tag in repos:
        t0 = time.time(); free0 = C.disk_free_gib()
        print('[download151] start', tag, repo, 'free', free0, flush=True)
        path = snapshot_download(repo_id=repo, cache_dir=str(C.HFHUB), max_workers=8)
        rec = dict(kind='download151', tag=tag, repo=repo, snapshot=path,
                   wall_s=round(time.time() - t0, 1), free_before_gib=free0,
                   free_after_gib=C.disk_free_gib())
        C.append(out, rec)
        print('[download151] done', tag, rec, flush=True)


if __name__ == '__main__':
    main()
