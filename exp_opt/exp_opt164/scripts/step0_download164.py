"""exp164 Step 0: single shared BF16 source pull (no competitor downloads)."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import common164 as C

def main():
    from huggingface_hub import snapshot_download
    out = C.RES / 'step0_download164.jsonl'
    t0 = time.time(); free0 = C.disk_free_gib()
    print('[download164] start', C.BF16_REPO, 'free', free0, flush=True)
    path = snapshot_download(repo_id=C.BF16_REPO, cache_dir=str(C.HFHUB), max_workers=8)
    rec = dict(kind='download164', repo=C.BF16_REPO, snapshot=path,
               wall_s=round(time.time() - t0, 1), free_before_gib=free0,
               free_after_gib=C.disk_free_gib())
    C.append(out, rec)
    print('DOWNLOAD164 DONE', rec, flush=True)

if __name__ == '__main__':
    main()
