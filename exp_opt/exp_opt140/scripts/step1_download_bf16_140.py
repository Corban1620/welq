"""exp140 Step 1: pull BF16 Nemotron-Cascade-3-30B-A3B after >=82 GiB disk gate."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import common140 as C


def main():
    out = C.RES / 'step1_download_bf16_140.jsonl'
    if out.exists(): out.unlink()
    disk = [json.loads(l) for l in open(C.RES / 'step0_disk140.jsonl') if l.strip()]
    gate = [r for r in disk if r.get('kind') == 'disk_gate140'][-1]
    assert gate['pass_free'] and C.disk_free_gib() >= 82.0, (gate, C.disk_free_gib())
    from huggingface_hub import snapshot_download
    free0 = C.disk_free_gib(); t0 = time.time()
    C.append(out, dict(kind='bf16_download_start140', free_gib=free0, ts=time.time()))
    p = snapshot_download(repo_id=C.BF16_REPO, cache_dir=str(C.HFHUB), max_workers=8)
    snap = Path(p); total = 0; n = 0
    for f in snap.rglob('*'):
        if f.is_file():
            total += f.resolve().stat().st_size; n += 1
    rec = dict(kind='bf16_download_done140', repo=C.BF16_REPO, snapshot=str(snap), n_files=n,
               total_bytes=int(total), total_gib=round(total / 2**30, 3),
               free_before_gib=free0, free_after_gib=C.disk_free_gib(),
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('BF16 DOWNLOAD140 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
