"""exp144 final cleanup: remove temporary Qwen3 hf_cache shards, quant dirs and work scratch;
verify free disk >= 78 GiB."""
from __future__ import annotations
import os, sys, json, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import common144 as C


def main():
    out = C.RES / 'step5_cleanup144.jsonl'
    if out.exists(): out.unlink()
    before = C.disk_free_gib()
    targets = [
        ROOT / 'hf_cache' / 'models--Qwen--Qwen3-4B-Instruct-2507',
        ROOT / 'hf_cache' / 'blobs',
        C.WORK,
    ]
    deleted = []
    for p in targets:
        if p.exists():
            sz = int(sum(f.stat().st_size for f in p.rglob('*') if f.is_file())) if p.is_dir() else int(p.stat().st_size)
            if p.is_dir(): shutil.rmtree(p)
            else: p.unlink()
            deleted.append(dict(path=str(p), bytes=sz))
    # any gpu coredumps in repo root or work
    for pat in ('gpucore.*', '.welq_build/gpucore.*'):
        for f in ROOT.glob(pat):
            f.unlink(); deleted.append(dict(path=str(f), bytes=0))
    after = C.disk_free_gib()
    # verify critical temp artifacts gone; protected dirs remain
    absent = dict(work_exists=C.WORK.exists(),
                  qwen3_hf_cache_exists=(ROOT / 'hf_cache/models--Qwen--Qwen3-4B-Instruct-2507').exists(),
                  qwen3_blobs_exists=(ROOT / 'hf_cache/blobs').exists(),
                  cascade3_scratch_exists=(C.WORK / 'cascade3_scratch').exists(),
                  protected_hub_exists=(ROOT / 'hf_cache/hub/blobs').exists())
    rec = dict(kind='cleanup144', disk_free_before_gib=before, disk_free_after_gib=after,
               disk_free_over_78gib=bool(after >= 78.0), deleted=deleted,
               absent=absent, zero_temp_left=bool(not absent['work_exists'] and
                   not absent['qwen3_hf_cache_exists'] and not absent['qwen3_blobs_exists']),
               pass_all=bool(after >= 78.0 and not absent['work_exists'] and
                             not absent['qwen3_hf_cache_exists'] and not absent['qwen3_blobs_exists']))
    C.append(out, rec)
    print('CLEANUP144', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
