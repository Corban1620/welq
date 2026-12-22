"""exp145 cleanup: remove downloaded DSpine2 BF16 shards/cache, verify disk free."""
from __future__ import annotations
import os, sys, shutil, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT)]
from exp_opt.exp_opt145.scripts.common145 import RES, WORK, append, disk_free_gib

TARGETS = [WORK / 'dspine2_bf16']


def du_bytes(p: Path):
    if not p.exists(): return 0
    if p.is_file(): return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())


def main():
    out = RES / 'step10_cleanup145.jsonl'
    if out.exists(): out.unlink()
    before = disk_free_gib()
    removed = []
    for p in TARGETS:
        nb = du_bytes(p)
        if p.exists():
            if p.is_dir(): shutil.rmtree(p)
            else: p.unlink()
        removed.append(dict(path=str(p), bytes=nb, existed=bool(nb)))
    after = disk_free_gib()
    # also drop stale step3 parity logit scratch (not a result artifact)
    scratch = WORK / 'parity_logits145'
    nb = du_bytes(scratch)
    if scratch.exists(): shutil.rmtree(scratch)
    after2 = disk_free_gib()
    rec = dict(kind='cleanup145', disk_free_before_gib=before,
               removed=removed, removed_bytes=sum(x['bytes'] for x in removed),
               scratch_removed_bytes=nb, disk_free_after_gib=after2,
               min_free_gib=78.0, pass_disk=bool(after2 >= 78.0),
               bf16_shards_deleted=bool(not (WORK / 'dspine2_bf16').exists()))
    append(out, rec)
    print('[cleanup145] freed', round(rec['removed_bytes']/2**30,3), 'GiB disk free',
          before, '->', after2, 'pass', rec['pass_disk'] and rec['bf16_shards_deleted'], flush=True)
    if not (rec['pass_disk'] and rec['bf16_shards_deleted']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
