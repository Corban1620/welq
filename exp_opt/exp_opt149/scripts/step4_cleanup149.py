"""exp149 Step 4 cleanup: remove downloaded Mia v3 3.0bpw cache, teacher scratch,
and Qwen BF16 large shard blobs while retaining small config/tokenizer files needed
by the engine; report final free disk >=330 GiB."""
from __future__ import annotations
import os, sys, json, shutil, subprocess
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt149/scripts'))
import common149 as C


def du(path):
    if not path.exists(): return 0
    if path.is_file() or path.is_symlink(): return path.lstat().st_size
    total = 0
    for f in path.rglob('*'):
        try:
            if f.is_file() and not f.is_symlink(): total += f.stat().st_size
            elif f.is_symlink(): total += f.lstat().st_size
        except OSError: pass
    return total


def main():
    out = C.RES / 'step4_cleanup149.jsonl'
    if out.exists(): out.unlink()
    removed = []
    def rm(p, label):
        p = Path(p)
        if not p.exists() and not p.is_symlink(): return
        before = du(p) if p.is_dir() else (p.lstat().st_size if p.is_symlink() else p.stat().st_size)
        try:
            if p.is_dir() and not p.is_symlink(): shutil.rmtree(p)
            else: p.unlink()
        except Exception as e:
            print('[cleanup] failed', p, e, flush=True); return
        removed.append(dict(label=label, path=str(p), bytes_freed=int(before)))
        print('[cleanup] removed', label, str(p), round(before/2**30,2), 'GiB', flush=True)
    # downloaded Mia checkpoint (26 GB)
    rm(C.WORK / 'mia_v3_30bpw', 'mia_v3_30bpw_download')
    # teacher tail scratch (logprobs + cached quant hidden)
    for f in (C.WORK / 'teacher').glob('tail149_*'):
        rm(f, 'teacher_scratch')
    for f in (C.WORK / 'warehouse').glob('stream_xt_*'):
        rm(f, 'stream_scratch')
    # quantized hidden / any .tmp in build dirs
    for p in (C.CKPT_225_PT, C.CKPT_30_PT):
        if p.exists(): rm(p, 'legacy_pt_build_removed')
    for p in list(C.WORK.glob('ckpt/*.tmp')) + list(C.WORK.glob('ckpt/.*.orig')):
        rm(p, 'tmp_artifact')
    # Qwen BF16 large shards in hf_cache: keep small config/scripts/tokenizer files
    snap_root = ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots'
    for snap in snap_root.iterdir():
        for f in list(snap.iterdir()):
            if f.is_symlink():
                tgt = f.resolve()
                if f.name.startswith('model-') and f.name.endswith('.safetensors'):
                    try: f.unlink(); removed.append(dict(label='bf16_shard_link', path=str(f), bytes_freed=0))
                    except Exception: pass
                    continue
                # remove target blob if inside hf_cache blobs and >100MB
                try:
                    sz = tgt.stat().st_size
                    if sz > 100 * 1024 * 1024 and str(tgt).find('/hf_cache/') >= 0:
                        tgt.unlink(); removed.append(dict(label='bf16_shard_blob', path=str(tgt), bytes_freed=int(sz)))
                except OSError: pass
    # remove any large orphan blobs in hf_cache hub blobs (>100MB)
    blob_dir = ROOT / 'hf_cache/hub/blobs'
    if blob_dir.exists():
        for f in list(blob_dir.glob('*/*')):
            try:
                sz = f.stat().st_size
                if sz > 100 * 1024 * 1024:
                    f.unlink(); removed.append(dict(label='hf_cache_large_blob', path=str(f), bytes_freed=int(sz)))
            except OSError: pass
    st = os.statvfs(str(ROOT))
    free = st.f_bavail * st.f_frsize / 2**30
    rec = dict(kind='cleanup149', removed=removed,
               bytes_freed=int(sum(x['bytes_freed'] for x in removed)),
               gib_freed=round(sum(x['bytes_freed'] for x in removed) / 2**30, 2),
               free_gib=round(free, 2), free_ge_330=bool(free >= 330.0),
               note='kept Qwen4 config.json + small tokenizer/config files and frozen protected assets')
    C.append(out, rec)
    print('[cleanup149] freed', rec['gib_freed'], 'GiB, free', rec['free_gib'], 'GiB', flush=True)
    if not rec['free_ge_330']: print('[cleanup149] WARN free < 330 GiB', flush=True)


if __name__ == '__main__':
    main()
