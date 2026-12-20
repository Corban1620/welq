"""exp138 Step 1: record BF16 asset metadata + safe BF16 cache deletion after gates."""
from __future__ import annotations
import os, sys, json, time, shutil, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import common138 as C


def record_download():
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    files = sorted(snap.glob('*'))
    tot = sum(p.lstat().st_size if p.is_symlink() else p.stat().st_size for p in files)
    # symlink target real size
    tot = 0
    for p in files:
        try:
            rp = p.resolve()
            tot += rp.stat().st_size if rp.is_file() else 0
        except Exception:
            pass
    rec = dict(kind='bf16_download138', repo=C.BF16_REPO, license='Apache-2.0', gated=False,
               snapshot=str(snap), n_files=len(files), total_bytes=int(tot),
               total_gib=round(tot / 2**30, 3), disk_free_gib=C.disk_free_gib(),
               tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
               config_sha256=C.sha256_file(snap / 'config.json'),
               timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    C.append(C.RES / 'step1_assets138.jsonl', rec)
    return rec


def delete_bf16():
    out = C.RES / 'step1_assets138.jsonl'
    # hard requirements: teacher cache manifest and finalize integrity pass must both exist
    tc = json.load(open('/dev/shm/exp138_teacher/CACHE_MANIFEST.json'))
    assert tc['kind'] == 'teacher_cache138' and tc['status'] == 'PASS', tc
    fin = [json.loads(l) for l in open(C.RES / 'step1_finalize138.jsonl') if l.strip()]
    fsum = [r for r in fin if r.get('kind') == 'finalize138'][-1]
    assert fsum['pass_all'] and fsum['bit_error_max'] == 0.0 and fsum['layers'] == 52, fsum
    free_before = C.disk_free_gib()
    # delete only the Muse BF16 repo cache tree (never Qwen cache or results/scripts)
    repo_dir = C.HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B'
    assert repo_dir.exists()
    assert str(repo_dir).endswith('models--meta-models--Muse-Glimmer-1.5-30B')
    # Shared-blob Hub cache: snapshot symlinks may point into hf_cache/hub/blobs/xx/hash.
    targets = set()
    for p in repo_dir.rglob('*'):
        if p.is_symlink():
            try:
                rp = p.resolve()
            except Exception:
                continue
            if str(rp).startswith(str(C.HFHUB)) and repo_dir not in rp.parents:
                targets.add(rp)
    shutil.rmtree(repo_dir)
    shared_bytes = 0
    for t in targets:
        for q in (t, t.with_name(t.name + '.refs'), t.with_name(t.name + '.lock')):
            if q.exists() and q.is_file() and not str(q).startswith(str(repo_dir)):
                shared_bytes += q.stat().st_size
                q.unlink()
    # remove stale lock dir if empty
    lock = C.HFHUB / '.locks' / 'models--meta-models--Muse-Glimmer-1.5-30B'
    if lock.exists():
        shutil.rmtree(lock, ignore_errors=True)
    free_after = C.disk_free_gib()
    rec = dict(kind='bf16_cleanup138', removed=str(repo_dir), free_before_gib=free_before,
               free_after_gib=free_after, reclaimed_gib=round(free_after - free_before, 3),
               shared_hub_blobs_deleted=len(targets), shared_hub_blobs_bytes=int(shared_bytes),
               held_teacher_cache_gib=tc['raw_gib'], checkpoint_bytes=fsum['total_file_bytes'],
               timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    C.append(out, rec)
    print('DELETED BF16', rec, flush=True)
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--delete', action='store_true')
    a = ap.parse_args()
    if a.delete:
        delete_bf16()
    else:
        record_download()
