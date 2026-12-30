"""exp162 metadata: source shards + locked ceilings/cal-v2 summary."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import common162 as C

def main():
    t0 = time.time()
    sizes = [4987898682, 4998161486, 4205261518, 4278191408, 4278191408] + [4278191416] * 9
    files = []; ok = True
    for i, sz in enumerate(sizes, 1):
        p = C.SRC / f'model-{i:05d}-of-00014.safetensors'
        exists = p.exists(); actual = p.stat().st_size if exists else -1
        ok = ok and bool(exists and actual == sz)
        files.append(dict(name=p.name, expected=sz, actual=actual))
    idx = C.SRC / 'model.safetensors.index.json'
    idx_sha = C.sha256_file(idx) if idx.exists() else None
    wall = None; free = None
    outp = C.WORK / 'download_src162.out'
    if outp.exists():
        for line in outp.read_text(errors='ignore').splitlines():
            try:
                d = json.loads(line)
                if d.get('kind') == 'download_src162':
                    wall = d.get('wall_s'); free = d.get('disk_free_gib')
            except Exception:
                pass
    ceils = {t: {k: v for k, v in C.tier_unit_budget(t).items() if k not in ('raw', 'dense', 'exp_v146')}
             for t in C.TIERS}
    rec = dict(kind='step0_meta162', source_repo=C.SRC_REPO, n_shards=14,
               total_source_bytes=int(C.dir_bytes(C.SRC)), shard_files=files,
               index_sha256=idx_sha, headers_ok=bool(ok), download_wall_s=wall,
               download_disk_free_gib=free, locked_ceilings=ceils,
               cal_manifest_sha256=C.sha256_file(C.CAL_MANIFEST) if C.CAL_MANIFEST.exists() else None,
               cal_audit_sha256=C.sha256_file(C.LEAK_AUDIT) if C.LEAK_AUDIT.exists() else None,
               wall_s=round(time.time() - t0, 2))
    out = C.RES / 'step0_meta162.jsonl'; out.unlink(missing_ok=True)
    C.append(out, rec)
    print('STEP0_META162', 'PASS' if ok else 'FAIL', rec['total_source_bytes'], flush=True)
    if not ok: raise SystemExit(1)

if __name__ == '__main__':
    main()
