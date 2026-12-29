"""exp158 Step0 metadata/ceilings/source verification -> results JSONL."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import common158 as C


def main():
    t0 = time.time()
    # source verification
    sizes = [4987898682, 4998161486, 4205261518, 4278191408, 4278191408] + [4278191416] * 9
    files = []
    ok = True
    for i, sz in enumerate(sizes, 1):
        p = C.SRC / f'model-{i:05d}-of-00014.safetensors'
        exists = p.exists()
        actual = p.stat().st_size if exists else -1
        ok = ok and bool(exists and actual == sz)
        files.append(dict(name=p.name, expected=sz, actual=actual))
    smalls = sorted(p.name for p in C.SRC.iterdir() if p.is_file() and not p.name.startswith('model-') and not p.name.endswith('.part'))
    idx_p = C.SRC / 'model.safetensors.index.json'
    idx_sha = C.sha256_file(idx_p) if idx_p.exists() else None
    total_all = C.dir_bytes(C.SRC)
    # download output metadata (wall/free from the completed download log)
    wall = None; free = None
    outp = C.WORK / 'download_src.out'
    if outp.exists():
        for line in outp.read_text().splitlines():
            try:
                d = json.loads(line)
                if d.get('kind') == 'download_src158':
                    wall = d.get('wall_s'); free = d.get('disk_free_gib')
                # final json printed is actual dict with wall_s
            except Exception:
                pass
        txt = outp.read_text().strip().splitlines()
        if txt:
            try:
                d = json.loads(txt[-1]); wall = d.get('wall_s', wall); free = d.get('disk_free_gib', free)
            except Exception:
                pass
    C.append(C.RES / 'step0_download_src158.jsonl',
             dict(kind='download_src158', repo=C.SRC_REPO, repo_kind='mxfp4_online_source',
                  index_sha256=idx_sha, shard_files=files, small_files=smalls,
                  n_shards=14, total_bytes=int(total_all), wall_s=wall, disk_free_gib=free,
                  header_size_ok=bool(ok), status='PASS' if ok and idx_sha else 'FAIL'))
    # locked ceilings + exact computed budgets from frozen v146 protected spine
    ceils = {t: C.tier_unit_budget(t) for t in C.TIERS}
    comp_meta = {}
    exp156 = ROOT / 'exp_opt/exp_opt156/results/step0_ceilings156.jsonl'
    if exp156.exists():
        for l in open(exp156):
            r = json.loads(l)
            if r.get('kind') == 'meta_competitor':
                comp_meta[r['tag']] = r
    lock = dict(kind='locked_ceilings158',
                tiers={t: {k: v for k, v in ceils[t].items() if k not in ('raw', 'dense', 'exp_v146')} for t in C.TIERS},
                fixed_nonlayer_bytes=C.FIXED_NONLAYER,
                embed_bytes=C.EMBED_BYTES, final_bytes=6150, lm_head_bytes=C.LM_HEAD_BYTES,
                allowed_rates={t: list(C.TIER_RATES[t]) for t in C.TIERS},
                competitor_meta=comp_meta,
                slack_limit_bytes=C.CEILING_SLACK_MAX,
                timestamp=time.time(), wall_s=round(time.time() - t0, 2))
    C.append(C.RES / 'step0_ceilings158.jsonl', lock)
    print('STEP0_META158 DONE source_ok', ok, 'bytes', total_all, 'wall', wall, flush=True)


if __name__ == '__main__':
    main()
