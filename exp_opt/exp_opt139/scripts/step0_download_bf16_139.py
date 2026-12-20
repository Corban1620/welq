"""exp139 Step 0: download BF16 nvidia/Nemotron-Labs-Cascade-3-30B-A3B (~58.8 GiB) after disk gate."""
from __future__ import annotations
import os, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
HUB = ROOT / 'hf_cache/hub'
RES = ROOT / 'exp_opt/exp_opt139/results'
REPO = 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
OUT = RES / 'step0_download_bf16_139.jsonl'


def free_gib():
    st = os.statvfs(str(ROOT))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def append(rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'a') as f:
        f.write(s + '\n')


def main():
    from huggingface_hub import snapshot_download
    # disk gate from step0 results
    gate = [json.loads(l) for l in open(RES / 'step0_disk139.jsonl')]
    assert any(r['kind'] == 'disk_gate' and r['pass'] for r in gate), 'disk gate not passed'
    free0 = free_gib()
    assert free0 >= 90.0, f'need >=90 GiB free before 58.8 GiB pull, got {free0}'
    t0 = time.time()
    append({'kind': 'bf16_download_start', 'repo': REPO, 'free_gib': free0, 'ts': time.time()})
    p = snapshot_download(repo_id=REPO, cache_dir=str(HUB), max_workers=8)
    snap = Path(p)
    total = 0
    n = 0
    for f in snap.rglob('*'):
        if f.is_file():
            sz = f.resolve().stat().st_size
            total += sz
            n += 1
    rec = dict(kind='bf16_download_done', repo=REPO, snapshot=str(snap), n_files=n,
               total_bytes=int(total), total_gib=round(total / 2**30, 3),
               free_before_gib=free0, free_after_gib=free_gib(),
               wall_s=round(time.time() - t0, 1))
    append(rec)
    print('BF16 DOWNLOAD DONE', rec, flush=True)


if __name__ == '__main__':
    main()
