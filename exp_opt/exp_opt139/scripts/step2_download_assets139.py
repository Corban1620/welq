"""exp139 Step 2: download Honkware EXL3 3.0bpw and SC-3.0bpw-H5 after BF16 deletion + integrity PASS."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import common139 as C
from huggingface_hub import snapshot_download


def dl(repo, tag, out):
    t0 = time.time(); free0 = C.disk_free_gib()
    p = snapshot_download(repo_id=repo, cache_dir=str(C.HFHUB), max_workers=8)
    snap = Path(p)
    total = 0
    for f in snap.rglob('*'):
        if f.is_file():
            total += f.resolve().stat().st_size
    rec = dict(kind='download139', tag=tag, repo=repo, snapshot=str(snap),
               total_bytes=int(total), total_gib=round(total / 2**30, 3),
               free_before_gib=free0, free_after_gib=C.disk_free_gib(),
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('DL139', tag, rec, flush=True)
    return snap


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--which', default='honk,honksc')
    args = ap.parse_args()
    out = C.RES / 'step2_download139.jsonl'
    if out.exists(): out.unlink()
    # gates: BF16 deleted, finalize PASS, teacher PASS
    assert not (C.HFHUB / 'models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B').exists(), 'delete BF16 first'
    fin = [json.loads(l) for l in open(C.RES / 'step1_finalize139.jsonl') if l.strip()]
    assert any(r.get('kind') == 'finalize139' and r.get('pass_all') for r in fin), 'finalize not PASS'
    tc = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tc['status'] == 'PASS'
    for w in args.which.split(','):
        if w == 'honk':
            dl(C.HONK_REPO, 'honk', out)
        elif w == 'honksc':
            dl(C.HONKSC_REPO, 'honksc', out)


if __name__ == '__main__':
    main()
