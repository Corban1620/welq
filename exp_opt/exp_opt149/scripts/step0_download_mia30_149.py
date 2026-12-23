"""exp149 Step 3a: download Mia v3 3.0bpw EXL3 checkpoint metadata + shards + ngram.

Metadata already in work/mia_v3_meta. Local model dir work/mia_v3_30bpw reuses
small tokenizer/config files from local v2-16GB only where identical, downloads
the two model shards and ngram_embedding.safetensors with SHA256 verification.
"""
from __future__ import annotations
import os, sys, json, time, hashlib, urllib.request, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts')]
import common149 as C

REPO = 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw'
V3 = C.WORK / 'mia_v3_30bpw'
V2 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-16GB')
META = C.WORK / 'mia_v3_meta'
FILES = {
    'model-00001-of-00002.safetensors': ('a3d7ee84bbeba3b61eecc43537169de41a02caf55c4f2fd0c46cf650829f8931', V3 / 'model-00001-of-00002.safetensors'),
    'model-00002-of-00002.safetensors': ('831641d53417beb5bf4ca3e3db130a86a6de4934f9260a573381de637713a223', V3 / 'model-00002-of-00002.safetensors'),
    'ngram_embedding.safetensors': ('5d22d2e0b3000ca2e34f549eae0272a694dceb6b70fe0e222cb0d6c5e668d1e3', V3 / 'ngram_embedding.safetensors'),
}


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def dl(fn, sha, dst):
    if dst.exists() and dst.stat().st_size > 0:
        print('exists', fn, dst.stat().st_size, flush=True)
        if sha256_file(dst) != sha:
            raise RuntimeError(f'existing file sha mismatch {fn}')
        return
    url = f'https://huggingface.co/{REPO}/resolve/main/{fn}'
    tmp = dst.with_suffix(dst.suffix + '.part')
    h = hashlib.sha256(); n = 0; t0 = time.time(); last = t0
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length', 0)); print('start', fn, total, flush=True)
        while True:
            b = r.read(8 * 1024 * 1024)
            if not b: break
            f.write(b); h.update(b); n += len(b)
            if time.time() - last > 10:
                print(f'{fn} {n/1e9:.2f}/{total/1e9:.2f} GB {n/max(1e-9,time.time()-t0)/1e6:.1f} MB/s', flush=True)
                last = time.time()
    dig = h.hexdigest()
    assert dig == sha, (fn, dig, sha)
    os.replace(tmp, dst)
    print('DONE', fn, n, 'bytes', round(time.time() - t0, 1), 's sha ok', flush=True)


def main():
    V3.mkdir(parents=True, exist_ok=True)
    # copy metadata files already downloaded
    for fn in ['README.md', 'config.json', 'model.safetensors.index.json']:
        src = META / fn
        if src.exists(): shutil.copyfile(src, V3 / fn)
    # download small remote metadata not in cache
    for fn in ['configuration.json', 'quantization_config.json', 'generation_config.json',
               'tokenizer_config.json', 'tokenizer.json', 'tiktoken.model',
               'encoding_qwen4.py', 'tokenization_qwen4.py', 'preprocessor_config.json',
               'processor_config.json', 'video_preprocessor_config.json', 'qwen4_detector.py',
               'processing_qwen4.py']:
        dst = V3 / fn
        if dst.exists(): continue
        url = f'https://huggingface.co/{REPO}/resolve/main/{fn}'
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            dst.write_bytes(data)
            print('meta', fn, len(data), flush=True)
        except Exception as e:
            print('meta skip', fn, e, flush=True)
    # symlink remaining small files from local v2-16GB
    special = set(FILES) | {'README.md', 'config.json', 'model.safetensors.index.json', '.cache'}
    for p in V2.iterdir():
        if p.name in special: continue
        dst = V3 / p.name
        if dst.exists() or dst.is_symlink(): continue
        try:
            os.symlink(str(p.resolve()), str(dst))
        except OSError:
            pass
    for fn, (sha, dst) in FILES.items():
        dl(fn, sha, dst)
    print('MIA30 READY', V3, flush=True)


if __name__ == '__main__':
    main()
