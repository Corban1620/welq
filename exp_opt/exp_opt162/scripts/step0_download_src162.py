"""Download mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF once; no BF16 expansion."""
import os, sys, json, time, threading, urllib.request, concurrent.futures, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt162'
WORK = EXP / 'work'; OUT = WORK / 'src_shards'; OUT.mkdir(parents=True, exist_ok=True)
RES = EXP / 'results'; RES.mkdir(parents=True, exist_ok=True)
SRC = 'mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
LOGP = WORK / 'download_src162.log'
SHARD_SIZES = [4987898682, 4998161486, 4205261518, 4278191408, 4278191408] + [4278191416]*9
FILES = [('model.safetensors.index.json', 140992), ('config.json', 3408),
         ('configuration_nemochonk.py', 9549), ('modeling_nemochonk.py', 46944),
         ('generation_config.json', 168), ('chat_template.jinja', 3117),
         ('tokenizer_config.json', 237), ('tokenizer.json', 22176222), ('tekken.json', 33528416)] + \
        [(f'model-{i:05d}-of-00014.safetensors', s) for i, s in enumerate(SHARD_SIZES, 1)]
CHUNK = 64 * 1024 * 1024

def log(s):
    with open(LOGP, 'a') as f:
        f.write(f'{time.strftime("%H:%M:%S")} {s}\n')

def dl_file(name, size, threads=16):
    path = OUT / name
    if path.exists() and path.stat().st_size == size:
        return path
    url = f'https://huggingface.co/{SRC}/resolve/main/{name}'
    tmp = path.with_suffix(path.suffix + '.part')
    with open(tmp, 'wb') as f:
        f.truncate(size)
    ranges = []
    s = 0
    while s < size:
        e = min(size - 1, s + CHUNK - 1); ranges.append((s, e)); s = e + 1
    log(f'START {name} size={size} chunks={len(ranges)}')
    t0 = time.time(); done = 0; lock = threading.Lock()
    def fetch(rng):
        a, b = rng; last = None
        for att in range(16):
            try:
                req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = bytearray()
                    while True:
                        x = r.read(2 * 1024 * 1024)
                        if not x: break
                        data.extend(x)
                if len(data) != b - a + 1:
                    raise IOError(f'len {len(data)} != {b-a+1}')
                with lock:
                    with open(tmp, 'r+b') as f:
                        f.seek(a); f.write(data)
                return len(data)
            except Exception as e:
                last = e; time.sleep(1.5 + att)
                if att == 7 and (b - a + 1) > 8 * 1024 * 1024:
                    mid = (a + b) // 2
                    return fetch((a, mid)) + fetch((mid + 1, b))
        raise RuntimeError(f'chunk {a}-{b} failed {last}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(fetch, x) for x in ranges]
        for fu in concurrent.futures.as_completed(futs):
            done += fu.result()
            if done % (CHUNK * 8) < CHUNK or done == size:
                log(f'PROGRESS {name} {done/2**20:.0f}/{size/2**20:.0f} MiB {(done/2**20)/max(time.time()-t0,1e-6):.1f} MiB/s')
    if tmp.stat().st_size != size:
        raise RuntimeError('size mismatch')
    tmp.rename(path)
    log(f'DONE {name} {size} {(size/2**20)/max(time.time()-t0,1e-6):.1f} MiB/s total {time.time()-t0:.1f}s')
    return path

def main():
    t0 = time.time()
    log(f'BEGIN diskfree {os.statvfs(str(OUT)).f_bavail*os.statvfs(str(OUT)).f_frsize/2**30:.2f}')
    seen = set()
    for name, size in FILES:
        if name in seen: continue
        seen.add(name); dl_file(name, size)
    free = os.statvfs(str(OUT)).f_bavail * os.statvfs(str(OUT)).f_frsize / 2**30
    idx = OUT / 'model.safetensors.index.json'
    sha = hashlib.sha256(idx.read_bytes()).hexdigest()
    log(f'ALL_DONE wall_s={time.time()-t0:.1f} index_sha256={sha} diskfree={free:.2f}')
    print(json.dumps(dict(kind='download_src162', repo=SRC, index_sha256=sha,
                          total_bytes=sum(s for _, s in FILES), wall_s=round(time.time()-t0, 1),
                          disk_free_gib=round(free, 2))))

if __name__ == '__main__':
    main()
