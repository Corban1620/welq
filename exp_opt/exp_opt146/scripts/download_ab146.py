"""Stage abliter8 2.18bpw shards only after source shards deleted and workspace disk free >=50 GiB."""
from __future__ import annotations
import os, sys, json, time, traceback, threading, urllib.request, concurrent.futures, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt146/scripts'))
import common146 as C

AB = 'abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw'
FILES = [
    ('model-00001-of-00004.safetensors', 8313019528),
    ('model-00002-of-00004.safetensors', 8401868482),
    ('model-00003-of-00004.safetensors', 8071696862),
    ('model-00004-of-00004.safetensors', 5536418153),
]
SMALL = ['config.json', 'configuration_nemochonk.py', 'chat_template.jinja', 'generation_config.json',
         'tokenizer_config.json', 'tokenizer.json', 'tekken.json', 'quantization_config.json']
CHUNK = 64 * 1024 * 1024


def log(msg):
    p = C.WORK / 'download_ab.log'
    with open(p, 'a') as f: f.write(f'{time.strftime("%H:%M:%S")} {msg}\n')
    print(msg, flush=True)


def fetch_range(url, a, b):
    req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = bytearray()
        while True:
            x = r.read(1024 * 1024)
            if not x: break
            data.extend(x)
    if len(data) != b - a + 1:
        raise IOError(f'len {len(data)} != {b-a+1}')
    return bytes(data)


def dl_file(name, size, out_dir):
    url = f'https://huggingface.co/{AB}/resolve/main/{name}'
    path = out_dir / name
    if path.exists() and path.stat().st_size == size:
        return path
    tmp = path.with_suffix(path.suffix + '.part')
    with open(tmp, 'wb') as f: f.truncate(size)
    ranges = [(s, min(size - 1, s + CHUNK - 1)) for s in range(0, size, CHUNK)]
    log(f'START {name} size={size} chunks={len(ranges)}')
    t0 = time.time(); done = 0; lock = threading.Lock()
    def fetch(rng):
        a, b = rng; last = None
        for att in range(8):
            try:
                data = fetch_range(url, a, b)
                with lock:
                    with open(tmp, 'r+b') as f:
                        f.seek(a); f.write(data)
                return len(data)
            except Exception as e:
                last = e; time.sleep(1 + att)
        raise RuntimeError(f'chunk {a}-{b} failed {last}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch, x) for x in ranges]
        for fu in concurrent.futures.as_completed(futs):
            done += fu.result()
            if done % (CHUNK * 4) < CHUNK or done == size:
                el = max(time.time() - t0, 1e-6)
                log(f'PROGRESS {name} {done/2**20:.0f}/{size/2**20:.0f} MiB {done/2**20/el:.1f} MiB/s free={C.disk_free_gib(ROOT):.2f}')
    assert tmp.stat().st_size == size
    tmp.rename(path)
    log(f'DONE {name} {size} {(size/2**20)/max(time.time()-t0,1e-6):.1f} MiB/s total {time.time()-t0:.1f}s')
    return path


def main():
    assert C.disk_free_gib(ROOT) >= 50.0, f'disk free {C.disk_free_gib(ROOT):.2f} < 50 GiB before abliter8 download'
    src_left = [p.name for p in C.SRC.glob('model-*.safetensors')]
    assert not src_left, f'source shards still present: {src_left[:3]}'
    out = C.AB_SHARDS; out.mkdir(parents=True, exist_ok=True)
    (C.WORK / 'download_ab.log').write_text('')
    log(f'BEGIN free={C.disk_free_gib(ROOT):.2f}GiB')
    for name, size in FILES:
        dl_file(name, size, out)
    for name in SMALL:
        size = None
        if name == 'quantization_config.json': size = 37006529
        elif name == 'tokenizer.json': size = 22176222
        elif name == 'tekken.json': size = 33528416
        elif name == 'config.json': size = 4493
        elif name == 'configuration_nemochonk.py': size = 9549
        elif name == 'chat_template.jinja': size = 3117
        elif name == 'tokenizer_config.json': size = 237
        elif name == 'generation_config.json': size = 168
        path = out / name
        if not (path.exists() and (size is None or path.stat().st_size == size)):
            src = C.ABROOT/name if (C.ABROOT/name).exists() else (C.META/name if (C.META/name).exists() else C.WORK/'src_root'/name)
            shutil.copy2(src, path)
    shutil.copy2(C.META / 'model.safetensors.index.json', out / 'model.safetensors.index.json')
    rec = dict(kind='download_ab146', n_shards=len(FILES), total_bytes=sum(s for _, s in FILES),
               total_gib=round(sum(s for _, s in FILES) / 2**30, 3),
               files=[dict(name=n, bytes=s) for n, s in FILES],
               disk_free_after_gib=round(C.disk_free_gib(ROOT), 2), status='PASS')
    C.append(C.RES / 'step2_download_ab146.jsonl', rec)
    log(f'ALL_DONE free={C.disk_free_gib(ROOT):.2f}GiB')


if __name__ == '__main__':
    main()
