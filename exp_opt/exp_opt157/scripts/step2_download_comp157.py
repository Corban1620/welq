"""exp157 Step 3 helper: download one EXL3 competitor text snapshot at a time; --delete after scoring."""
from __future__ import annotations
import os, sys, json, time, argparse, shutil, hashlib, urllib.request, concurrent.futures, threading
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import common157 as C

CHUNK = 64 * 1024 * 1024


def head_size(url):
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'welq-exp157'})
    with urllib.request.urlopen(req, timeout=60) as r:
        cl = r.headers.get('Content-Length') or r.headers.get('x-linked-size')
        return int(cl)


def fetch_bytes(url, a, b):
    req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}', 'User-Agent': 'welq-exp157'})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = bytearray()
        while True:
            x = r.read(2 * 1024 * 1024)
            if not x: break
            data.extend(x)
    if len(data) != b - a + 1:
        raise IOError(f'len {len(data)} != {b-a+1}')
    return bytes(data)


def dl_file(url, path, size, threads=16, logf=None):
    path = Path(path)
    if path.exists() and path.stat().st_size == size:
        return path
    tmp = path.with_suffix(path.suffix + '.part')
    with open(tmp, 'wb') as f:
        f.truncate(size)
    ranges = [(s, min(size - 1, s + CHUNK - 1)) for s in range(0, size, CHUNK)]
    lock = threading.Lock()
    def fetch(rng):
        a, b = rng; last = None
        for att in range(12):
            try:
                data = fetch_bytes(url, a, b)
                with lock:
                    with open(tmp, 'r+b') as f:
                        f.seek(a); f.write(data)
                return len(data)
            except Exception as e:
                last = e; time.sleep(1.5 + att)
                if att == 6 and (b - a + 1) > 8 * 1024 * 1024:
                    mid = (a + b) // 2
                    return fetch((a, mid)) + fetch((mid + 1, b))
        raise RuntimeError(f'chunk {a}-{b} failed {last}')
    t0 = time.time(); done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(fetch, r) for r in ranges]
        for fu in concurrent.futures.as_completed(futs):
            done += fu.result()
    assert tmp.stat().st_size == size
    os.replace(tmp, path)
    msg = f'DONE {path.name} {size} wall={time.time()-t0:.1f}s'
    print(msg, flush=True)
    if logf: open(logf, 'a').write(f'{time.strftime("%H:%M:%S")} {msg}\n')
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=list(C.REPOS), required=True)
    ap.add_argument('--delete', action='store_true')
    args = ap.parse_args()
    tag = args.tag; repo, rev = C.REPOS[tag]
    dest = C.WORK / 'comp_cache' / tag
    if args.delete:
        freed = C.dir_bytes(dest)
        if dest.exists(): shutil.rmtree(dest)
        C.append(C.RES / 'step3_download_comp157.jsonl',
                 dict(kind='cleanup_comp157', tag=tag, deleted=str(dest), freed_bytes=int(freed),
                      disk_free_gib=C.disk_free_gib()))
        print('CLEANED', tag, freed, flush=True)
        return
    t0 = time.time(); dest.mkdir(parents=True, exist_ok=True)
    base = f'https://huggingface.co/{repo}/resolve/{rev}/'
    # fetch small metadata first
    index_p = dest / 'model.safetensors.index.json'
    if not index_p.exists():
        with urllib.request.urlopen(base + 'model.safetensors.index.json', timeout=120) as r:
            index_p.write_bytes(r.read())
    idx = json.loads(index_p.read_text())
    wm = idx['weight_map']
    shards = sorted({sh for k, sh in wm.items()
                     if k.startswith('model.language_model') or k.startswith('lm_head')})
    for fn in ('config.json', 'quantization_config.json', 'tokenizer.json', 'tekken.json',
               'chat_template.jinja', 'tokenizer_config.json', 'configuration_nemochonk.py'):
        p = dest / fn
        if p.exists() and p.stat().st_size > 0:
            continue
        try:
            with urllib.request.urlopen(base + fn, timeout=180) as r:
                p.write_bytes(r.read())
        except Exception as e:
            print('optional file skip', fn, e, flush=True)
    rec_files = []
    for sh in shards:
        url = base + sh
        size = head_size(url)
        dl_file(url, dest / sh, size, logf=C.WORK / f'download_comp_{tag}.log')
        rec_files.append(dict(name=sh, bytes=int(size)))
    rec = dict(kind='download_comp157', tag=tag, repo=repo, revision=rev,
               n=len(rec_files), shards=[f['name'] for f in rec_files], files=rec_files,
               total_shard_bytes=sum(f['bytes'] for f in rec_files),
               index_sha256=C.sha256_file(index_p),
               dir_bytes=C.dir_bytes(dest), disk_free_gib=C.disk_free_gib(),
               wall_s=round(time.time() - t0, 1), status='PASS')
    C.append(C.RES / 'step3_download_comp157.jsonl', rec)
    print('DOWNLOAD COMP DONE', tag, json.dumps({k: rec[k] for k in ('n','shards','total_shard_bytes','disk_free_gib','wall_s') if k in rec}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
