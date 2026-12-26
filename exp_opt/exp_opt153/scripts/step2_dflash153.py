"""exp153 Step 2: download ungated BF16 DFlash-2 and pack per-row INT8 <=0.98 GiB."""
from __future__ import annotations
import os, sys, json, time, struct, shutil, hashlib, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts')]
import numpy as np, torch
from safetensors.torch import save_file, safe_open
import common153 as C

BASE = f'https://huggingface.co/{C.DFLASH_REPO}/resolve/main/'

def fetch(name, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0: return
    req = urllib.request.Request(BASE + name, headers={'User-Agent': 'welq-exp153'})
    with urllib.request.urlopen(req, timeout=600) as r, open(dst, 'wb') as f:
        while True:
            b = r.read(8 * 1024 * 1024)
            if not b: break
            f.write(b)
    print('[step2] fetched', name, dst.stat().st_size, flush=True)

@torch.no_grad()
def main():
    out = C.RES / 'step2_dflash153.jsonl'; out.unlink(missing_ok=True)
    d = C.DFLASH_CACHE; d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fetch('config.json', d / 'config.json')
    fetch('model.safetensors', d / 'model.safetensors')
    cfg = json.loads((d / 'config.json').read_text())
    src = d / 'model.safetensors'; src_bytes = src.stat().st_size
    with open(src, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n).decode())
    keys = [k for k in hdr if k != '__metadata__']
    from collections import Counter
    dtypes = Counter(hdr[k]['dtype'] for k in keys)
    # read tensors one at a time
    packed = {}; info = {}; n_int8 = 0; n_bf16 = 0
    with open(src, 'rb') as f:
        base = 8 + n
        for k in sorted(keys):
            v = hdr[k]; a, b = v['data_offsets']; f.seek(base + a)
            raw = f.read(b - a)
            shape = v['shape']; dt = v['dtype']
            if dt == 'BF16': t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
            elif dt == 'F32': t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)
            elif dt == 'I64': t = torch.frombuffer(bytearray(raw), dtype=torch.int64).reshape(shape)
            else: raise ValueError((k, dt))
            keep_exact = (len(shape) < 2 or t.numel() < 4096 or
                          any(s in k.lower() for s in ('norm', 'conv', 'selector', 'bias')))
            if dt == 'BF16' and not keep_exact:
                x = t.float()
                m = x.shape[0]; xf = x.reshape(m, -1)
                amax = xf.abs().amax(dim=1).clamp_min(1e-12)
                scale = (amax / 127.0).float()
                q = torch.round(xf / scale[:, None]).clamp(-127, 127).to(torch.int8)
                packed['welq.' + k + '.q'] = q.contiguous()
                packed['welq.' + k + '.s'] = scale.contiguous()
                n_int8 += 1
                info[k] = dict(kind='int8_row', shape=shape, scale='fp32')
            else:
                packed['welq.' + k] = t.contiguous()
                n_bf16 += 1
                info[k] = dict(kind=dt.lower() + '_exact', shape=shape)
    C.DFLASH_DIR.mkdir(parents=True, exist_ok=True)
    dst = C.DFLASH_DIR / 'model_int8.safetensors'
    save_file(packed, str(dst), metadata={'format': 'welq-dflash2-int8-row', 'source': C.DFLASH_REPO})
    shutil.copyfile(d / 'config.json', C.DFLASH_DIR / 'config.json')
    # reload exact bit check (all payloads)
    with safe_open(str(dst), framework='pt', device='cpu') as f:
        bad = 0; checked = 0
        for kk in packed:
            checked += 1
            a = packed[kk]; b = f.get_tensor(kk)
            if not torch.equal(a, b): bad += 1
    cfgout = dict(format='welq-dflash2-int8-row', source=C.DFLASH_REPO, source_bytes=src_bytes,
                  bf16_dtypes=dict(dtypes), tensors_total=len(keys), int8_tensors=n_int8,
                  exact_bf16_tensors=n_bf16, config=cfg, tensors=info,
                  file_bytes=dst.stat().st_size,
                  sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    (C.DFLASH_DIR / 'welq_dflash2_int8_config.json').write_text(json.dumps(cfgout, indent=1, sort_keys=True))
    rec = dict(kind='step2_pack153', repo=C.DFLASH_REPO, source_bytes=src_bytes,
               file=str(dst), file_bytes=dst.stat().st_size,
               dir_bytes=C.dir_bytes(C.DFLASH_DIR), limit_bytes=int(0.98 * 2**30),
               under_098gib=bool(C.dir_bytes(C.DFLASH_DIR) <= int(0.98 * 2**30)),
               tensors_total=len(keys), int8_tensors=n_int8, exact_bf16_tensors=n_bf16,
               reload_checked=checked, reload_bit_error=bad,
               taps=cfg.get('dflash_config', {}),
               sha256=cfgout['sha256'], pack_s=round(time.time() - t0, 1),
               free_gib_after=C.disk_free_gib())
    C.append(out, rec); print('[step2] pack', rec, flush=True)
    # delete BF16 cache
    shutil.rmtree(d, ignore_errors=True)
    C.append(out, dict(kind='step2_cleanup153', deleted=str(d), freed_bytes=src_bytes,
                       free_gib=C.disk_free_gib()))
    C.append(out, dict(kind='step2_verdict153', pack_pass=bool(rec['under_098gib'] and bad == 0),
                       bf16_16step_parity='FAIL_UNMEASURED_NO_DFLASH2_MODEL_RUNNER',
                       draft_ms='FAIL_UNMEASURED',
                       note='ungated TensorFold repo downloaded/packed INT8; model runner/parity not implemented'))

if __name__ == '__main__': main()
