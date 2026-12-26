"""exp153 Step 2b: bring TensorFold INT8 pack <=0.98 GiB by quantizing selector codebooks INT8."""
from __future__ import annotations
import os, sys, json, time, hashlib, torch
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts')]
from safetensors.torch import save_file, safe_open
import common153 as C

def main():
    out = C.RES / 'step2_dflash153.jsonl'
    d = C.DFLASH_DIR; p = d / 'model_int8.safetensors'
    tensors = {}
    with safe_open(str(p), framework='pt', device='cpu') as f:
        for k in f.keys(): tensors[k] = f.get_tensor(k)
    info = json.loads((d / 'welq_dflash2_int8_config.json').read_text())
    new = {}; n_cb = 0
    for k, t in tensors.items():
        if k.endswith('predecessor_codebook') or k.endswith('successor_codebook'):
            x = t.float(); m = x.shape[0]; xf = x.reshape(m, -1)
            amax = xf.abs().amax(dim=1).clamp_min(1e-12); sc = amax / 127.0
            q = torch.round(xf / sc[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
            new[k + '.q'] = q; new[k + '.s'] = sc.float().contiguous(); n_cb += 1
            orig = k.replace('welq.', '', 1)
            info['tensors'][orig] = dict(kind='int8_row_codebook', shape=list(t.shape), scale='fp32')
        else:
            new[k] = t
    save_file(new, str(p), metadata={'format': 'welq-dflash2-int8-row', 'source': C.DFLASH_REPO})
    with safe_open(str(p), framework='pt', device='cpu') as f:
        bad = 0; checked = 0
        for k in new:
            checked += 1
            if not torch.equal(new[k], f.get_tensor(k)): bad += 1
    info.update(file_bytes=p.stat().st_size, codebooks_int8=2,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                selector_note='candidate_selector codebook tables INT8 per-row; norms/conv projections exact BF16')
    (d / 'welq_dflash2_int8_config.json').write_text(json.dumps(info, indent=1, sort_keys=True))
    rec = dict(kind='step2_pack_final153', repo=C.DFLASH_REPO, file=str(p),
               file_bytes=p.stat().st_size, dir_bytes=C.dir_bytes(d),
               limit_bytes=int(0.98 * 2**30), under_098gib=bool(C.dir_bytes(d) <= int(0.98 * 2**30)),
               tensors_total=info['tensors_total'], int8_tensors=info['int8_tensors'] + n_cb,
               exact_bf16_tensors=info['exact_bf16_tensors'] - n_cb,
               codebooks_int8=2, reload_checked=checked, reload_bit_error=bad,
               sha256=info['sha256'], free_gib=C.disk_free_gib(),
               packs_source='TensorFold ungated BF16 1,843,449,008 B -> INT8; BF16 cache deleted')
    C.append(out, rec); print('[step2] final', rec, flush=True)

if __name__ == '__main__': main()
