"""Recompute the four teacher guard logprob caches with correct persistent memmaps
(original teacher script reopened w+ per batch and zeroed rows 0..3)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common168 as C
from welq.models.sage_a15_stream import SageA15StreamModel

DEV = torch.device('cuda:0')
SRC_GUARD = C.WORK / 'src_guard'


@torch.no_grad()
def main():
    t0 = time.time()
    z = np.load(C.CAL_NPZ)
    groups = ['guard_chat_tr', 'guard_chat_va', 'guard_prose_tr', 'guard_prose_va']
    model = SageA15StreamModel(SRC_GUARD, device=str(DEV), dtype=torch.bfloat16, load_lm_head=False)
    hidden = {}
    ams = {}
    for g in groups:
        arr = z[g]
        ids = torch.from_numpy(np.ascontiguousarray(arr).astype(np.int64))
        hidden[g] = F.embedding(ids, model.embed_cpu).to(torch.bfloat16).contiguous()
        ams[g] = torch.ones((arr.shape[0], arr.shape[1]), dtype=torch.long, device=DEV)
    model.embed_cpu = None; gc.collect()
    for L in range(C.N_LAYERS):
        tl = time.time(); layer = model.load_layer(L)
        for g in groups:
            x = hidden[g].to(DEV)
            geom = model.make_batch_geometry(x, ams[g])
            y = model.forward_layer(layer, x, geom, L)
            hidden[g] = y.to('cpu', dtype=torch.bfloat16)
            del x, y, geom
        model.release_layer(layer)
        if (L + 1) % 8 == 0: print(f'[guardfix168] layer {L+1}/40 wall={time.time()-tl:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
    model._ensure_lm_head()
    V = C.VOCAB
    outdir = C.TEACHER / 'guards'; outdir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for g in groups:
        hg = hidden[g]; nseq, seg, H = hg.shape
        path = outdir / f'{g}.f16.npy'
        mm = np.lib.format.open_memmap(str(path), mode='w+', dtype=np.float16, shape=(nseq, seg - 1, V))
        top1 = np.zeros((nseq, seg - 1), dtype=np.int32)
        for s in range(nseq):
            rows = hg[s, :seg - 1]
            for a in range(0, seg - 1, 64):
                b = min(seg - 1, a + 64)
                h = model.norm(rows[a:b].to(DEV))
                lg = model.logits_rows(h, chunk=b - a).float()
                lp = torch.log_softmax(lg, dim=-1).to(torch.float16).cpu().numpy()
                mm[s, a:b] = lp; top1[s, a:b] = lp.argmax(axis=1)
                del h, lg, lp
        mm.flush(); del mm
        np.save(str(outdir / f'{g}.top1.npy'), top1)
        chk = np.load(str(path), mmap_mode='r')
        row = np.asarray(chk[0, 0], dtype=np.float32)
        mass = float(np.exp(row).sum())
        assert 0.99 < mass < 1.01, (g, mass)
        assert float(np.abs(np.asarray(chk[0, :4], dtype=np.float32)).max()) > 0.1
        meta[g] = dict(shape=[nseq, seg - 1, V], sample_mass=mass,
                       sha256=C.sha256_file(path), bytes=int(path.stat().st_size))
        print('[guardfix168]', g, meta[g]['shape'], 'mass', round(mass, 6), flush=True)
    rec = dict(kind='guard_fix168', groups=meta, wall_s=round(time.time() - t0, 1),
               disk_free_gib=C.disk_free_gib())
    C.append(C.RES / 'step1_guard_fix168.jsonl', rec)
    print('GUARD_FIX168 DONE', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
