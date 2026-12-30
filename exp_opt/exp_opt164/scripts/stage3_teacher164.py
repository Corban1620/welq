"""exp164 Stage3 held-out val teacher logprobs (cal window 9, 4 buckets x 512 tok, zero-leakage)."""
from __future__ import annotations
import os, sys, json, time, argparse, gc, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    layer_forward, rms_norm, HIDDEN, VOCAB)

DEV = 'cuda:0'; VAL_W = 9; GUARD_T = 512
OUT_LP = C.WORK / 'val_teacher_lp_w9.npy'
OUT_MAN = C.WORK / 'val_teacher_w9.json'


@torch.no_grad()
def main():
    t0 = time.time(); torch.set_grad_enabled(False); dev = torch.device(DEV)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(); assert snap is not None
    cal = np.load(C.CAL_NPZ)['tokens']
    ids_list = [torch.from_numpy(cal[b, VAL_W, :GUARD_T].astype(np.int64)).to(dev) for b in range(4)]
    store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    X = [F.embedding(ids, emb).to(torch.bfloat16) for ids in ids_list]
    del emb; store.close_files(); torch.cuda.empty_cache()
    for L in range(cfg.n_layers):
        raw = store.load_layer(L, device=dev, dtype=torch.bfloat16); store.close_files()
        w = canonical_from_raw(raw, L); del raw
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in X]
            y = layer_forward(torch.cat(X, 0), w, cfg, L)
            X = [y[sum(lens[:i]):sum(lens[:i+1])].to(torch.bfloat16).contiguous() for i in range(len(X))]
            del y
        else:
            X = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in X]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[stage3_teacher164] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    fn = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
    head = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
    store.close_files()
    rows = 4 * (GUARD_T - 1)
    lp = np.lib.format.open_memmap(str(OUT_LP), mode='w+', dtype=np.float16, shape=(rows, VOCAB))
    row = 0
    for wi, x in enumerate(X):
        hn = rms_norm(x, fn, cfg.rms_norm_eps)
        chunk = 64
        for a in range(0, GUARD_T - 1, chunk):
            b = min(GUARD_T - 1, a + chunk)
            lg = F.linear(hn[a:b].to(head.dtype), head).float()
            l = torch.log_softmax(lg, -1).to(torch.float16)
            lp[row:row + (b - a)] = l.cpu().numpy(); row += b - a
            del lg, l
        del hn
    assert row == rows
    lp.flush(); del lp, head, fn, X
    man = dict(kind='stage3_teacher164', window=VAL_W, per_bucket_tokens=GUARD_T,
               rows=int(rows), per_bucket_rows=int(GUARD_T - 1), vocab=VOCAB,
               cal_tokens_sha256=json.load(open(C.CAL_MANIFEST))['tokens_sha256'],
               logprobs_sha256=C.sha256_file(OUT_LP), zero_leakage=True,
               wall_s=round(time.time() - t0, 1))
    OUT_MAN.write_text(json.dumps(man, indent=2, sort_keys=True))
    print('STAGE3_TEACHER164 DONE', man['logprobs_sha256'], man['wall_s'], flush=True)


if __name__ == '__main__':
    main()
