"""exp151 Step 0/2: cache clean WT2 BF16 teacher logprobs for the frozen 10x2048 slice."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import numpy as np, torch, hashlib
import torch.nn.functional as F
import common151 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    layer_forward, rms_norm, VOCAB, HIDDEN)


@torch.no_grad()
def main():
    out = C.RES / 'step0_teacher_wt2_151.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time(); dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    wt = np.load(C.WT2 / 'wt2_slice.npz')['tokens']; assert wt.shape == (10, 2048)
    store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device='cuda:0', dtype=torch.bfloat16)
    hidden = [F.embedding(torch.from_numpy(wt[i].astype(np.int64)).to(dev), emb).to(torch.bfloat16)
              for i in range(wt.shape[0])]
    del emb
    print('[teacher_wt2_151] initialized 10 windows', flush=True)
    for L in range(cfg.n_layers):
        raw = store.load_layer(L, device=dev, dtype=torch.bfloat16)
        store.close_files()
        w = canonical_from_raw(raw, L); del raw
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in hidden]
            y = layer_forward(torch.cat(hidden, 0), w, cfg, L)
            outw = []; off = 0
            for n in lens:
                outw.append(y[off:off + n].to(torch.bfloat16).contiguous()); off += n
            hidden = outw; del y, outw
        else:
            hidden = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in hidden]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[teacher_wt2_151] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    fn = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
    head = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
    rows = wt.shape[0] * 2047
    lp = np.lib.format.open_memmap(str(C.TEACHER_WT2 / 'wt2_logprobs.npy'), mode='w+',
                                   dtype=np.float16, shape=(rows, VOCAB))
    offsets = []; row = 0
    for wi in range(wt.shape[0]):
        h = hidden[wi][:2047]
        for a in range(0, 2047, 64):
            b = min(2047, a + 64)
            hn = rms_norm(h[a:b], fn, cfg.rms_norm_eps)
            lg = F.linear(hn.to(head.dtype), head).float()
            l = torch.log_softmax(lg, -1).to(torch.float16)
            lp[row:row + (b - a)] = l.cpu().numpy(); row += b - a
            del hn, lg, l
        offsets.append(dict(window=int(wi), offset=int(row - 2047), n_rows=2047))
        print(f'[teacher_wt2_151] window {wi+1}/10 rows {row}/{rows} wall {time.time()-t0:.1f}s', flush=True)
    assert row == rows
    lp.flush(); del lp, head, fn, hidden; torch.cuda.empty_cache()
    man = dict(kind='teacher_wt2_151', windows=10, window_len=2048, per_window_rows=2047,
               rows=int(rows), vocab=VOCAB, offsets=offsets,
               tokens_file=str(C.WT2 / 'wt2_slice.npz'),
               tokens_sha256=hashlib.sha256((C.WT2 / 'wt2_slice.npz').read_bytes()).hexdigest(),
               logprobs_file=str(C.TEACHER_WT2 / 'wt2_logprobs.npy'),
               logprobs_sha256=C.sha256_file(C.TEACHER_WT2 / 'wt2_logprobs.npy'),
               wall_s=round(time.time() - t0, 1))
    (C.TEACHER_WT2 / 'manifest151.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    C.append(out, man)
    print('TEACHER_WT2_151 DONE', man['logprobs_sha256'], man['wall_s'], flush=True)


if __name__ == '__main__':
    main()
