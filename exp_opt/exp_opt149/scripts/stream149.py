"""exp149 streaming helpers over cal_sc_qwen4 (4 equal-token buckets, each 98,304)."""
from __future__ import annotations
import os, sys, json, time, math, gc, shutil, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts')]
import numpy as np
import torch
import common149 as C
from stream127 import (capture_stream_pass127, forward_packed_stream127,
                       BucketHessCapture, LayerCapture127)
from stream121 import (DiskStream, MemStream, split_bytes_gpu, load_hidden_gpu,
                       init_streams_from_embeddings, prep_batch, make_bf16_layer,
                       run_layer_stream, HessCapture, blend_quant_into_ht, EOS, HC, HIDDEN, HC_DIM)


def build_batches149(cal_path=None, max_padded=16000, max_batch=8, max_attn=25_000_000):
    """Deterministic right-padded batches over cal_sc windows; bucket order 0..3."""
    cal_path = Path(cal_path or C.CAL_SC)
    d = torch.load(str(cal_path), map_location='cpu', weights_only=False)
    windows = d['windows']; buckets = d['buckets'].tolist()
    assert len(windows) == 192 and len(buckets) == 192
    all_batches = []
    for b in range(4):
        idxs = [i for i, bb in enumerate(buckets) if int(bb) == b]
        order = sorted(idxs, key=lambda i: (len(windows[i]), i))
        raw = []; cur = []; cur_tmax = 0
        for wi in order:
            L = len(windows[wi])
            cand_tmax = max(cur_tmax, L); cand_b = len(cur) + 1
            if cur and (cand_tmax * cand_b > max_padded or cand_b > max_batch
                        or cand_b * cand_tmax * cand_tmax > max_attn):
                raw.append(cur); cur = [wi]; cur_tmax = L
            else:
                cur.append(wi); cur_tmax = cand_tmax
        if cur:
            raw.append(cur)
        for wins in raw:
            B = len(wins); Tmax = max(len(windows[w]) for w in wins)
            ids = torch.full((B, Tmax), EOS, dtype=torch.long)
            am = torch.zeros((B, Tmax), dtype=torch.long)
            valid = np.zeros((B, Tmax), dtype=bool)
            for j, wi in enumerate(wins):
                L = len(windows[wi])
                ids[j, :L] = windows[wi]
                am[j, :L] = 1
                valid[j, :L] = True
            all_batches.append(dict(index=len(all_batches), bucket=int(b), wins=list(wins),
                                    lens=[int(len(windows[w])) for w in wins], B=B, Tmax=Tmax,
                                    ids=ids, am=am, valid_np=valid.reshape(-1),
                                    valid=torch.from_numpy(valid.reshape(-1)),
                                    n_valid=int(valid.sum()), n_tokens=B * Tmax))
    for b in range(4):
        nv = sum(x['n_valid'] for x in all_batches if x['bucket'] == b)
        assert nv == C.BUCKET_TARGET, (b, nv, C.BUCKET_TARGET)
    return all_batches


class CalScNgramBF16(torch.nn.Module):
    def __init__(self, device=C.DEV, dtype=torch.bfloat16):
        super().__init__()
        self.device = torch.device(device); self.dtype = dtype
        self.weight = torch.empty(0, dtype=torch.float16)
        self.uniq = np.load(str(C.NGRAM_SC_UNIQ))
        self.table = np.load(str(C.NGRAM_SC_BF16), mmap_mode='r')
        self.out_device = self.device

    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        flat = ngram_ids.reshape(-1).cpu().numpy()
        idx = np.searchsorted(self.uniq, flat)
        assert int(idx.max()) < len(self.uniq)
        assert np.array_equal(self.uniq[idx], flat), 'cal_sc bf16 ngram id missing'
        rows = np.asarray(self.table[idx])
        t = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*shp, 128)


class CalScNgramV2(torch.nn.Module):
    def __init__(self, device=C.DEV, dtype=torch.bfloat16):
        super().__init__()
        self.device = torch.device(device); self.dtype = dtype
        self.weight = torch.empty(0, dtype=torch.float16)
        self.uniq = np.load(str(C.NGRAM_SC_UNIQ))
        self.table = np.load(str(C.NGRAM_SC_V2), mmap_mode='r')
        self.out_device = self.device

    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        flat = ngram_ids.reshape(-1).cpu().numpy()
        idx = np.searchsorted(self.uniq, flat)
        assert int(idx.max()) < len(self.uniq)
        assert np.array_equal(self.uniq[idx], flat), 'cal_sc v2 ngram id missing'
        rows = np.asarray(self.table[idx])
        t = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*shp, 128)
