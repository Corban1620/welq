"""exp149 Step 0.2b: compact n-gram tables for cal_sc_qwen4 windows.

Builds (1) exact BF16 row table for all unique layer-1 ngram ids of cal_sc and
(2) the same rows decoded through the locked WELQ-Engram-v2 codec
(Had128+V2-Trellis-4bpw L=5 TB_circ fast-scale).
"""
from __future__ import annotations
import os, sys, json, time, gc, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts')]
import numpy as np
import torch
import common149 as C
from stream149 import build_batches149

ROWS_TOTAL = 160_003_584
SHARD_ROWS = 1_250_028
N_SHARDS = 128


@torch.no_grad()
def compute_ngram_ids_all(batches, dev=C.DEV):
    from qwen4_stream117 import Qwen4StreamModel
    model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, max_layers=2)
    layer = model._make_layer(1)
    ple = layer.ple.ple_embedding
    out = []
    t0 = time.time()
    for bi, bm in enumerate(batches):
        ids = bm['ids'].to(dev)
        B, T = ids.shape
        history = torch.cat([ids.new_full((B, ple.context_len), ple.eos_token_id), ids], dim=-1)
        shifted = [ple._shift_right_ignore_eos(history, shift) for shift in range(ple.ngram_size)]
        blocks = []
        for ngram in range(2, ple.ngram_size + 1):
            start = (ngram - 2) * ple.heads_per_ngram
            end = start + ple.heads_per_ngram
            mixed = shifted[0] * ple.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * ple.layer_multipliers[pos])
            hvs = ple.ngram_heads_vocab_sizes[start:end]
            hos = ple.ngram_heads_offsets[start:end]
            ngram_ids = torch.remainder(mixed.unsqueeze(-1), hvs.view(1, 1, -1)) + hos.view(1, 1, -1)
            blocks.append(ngram_ids)
        ngram_ids = torch.cat(blocks, dim=-1)[:, -T:, :]
        out.append(ngram_ids.reshape(-1).long().cpu().numpy())
        del ids, history, shifted, blocks, ngram_ids, mixed
        if (bi + 1) % 10 == 0:
            print(f'  ngram ids batch {bi+1}/{len(batches)} {time.time()-t0:.1f}s', flush=True)
    del layer, model; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(out)


@torch.no_grad()
def main():
    t0 = time.time()
    out_jsonl = C.RES / 'step0_ngram_sc149.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    C.NGRAM_SC_DIR.mkdir(parents=True, exist_ok=True)
    assert not (C.NGRAM_SC_DIR / 'DONE').exists(), 'ngram_sc tables already built'
    batches = build_batches149()
    padded = sum(b['n_tokens'] for b in batches)
    valid = sum(b['n_valid'] for b in batches)
    print('batches', len(batches), 'padded', padded, 'valid', valid,
          'per_bucket', [sum(b['n_valid'] for b in batches if b['bucket'] == k) for k in range(4)], flush=True)
    ids = compute_ngram_ids_all(batches)
    assert ids.size == padded * 16, (ids.size, padded * 16)
    uniq = np.unique(ids)
    n_unique = len(uniq)
    print('ngram ids total', ids.size, 'unique', n_unique, 'elapsed', round(time.time() - t0, 1), flush=True)
    del ids; gc.collect()
    assert int(uniq.max()) < ROWS_TOTAL
    np.save(str(C.NGRAM_SC_UNIQ), uniq)
    idx = json.load(open(C.BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    prefix = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    tab_bf = np.lib.format.open_memmap(str(C.NGRAM_SC_BF16), mode='w+', dtype=np.uint16,
                                       shape=(n_unique, 128))
    from safetensors import safe_open
    for sh in range(N_SHARDS):
        lo = sh * SHARD_ROWS; hi = (sh + 1) * SHARD_ROWS
        a = int(np.searchsorted(uniq, lo, side='left')); b = int(np.searchsorted(uniq, hi, side='left'))
        if a == b: continue
        key = f'{prefix}.shard_{sh}.weight'
        with safe_open(str(C.BASE / wm[key]), framework='pt', device='cpu') as fh:
            W = fh.get_tensor(key)
        arr = W.view(torch.uint16).numpy()
        sel = (uniq[a:b] - lo).astype(np.int64)
        tab_bf[a:b] = arr[sel]
        del W, arr, sel
        if sh % 16 == 0 or sh == N_SHARDS - 1:
            print('  bf16 shard', sh, '/', N_SHARDS, round(time.time() - t0, 1), flush=True)
    tab_bf.flush(); del tab_bf
    bf_sha = C.sha256_file(C.NGRAM_SC_BF16)
    print('bf16 table bytes', C.NGRAM_SC_BF16.stat().st_size, 'sha', bf_sha[:16], flush=True)
    # decoded WELQ-Engram-v2
    from welq.quant.engram_codec_v2 import V2Trellis4Codec
    codec = V2Trellis4Codec(L=5, n_lut=1024, tb_mode=2, Kc=8, device=C.DEV,
                            build_dir=str(C.BD), scale_mult=1.15, ls_refine=True)
    src = np.load(str(C.NGRAM_SC_BF16), mmap_mode='r')
    out = np.lib.format.open_memmap(str(C.NGRAM_SC_V2), mode='w+', dtype=np.uint16,
                                    shape=(n_unique, 128))
    t1 = time.time(); enc_s = 0.0; dec_s = 0.0
    for a in range(0, n_unique, 65536):
        b = min(n_unique, a + 65536); c = b - a
        x = torch.from_numpy(np.asarray(src[a:b])).view(torch.bfloat16).to(C.DEV)
        te = time.time(); p = codec.encode_rows_fast_scale(x); torch.cuda.synchronize(); enc_s += time.time() - te
        td = time.time(); xh = codec.decode_packed(p['codes'], p['scale_f16']).to(torch.bfloat16); torch.cuda.synchronize(); dec_s += time.time() - td
        assert tuple(xh.shape) == (c, 128)
        out[a:b] = xh.cpu().view(torch.uint16).numpy()
        del x, p, xh
        if (a // 65536) % 8 == 0:
            print('cal_sc v2 compact', a, '/', n_unique, '%.1fs' % (time.time() - t1), flush=True)
    out.flush(); del out, src
    v2_sha = C.sha256_file(C.NGRAM_SC_V2)
    print('v2 table bytes', C.NGRAM_SC_V2.stat().st_size, 'sha', v2_sha[:16],
          'wall', round(time.time() - t1, 1), flush=True)
    meta = dict(kind='ngram_sc149', name='cal_sc_qwen4_ngram',
                batches=len(batches), padded_tokens=int(padded), valid_tokens=int(valid),
                valid_per_bucket=[int(sum(b['n_valid'] for b in batches if b['bucket'] == k)) for k in range(4)],
                n_ngram_ids=int(padded * 16), n_unique_rows=int(n_unique),
                uniq_path=str(C.NGRAM_SC_UNIQ), uniq_bytes=int(C.NGRAM_SC_UNIQ.stat().st_size),
                bf16_table_path=str(C.NGRAM_SC_BF16), bf16_table_bytes=int(C.NGRAM_SC_BF16.stat().st_size),
                bf16_table_sha256=bf_sha,
                v2_table_path=str(C.NGRAM_SC_V2), v2_table_bytes=int(C.NGRAM_SC_V2.stat().st_size),
                v2_table_sha256=v2_sha,
                codec='Had128+V2-Trellis-4bpw-L5-TB-fast', L=5, n_lut=1024, tb_mode=2,
                scale_mult=1.15, T=64, encode_gpu_s=round(enc_s, 2), decode_gpu_s=round(dec_s, 2),
                wall_s=round(time.time() - t0, 1))
    (C.NGRAM_SC_DIR / 'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    (C.NGRAM_SC_DIR / 'DONE').write_text('1')
    C.append(out_jsonl, meta)
    print('NGRAM_SC149 DONE', flush=True)


if __name__ == '__main__':
    main()
