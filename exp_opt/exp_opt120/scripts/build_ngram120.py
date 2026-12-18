"""exp120: build compact cal_long Engram n-gram caches from exact base BF16 rows and
v118 Had128+NF4 packed rows (for layer-1 PLE in X_t / X_q prefix passes)."""
from __future__ import annotations
import sys, os, json, time, gc, hashlib, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts'))
import numpy as np, torch
from safetensors import safe_open
from stream120 import (build_batches, NGRAM_DIR, V118, BASE, RES, EOS, ROWS_TOTAL, SHARD_ROWS, N_SHARDS)

ROW_BYTES = 66

@torch.no_grad()
def compute_ngram_ids_all(batches, dev='cuda:0'):
    from qwen4_stream117 import Qwen4StreamModel
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=2)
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
        ngram_ids = torch.cat(blocks, dim=-1)[:, -T:, :]  # [B,T,16]
        out.append(ngram_ids.reshape(-1).long().cpu().numpy())
        del ids, history, shifted, blocks, ngram_ids, mixed
        if (bi + 1) % 20 == 0:
            print(f'  ngram ids batch {bi+1}/{len(batches)} {time.time()-t0:.1f}s', flush=True)
    del layer, model; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(NGRAM_DIR))
    args = ap.parse_args()
    out = Path(args.out_dir)
    if (out / 'meta.json').exists():
        print('exists', out, (out / 'meta.json').read_text(), flush=True); return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    batches = build_batches()
    print('batches', len(batches), 'padded', sum(b['n_tokens'] for b in batches),
          'valid', sum(b['n_valid'] for b in batches), flush=True)
    ids = compute_ngram_ids_all(batches)
    assert ids.size == sum(b['n_tokens'] for b in batches) * 16
    uniq = np.unique(ids)
    n_unique = len(uniq)
    print('ngram ids total', ids.size, 'unique', n_unique, 'elapsed', round(time.time()-t0,1), flush=True)
    del ids; gc.collect()
    assert int(uniq.max()) < ROWS_TOTAL
    np.save(str(out / 'uniq.npy'), uniq)
    # ---- BF16 compact table from base shards ----
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    prefix = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    tab_bf = np.lib.format.open_memmap(str(out / 'table_bf16.npy'), mode='w+', dtype=np.uint16,
                                       shape=(n_unique, 128))
    for sh in range(N_SHARDS):
        lo = sh * SHARD_ROWS; hi = (sh + 1) * SHARD_ROWS
        a = int(np.searchsorted(uniq, lo, side='left')); b = int(np.searchsorted(uniq, hi, side='left'))
        if a == b: continue
        key = f'{prefix}.shard_{sh}.weight'
        with safe_open(str(BASE / wm[key]), framework='pt', device='cpu') as fh:
            W = fh.get_tensor(key)
        arr = W.view(torch.uint16).numpy()
        sel = (uniq[a:b] - lo).astype(np.int64)
        tab_bf[a:b] = arr[sel]
        del W, arr, sel
        if sh % 16 == 0 or sh == N_SHARDS - 1:
            print('  bf16 shard', sh, '/', N_SHARDS, round(time.time()-t0,1), flush=True)
    tab_bf.flush(); del tab_bf
    # ---- NF4 packed rows from v118 engram binary ----
    src = V118 / 'engram_had128_nf4.bin'
    mm = np.memmap(str(src), dtype=np.uint8, mode='r', shape=(ROWS_TOTAL, ROW_BYTES))
    rows_path = out / 'rows_nf4.bin'
    with open(rows_path, 'wb') as f:
        for a in range(0, n_unique, 500_000):
            b = min(n_unique, a + 500_000)
            rows = np.asarray(mm[uniq[a:b]])
            assert rows.shape == (b - a, ROW_BYTES)
            f.write(rows.tobytes())
            del rows
            print('  nf4 rows', a, '/', n_unique, round(time.time()-t0,1), flush=True)
    del mm
    meta = dict(kind='ngram_cal_long120', batches=len(batches),
                padded_tokens=sum(b['n_tokens'] for b in batches),
                valid_tokens=sum(b['n_valid'] for b in batches),
                n_ngram_ids=int(n_unique) if False else int(batches and sum(b['n_tokens'] for b in batches) * 16),
                n_unique_rows=int(n_unique),
                table_bf16_bytes=int(n_unique * 128 * 2),
                rows_nf4_bytes=int(rows_path.stat().st_size),
                base_prefix=prefix, nf4_source=str(src.resolve()),
                wall_s=round(time.time()-t0,1))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    with open(RES / 'ngram_cal_long120.jsonl', 'w') as f: f.write(json.dumps(meta, sort_keys=True) + '\n')
    print(json.dumps(meta, indent=1, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
