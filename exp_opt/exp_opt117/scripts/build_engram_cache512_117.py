"""Extract compact Engram rows required by cal256_qwen4 into RAM-resident cache.

The BF16 Engram table is 40.96 GiB; random row gathers for 262k calibration tokens
are extremely slow from disk. This script computes all layer-1 PLE ngram ids for
cal256_qwen4, extracts only the unique rows from the 128 safetensors shards in one
sequential pass, and stores:
  table.npy [n_unique,128] uint16 (bf16 bits)
  lut.npy   [total_rows] int32 mapping global ngram row id -> compact row index
  meta.json
"""
from __future__ import annotations
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
from welq.models.qwen4_stream import Qwen4StreamModel
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', default=str(WORK / 'cal512_qwen4.pt'))
    ap.add_argument('--out', default=str(WORK / 'engram_compact_cal512'))
    ap.add_argument('--chunk', type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    tokens = torch.load(args.tokens, weights_only=False)['tokens'].long()
    N, T = tokens.shape
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=4)
    layer = model._make_layer(1)
    ple = layer.ple.ple_embedding
    dev = model.device
    all_ids = []
    with torch.no_grad():
        for b0 in range(0, N, args.chunk):
            ids = tokens[b0:b0 + args.chunk].to(dev)
            history = torch.cat([ids.new_full((ids.shape[0], ple.context_len), ple.eos_token_id), ids], dim=-1)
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
            ngram_ids = torch.cat(blocks, dim=-1)[:, -T:]
            all_ids.append(ngram_ids.long().cpu().numpy())
    ngram_ids = np.concatenate(all_ids, axis=0)
    assert ngram_ids.shape == (N, T, 16), ngram_ids.shape
    del layer, ple, model
    torch.cuda.empty_cache()
    print('computed ngram ids', ngram_ids.shape, 'in', round(time.time() - t0, 1), flush=True)
    rows_total = 128 * 1250028  # 160,003,584 padded ngram vocab
    assert int(ngram_ids.max()) < rows_total
    uniq = np.unique(ngram_ids.ravel())
    n_unique = len(uniq)
    print('unique rows', n_unique, 'elapsed', round(time.time() - t0, 1), flush=True)
    lut = np.full((rows_total,), -1, dtype=np.int32)
    lut[uniq] = np.arange(n_unique, dtype=np.int32)
    np.save(str(outdir / 'lut.npy'), lut)
    del lut, ngram_ids
    # extract rows from shards sequentially
    idx = json.load(open(BASE / 'model.safetensors.index.json'))
    wm = idx['weight_map']
    R = 1250028
    prefix = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    table = np.empty((n_unique, 128), dtype=np.uint16)
    # map global uniq -> compact index arange since uniq sorted
    for sh in range(128):
        lo = sh * R; hi = (sh + 1) * R
        a = np.searchsorted(uniq, lo, side='left')
        b = np.searchsorted(uniq, hi, side='left')
        if a == b:
            continue
        key = f'{prefix}.shard_{sh}.weight'
        shard_file = wm[key]
        sel = uniq[a:b] - lo
        with safe_open(str(BASE / shard_file), framework='pt', device='cpu') as fh:
            t = fh.get_tensor(key)
            arr = t.view(torch.uint16).numpy()
        table[a:b] = arr[sel]
        del t, arr
        if sh % 16 == 0:
            print('shard', sh, 'rows', a, b, 'elapsed', round(time.time() - t0, 1), flush=True)
    np.save(str(outdir / 'table.npy'), table)
    meta = dict(kind='engram_compact_cal512', source='Qwen/Qwen4-35B-A3B BF16 ngram table',
                tokens_file='exp_opt/exp_opt117/work/cal512_qwen4.pt', n_tokens=int(N * T),
                n_ngram_ids=int(N * T * 16), n_unique_rows=int(n_unique),
                rows_total=int(rows_total), table_bytes=int(table.nbytes),
                lut_bytes=int(rows_total * 4), wall_s=round(time.time() - t0, 1))
    (outdir / 'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    with open(RES / 'cal512_engram_cache117.jsonl', 'a') as f:
        f.write(json.dumps(meta, sort_keys=True) + '\n')
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == '__main__':
    main()
