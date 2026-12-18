"""exp118 Step2: build /dev/shm compact Engram caches for full Mia-11 eval tokens.
BF16 table from exact base ngram shards; NF4 table strictly decoded from packed checkpoint binary."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from safetensors import safe_open
from qwen4_stream117 import Qwen4StreamModel
from welq.quant.engram_codec import NF4Codec
from packed118 import CKPT, BASE, WORK, RES
EXP = ROOT / 'exp_opt/exp_opt118'; EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
ROWS_TOTAL = 160_003_584; SHARD_ROWS = 1250028; N_SHARDS = 128
FULL_IN = WORK / 'qwen4_full_inputs.json'
OUT_BF16 = Path('/dev/shm/engram_compact_full_bf16')
OUT_NF4 = Path('/dev/shm/engram_compact_full_nf4')

def compute_ngram_ids_full(items, dev='cuda:0', max_padded=16000, max_batch=8):
    # Replicate eval_packed118.prepare_batches exactly (sorted by length then id, padded eos tails).
    enc_sorted = sorted(items, key=lambda it: (len(it['ids']), it['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > max_padded or len(cand) > max_batch):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur: batches.append(cur)
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=2)
    layer = model._make_layer(1)
    ple = layer.ple.ple_embedding
    out = []; padded_tokens = 0
    with torch.no_grad():
        for idx, batch in enumerate(batches):
            B = len(batch); Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((B, Tmax), ple.eos_token_id, dtype=torch.long, device=dev)
            for bi, it in enumerate(batch):
                ids[bi, :len(it['ids'])] = torch.tensor(it['ids'], dtype=torch.long, device=dev)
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
            ngram_ids = torch.cat(blocks, dim=-1)[:, -Tmax:, :].reshape(-1).cpu().numpy()
            out.append(ngram_ids.astype(np.int64))
            padded_tokens += B * Tmax
            print('ngram batch', idx, '/', len(batches), 'B', B, 'Tmax', Tmax, flush=True)
    del layer, model; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(out), int(padded_tokens), len(batches)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--chunk', type=int, default=8192); args = ap.parse_args()
    t0 = time.time()
    raw = json.load(open(FULL_IN))
    items = raw['items']; assert len(items) == 160
    ids_all, padded_tokens, n_batches = compute_ngram_ids_full(items)
    print('total ngram ids', ids_all.shape, 'padded_tokens', padded_tokens, 'batches', n_batches, 'elapsed', round(time.time()-t0,1), flush=True)
    uniq = np.unique(ids_all); n_unique = len(uniq)
    print('unique ngram rows', n_unique, 'elapsed', round(time.time()-t0,1), flush=True)
    assert int(ids_all.max()) < ROWS_TOTAL
    for d in (OUT_BF16, OUT_NF4):
        d.mkdir(parents=True, exist_ok=True)
    lut = np.full((ROWS_TOTAL,), -1, dtype=np.int32)
    lut[uniq] = np.arange(n_unique, dtype=np.int32)
    lut_path = OUT_BF16 / 'lut.npy'; np.save(str(lut_path), lut)
    if (OUT_NF4/'lut.npy').exists() or (OUT_NF4/'lut.npy').is_symlink(): (OUT_NF4/'lut.npy').unlink()
    os.symlink(str(lut_path), str(OUT_NF4/'lut.npy'))
    del lut
    tab_bf = np.lib.format.open_memmap(str(OUT_BF16/'table.npy'), mode='w+', dtype=np.uint16, shape=(n_unique,128))
    tab_nf = np.lib.format.open_memmap(str(OUT_NF4/'table.npy'), mode='w+', dtype=np.uint16, shape=(n_unique,128))
    # BF16 rows from base shards
    idx = json.load(open(BASE/'model.safetensors.index.json')); wm = idx['weight_map']
    prefix = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    for sh in range(N_SHARDS):
        lo = sh*SHARD_ROWS; hi = (sh+1)*SHARD_ROWS
        a = int(np.searchsorted(uniq, lo, side='left')); b = int(np.searchsorted(uniq, hi, side='left'))
        if a == b: continue
        key = f'{prefix}.shard_{sh}.weight'
        with safe_open(str(BASE/wm[key]), framework='pt', device='cpu') as fh:
            W = fh.get_tensor(key)
        arr = W.view(torch.uint16).numpy()
        sel = uniq[a:b] - lo
        tab_bf[a:b] = arr[sel]
        del W, arr
        if sh % 16 == 0: print('bf16 shard', sh, 'elapsed', round(time.time()-t0,1), flush=True)
    tab_bf.flush(); del tab_bf
    # NF4 rows strictly from packed binary file
    nf4 = NF4Codec.load_lut(str(EXP116/'work/engram_codecs/nf4_levels.pt'), device='cuda:0')
    binp = CKPT / 'engram_had128_nf4.bin'
    mm = np.memmap(str(binp), dtype=np.uint8, mode='r', shape=(ROWS_TOTAL, 66))
    for a in range(0, n_unique, args.chunk):
        b = min(n_unique, a + args.chunk)
        ids = uniq[a:b]
        rows = np.asarray(mm[ids])
        codes = torch.from_numpy(np.ascontiguousarray(rows[:, :64])).to('cuda:0')
        sbits = torch.from_numpy(np.ascontiguousarray(rows[:, 64:66])).view(torch.float16).reshape(-1).to('cuda:0')
        dec = nf4.decode_packed(codes, sbits).to(torch.bfloat16)
        tab_nf[a:b] = dec.cpu().view(torch.uint16).numpy()
        del rows, codes, sbits, dec
        if (a // args.chunk) % 32 == 0:
            print('nf4 chunk', a, '/', n_unique, 'elapsed', round(time.time()-t0,1), flush=True)
    tab_nf.flush(); del tab_nf, mm
    # SQNR sample from match of full packed decode vs base rows for overlap sample
    for d, kind in ((OUT_BF16,'engram_compact_full_bf16'), (OUT_NF4,'engram_compact_full_nf4')):
        meta = dict(kind=kind, n_unique_rows=int(n_unique), rows_total=ROWS_TOTAL,
                    table_bytes=int(n_unique*128*2), lut_bytes=int(ROWS_TOTAL*4),
                    n_tokens_total=int(sum(len(x['ids']) for x in items)),
                    n_padded_tokens=int(padded_tokens), n_batches=int(n_batches),
                    n_ngram_ids=int(ids_all.shape[0]))
        (d/'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    rec = dict(kind='eval_engram_cache118', n_conversations=160, n_tokens_total=int(sum(len(x['ids']) for x in items)),
               n_padded_tokens=int(padded_tokens), n_batches=int(n_batches),
               n_ngram_ids=int(ids_all.shape[0]), n_unique_rows=int(n_unique),
               table_bytes=int(n_unique*128*2), lut_bytes=int(ROWS_TOTAL*4),
               bf16_dir=str(OUT_BF16), nf4_dir=str(OUT_NF4),
               nf4_source=str(binp.relative_to(ROOT)), wall_s=round(time.time()-t0,1),
               manifest_sha256=hashlib.sha256((ROOT/'welq/eval/MANIFEST.json').read_bytes()).hexdigest())
    with open(RES/'step2_eval_engram_cache118.jsonl','w') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,indent=1,sort_keys=True))
if __name__=='__main__': main()
