"""exp118 Step1: encode full 160,003,584-row Engram table with Had128+NF4 (66 B/row,
10,560,236,544 B <= Mia ceiling 10,560,240,920 B) to repo-disk raw binary, build cal512
BF16 + NF4 compact caches, and verify random 100k-row reload bit-exactness (bit_error=0.0)."""
from __future__ import annotations
import sys, os, json, time, argparse, gc, hashlib, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from safetensors import safe_open
from qwen4_stream117 import Qwen4StreamModel
from welq.quant.engram_codec import NF4Codec
EXP = ROOT / 'exp_opt/exp_opt118'; WORK = EXP / 'work'; RES = EXP / 'results'
REPO = EXP / 'work_repo'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
EXP116 = ROOT / 'exp_opt/exp_opt116'
TOK = WORK / 'cal512_qwen4.pt'
ROWS_TOTAL = 160_003_584
ROW_BYTES = 66
ROW_BYTES_TOTAL = ROWS_TOTAL * ROW_BYTES
assert ROW_BYTES_TOTAL == 10560236544 <= 10560240920
SHARD_ROWS = 1250028
N_SHARDS = 128
assert SHARD_ROWS * N_SHARDS == ROWS_TOTAL

def compute_cal_ngram_ids(tokens):
    dev = 'cuda:0'
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=2)
    layer = model._make_layer(1)
    ple = layer.ple.ple_embedding
    N, T = tokens.shape
    all_ids = []
    with torch.no_grad():
        for b0 in range(0, N, 16):
            ids = tokens[b0:b0+16].to(dev)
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
    del layer, model; gc.collect(); torch.cuda.empty_cache()
    return ngram_ids

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--chunk', type=int, default=32768); args = ap.parse_args()
    t00 = time.time()
    REPO.mkdir(parents=True, exist_ok=True)
    ckpt = WORK / 'welq_qwen4_35b_12gb_v118'; ckpt.mkdir(parents=True, exist_ok=True)
    tokens = torch.load(str(TOK), weights_only=False)['tokens'].long()
    assert tokens.shape == (512, 1024)
    ngram_ids = compute_cal_ngram_ids(tokens)
    uniq = np.unique(ngram_ids.ravel())
    n_unique = len(uniq)
    lut = np.full((ROWS_TOTAL,), -1, dtype=np.int32)
    lut[uniq] = np.arange(n_unique, dtype=np.int32)
    cdir_bf16 = WORK / 'engram_compact_cal512_bf16'; cdir_nf4 = WORK / 'engram_compact_cal512_nf4'
    for d in (cdir_bf16, cdir_nf4): d.mkdir(parents=True, exist_ok=True)
    lut_path = cdir_bf16 / 'lut.npy'
    np.save(str(lut_path), lut)
    if (cdir_nf4 / 'lut.npy').exists() or (cdir_nf4 / 'lut.npy').is_symlink(): (cdir_nf4 / 'lut.npy').unlink()
    os.symlink(str(lut_path.resolve()), str(cdir_nf4 / 'lut.npy'))
    print('cal ngram unique rows', n_unique, 'elapsed', round(time.time()-t00,1), flush=True)
    del lut, ngram_ids; gc.collect()
    nf4 = NF4Codec.load_lut(str(EXP116 / 'work/engram_codecs/nf4_levels.pt'), device='cuda:0')
    levels_f16 = nf4.levels_f16.cpu().contiguous()
    lut_bytes_path = ckpt / 'engram_nf4_lut.bin'
    levels_f16.view(torch.uint16).numpy().astype('<u2').tofile(lut_bytes_path)
    assert lut_bytes_path.stat().st_size == 32
    bin_phys = REPO / 'engram_had128_nf4.bin'
    bin_link = ckpt / 'engram_had128_nf4.bin'
    if bin_link.exists() or bin_link.is_symlink(): bin_link.unlink()
    os.symlink(str(bin_phys.resolve()) if bin_phys.exists() else str(bin_phys), str(bin_link))
    # compact tables memmap
    tab_bf16_path = cdir_bf16 / 'table.npy'; tab_nf4_path = cdir_nf4 / 'table.npy'
    tab_bf16 = np.lib.format.open_memmap(str(tab_bf16_path), mode='w+', dtype=np.uint16, shape=(n_unique, 128))
    tab_nf4 = np.lib.format.open_memmap(str(tab_nf4_path), mode='w+', dtype=np.uint16, shape=(n_unique, 128))
    big = np.memmap(str(bin_phys), dtype=np.uint8, mode='w+', shape=(ROWS_TOTAL, ROW_BYTES))
    # reload sample indices and reference arrays
    sample_ids = np.linspace(0, ROWS_TOTAL - 1, 100000, dtype=np.int64)
    sample_orig = np.empty((len(sample_ids), 128), dtype=np.uint16)
    sample_bytes = np.empty((len(sample_ids), ROW_BYTES), dtype=np.uint8)
    sample_ptr = 0
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    prefix = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    enc_time = 0.0
    for sh in range(N_SHARDS):
        sh_key = f'{prefix}.shard_{sh}.weight'
        with safe_open(str(BASE / wm[sh_key]), framework='pt', device='cpu') as fh:
            W = fh.get_tensor(sh_key)  # [SHARD_ROWS,128] bf16
        assert tuple(W.shape) == (SHARD_ROWS, 128)
        W_u16 = W.view(torch.uint16).numpy()
        lo = sh * SHARD_ROWS; hi = (sh + 1) * SHARD_ROWS
        ca = int(np.searchsorted(uniq, lo, side='left')); cb = int(np.searchsorted(uniq, hi, side='left'))
        cptr = ca
        for a in range(0, SHARD_ROWS, args.chunk):
            b = min(SHARD_ROWS, a + args.chunk); c = b - a
            row0 = lo + a; row1 = lo + b
            x = torch.from_numpy(np.ascontiguousarray(W_u16[a:b])).view(torch.bfloat16).to('cuda:0')
            t1 = time.time()
            p = nf4.encode_rows(x.float())
            enc_time += time.time() - t1
            codes = p['codes'].cpu().numpy(); sb = p['scale_bits'].cpu().numpy().astype('<u2')
            buf = np.empty((c, ROW_BYTES), dtype=np.uint8)
            buf[:, :64] = codes
            buf[:, 64:66] = sb.view(np.uint8).reshape(c, 2)
            big[row0:row1, :] = buf
            # compact cal rows in [row0,row1)
            while cptr < cb and uniq[cptr] < row1:
                # gather contiguous uniq entries within this chunk
                e = cptr
                while e < cb and uniq[e] < row1: e += 1
                lids = (uniq[cptr:e] - row0).astype(np.int64)
                tab_bf16[cptr:e] = W_u16[a + lids, :]
                # decode NF4 subset
                lid_t = torch.from_numpy(lids).to('cuda:0')
                dec = nf4.decode_packed(p['codes'][lid_t], p['scale_f16'][lid_t]).to(torch.bfloat16)
                tab_nf4[cptr:e] = dec.cpu().view(torch.uint16).numpy()
                del lid_t, dec
                cptr = e
            # sample reference (normally no or few per chunk)
            while sample_ptr < len(sample_ids) and sample_ids[sample_ptr] < row1:
                # find next sample >= row0 (sample indices evenly spaced, usually sparse)
                if sample_ids[sample_ptr] < row0:
                    sample_ptr += 1; continue
                sp = sample_ids[sample_ptr]
                if sp >= row1: break
                li = int(sp - row0)
                sample_orig[sample_ptr] = W_u16[a + li]
                sample_bytes[sample_ptr] = buf[li]
                sample_ptr += 1
            del x, p, codes, sb, buf
        del W, W_u16
        if sh % 8 == 0 or sh == N_SHARDS - 1:
            print('shard', sh, '/', N_SHARDS, 'elapsed', round(time.time()-t00,1), 'enc', round(enc_time,1), flush=True)
    big.flush(); del big
    tab_bf16.flush(); del tab_bf16
    tab_nf4.flush(); del tab_nf4
    assert sample_ptr == len(sample_ids), sample_ptr
    # reload check from raw binary file
    t_chk = time.time()
    mm = np.memmap(str(bin_phys), dtype=np.uint8, mode='r', shape=(ROWS_TOTAL, ROW_BYTES))
    maxdiff = 0
    dec_ref = np.empty((len(sample_ids), 128), dtype=np.uint16)
    for a in range(0, len(sample_ids), 8192):
        b = min(len(sample_ids), a + 8192)
        ids = sample_ids[a:b]
        rows = np.asarray(mm[ids])  # [n,66] uint8
        maxdiff = max(maxdiff, int(np.abs(rows.astype(np.int16) - sample_bytes[a:b].astype(np.int16)).max()))
        codes_t = torch.from_numpy(np.ascontiguousarray(rows[:, :64])).to('cuda:0')
        sb_t = torch.from_numpy(np.ascontiguousarray(rows[:, 64:66])).view(torch.float16).reshape(-1).to('cuda:0')
        dec = nf4.decode_packed(codes_t, sb_t).to(torch.bfloat16)
        dec_ref[a:b] = dec.cpu().view(torch.uint16).numpy()
        del rows, codes_t, sb_t, dec
    # sample quantization SQNR vs original
    orig = torch.from_numpy(np.ascontiguousarray(sample_orig)).view(torch.bfloat16).float()
    ref = torch.from_numpy(np.ascontiguousarray(dec_ref)).view(torch.bfloat16).float()
    sig = float(orig.square().sum()); err = float((orig - ref).square().sum())
    sqnr = 10 * math.log10(sig / max(err, 1e-30)); rms = math.sqrt(err / max(sig, 1e-30))
    del mm
    assert maxdiff == 0, maxdiff
    file_bytes = bin_phys.stat().st_size
    assert file_bytes == ROW_BYTES_TOTAL <= 10560240920
    # write compact metas
    meta_bf = dict(kind='engram_compact_cal512_bf16', source='Qwen/Qwen4-35B-A3B BF16 ngram table',
                   tokens_file=str(TOK), n_tokens=524288, n_unique_rows=int(n_unique), rows_total=ROWS_TOTAL,
                   table_bytes=int(n_unique*128*2), lut_bytes=int(ROWS_TOTAL*4))
    (cdir_bf16 / 'meta.json').write_text(json.dumps(meta_bf, indent=1, sort_keys=True))
    meta_nf = dict(meta_bf); meta_nf.update(kind='engram_compact_cal512_nf4', codec='Had128+NF4')
    (cdir_nf4 / 'meta.json').write_text(json.dumps(meta_nf, indent=1, sort_keys=True))
    rec = dict(kind='engram_full_encode118', codec='Had128+NF4', rows_total=ROWS_TOTAL, bytes_per_row=ROW_BYTES,
               stored_bytes=int(ROW_BYTES_TOTAL), file_bytes=int(file_bytes), budget_ceiling=10560240920,
               lut_bytes=32, total_engram_files_bytes=int(file_bytes+32), le_mia_ceiling=bool(file_bytes <= 10560240920),
               token_lut_file=str(lut_path.relative_to(ROOT)), compact_bf16_dir=str(cdir_bf16.relative_to(ROOT)),
               compact_nf4_dir=str(cdir_nf4.relative_to(ROOT)), n_unique_cal_rows=int(n_unique),
               encode_gpu_s=round(enc_time,1), wall_s=round(time.time()-t00,1),
               reload_sample_rows=int(len(sample_ids)), reload_bit_error_max=float(maxdiff),
               reload_check_wall_s=round(time.time()-t_chk,2),
               sample_sqnr_db=round(sqnr,4), sample_rms_pct=round(100*rms,4),
               source_tokenizer_sha256=hashlib.sha256((BASE/'tokenizer.json').read_bytes()).hexdigest() if (BASE/'tokenizer.json').exists() else '',
               sha256_bin=hashlib.sha256(bin_phys.read_bytes()).hexdigest() if False else '')
    with open(RES / 'step1_engram118.jsonl', 'w') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=1, sort_keys=True), flush=True)
if __name__ == '__main__': main()
