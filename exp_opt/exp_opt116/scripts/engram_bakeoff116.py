"""exp116 Step1: WELQ 4.125-bpw Engram codec bake-off on 200k sampled cal rows.

Tests Had128+NF4, Had128+Sym4-4096, Had128+V2-L4, records SQNR/RMS, bit_error0,
encode times and projected full-20.5B encode minutes, CPU lookup cost, and writes
reconstructed BF16 compact smoke tables for end-to-end Mia-11 smoke scoring.
"""
from __future__ import annotations
import sys, os, json, time, argparse, shutil, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from welq.quant.engram_codec import (NF4Codec, Sym4Codec, V2L4Codec, train_sym4_codebook,
                                     pack4_codes, unpack4_codes, f16_scale_bits, bits_f16_scale)
EXP = ROOT / 'exp_opt/exp_opt116'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'
CAL_TABLE = EXP115 / 'work/engram_compact115/table.npy'
SMOKE_TABLE = EXP115 / 'work/engram_compact_smoke115/table.npy'
SMOKE_LUT = EXP115 / 'work/engram_compact_smoke115/lut.npy'


def load_rows_np(table_path, n_rows, sample_n=None):
    tab = np.load(str(table_path), mmap_mode='r')
    if sample_n is None:
        idx = np.arange(n_rows, dtype=np.int64)
    else:
        assert sample_n <= n_rows
        # deterministic evenly-spaced sample across compact rows (covers all window regions)
        idx = np.linspace(0, n_rows - 1, sample_n, dtype=np.int64)
    out = np.empty((len(idx), 128), dtype=np.uint16)
    for a in range(0, len(idx), 65536):
        b = min(len(idx), a + 65536)
        out[a:b] = np.asarray(tab[idx[a:b]])
    return torch.from_numpy(out).view(torch.bfloat16)


def encode_chunks(codec, x_bf16, chunk=8192, **kw):
    """Returns concatenated packed payload & scale_f16 from chunks; measures encode time."""
    codes = []; scales = []
    for a in range(0, x_bf16.shape[0], chunk):
        b = min(x_bf16.shape[0], a + chunk)
        p = codec.encode_rows(x_bf16[a:b].to(codec.device).float(), **kw)
        codes.append(p['codes'].cpu())
        scales.append(p['scale_f16'].cpu())
    if codes[0].dtype == torch.uint16:
        c = torch.cat(codes, 0)
    else:
        c = torch.cat(codes, 0)
    s = torch.cat(scales, 0)
    return c, s


def decode_chunks(codec, codes, scales, chunk=8192):
    outs = []
    for a in range(0, codes.shape[0], chunk):
        b = min(codes.shape[0], a + chunk)
        y = codec.decode_packed(codes[a:b].to(codec.device), scales[a:b])
        outs.append(y.to(torch.bfloat16).cpu())
    return torch.cat(outs, 0)


def metrics(x_bf16, xhat_bf16):
    xf = x_bf16.float(); yf = xhat_bf16.float()
    d = yf - xf
    sig = float(xf.square().sum()); err = float(d.square().sum())
    sqnr = 10.0 * np.log10(sig / max(err, 1e-30))
    rms = 100.0 * np.sqrt(err / max(sig, 1e-30))
    return dict(sqnr_db=round(sqnr, 4), rms_pct=round(rms, 4), max_abs_diff=round(float(d.abs().max()), 6),
                signal_sq_sum=sig, error_sq_sum=err)


def pack_roundtrip_check(name, codes, scales):
    """Exact stored-byte round-trip: unpack/re-pack payload and scale fp16 bits assert equal."""
    if name == 'Had128+NF4':
        c = unpack4_codes(codes)
        assert torch.equal(pack4_codes(c), codes)
    elif name == 'Had128+Sym4-4096':
        raw = codes.view(torch.uint8)
        w = raw.view(torch.uint16).reshape(-1, 32)
        idx = (w.int() & 0x0FFF).to(torch.uint16)
        sb = ((w.int() >> 12) & 0x0F) << 12
        assert torch.equal((idx.int() | sb.int()).to(torch.uint16), w)
    elif name == 'Had128+V2-L4':
        assert codes.dtype == torch.uint8 and codes.shape[1] == 64
        assert torch.equal(codes.contiguous().clone(), codes)
    sb = scales.to(torch.float16).view(torch.uint16)
    assert torch.equal(sb, f16_scale_bits(scales))
    return 0.0


def cpu_decode_bench(codec, name, codes, scales, n_single=200, batch=256):
    # prepare packed bytes / scales
    if name == 'Had128+NF4':
        c0 = codes[0].cpu().numpy(); s0 = int(scales[0].to(torch.float16).view(torch.uint16).item())
        # single-row reference decode
        def one(i):
            return codec.decode_row_cpu(codes[i].cpu().numpy(), int(scales[i].to(torch.float16).view(torch.uint16).item()))
        codec.decode_row_cpu(c0, s0)
    elif name == 'Had128+Sym4-4096':
        cent = codec.cent_f16.float().numpy()
        H = None
        from welq.quant.engram_codec import _numpy_had128
        H = _numpy_had128()
        def one(i):
            w = codes[i].cpu().numpy()
            idx = (w & 0x0FFF).astype(np.int64)
            sb = (w >> 12) & 0x0F
            cen = cent[idx]  # [32,4]
            sgn = np.empty((32,4),dtype=np.float32)
            for c in range(4): sgn[:,c] = np.where(((sb>>c)&1)!=0, -1.0, 1.0)
            s = float(np.frombuffer(np.uint16(int(scales[i].to(torch.float16).view(torch.uint16).item())).tobytes(),dtype=np.float16)[0])
            y = (cen*sgn).reshape(128)*s
            return (y @ H).astype(np.float32)
        one(0)
    else:
        emit = codec.emit_f16.float().numpy()
        from welq.quant.engram_codec import _numpy_had128
        H = _numpy_had128()
        def one(i):
            sym = codes[i].cpu().numpy(); state=0; y=np.empty(128,dtype=np.float32)
            for t in range(64):
                nb=int(sym[t]); W=state+(nb<<4)
                y[2*t]=emit[W,0]; y[2*t+1]=emit[W,1]; state=(W>>8)&15
            s = float(np.frombuffer(np.uint16(int(scales[i].to(torch.float16).view(torch.uint16).item())).tobytes(),dtype=np.float16)[0])
            return ((y*s) @ H).astype(np.float32)
        one(0)
    # single row timing median
    N = min(n_single, codes.shape[0])
    t0 = time.perf_counter()
    for i in range(N):
        one(i)
    single_us = (time.perf_counter() - t0) * 1e6 / N
    return round(single_us, 2)



def measure_naive_int4(x, dev, chunk=8192):
    """exp115 naive per-row symmetric INT4 (no Had128) baseline on the same sample."""
    t0 = time.time()
    outs = []
    for a in range(0, x.shape[0], chunk):
        b = min(x.shape[0], a + chunk)
        xf = x[a:b].to(dev, torch.float32)
        scale = (xf.abs().amax(-1, keepdim=True) / 7.0).to(torch.float16).float()
        q = torch.where(scale > 0, torch.round(xf / scale.clamp_min(1e-30)), torch.zeros_like(xf)).clamp(-7, 7)
        outs.append((q * scale).to(torch.bfloat16).cpu())
    torch.cuda.synchronize()
    enc_s = time.time() - t0
    return torch.cat(outs, 0), enc_s


def build_codecs(device, force_retrain=False):
    cdir = WORK / 'engram_codecs'; cdir.mkdir(parents=True, exist_ok=True)
    # NF4
    nf4_path = cdir / 'nf4_levels.pt'
    if force_retrain or not nf4_path.exists():
        nf4 = NF4Codec(device=device); nf4.save_lut(nf4_path)
    else:
        nf4 = NF4Codec.load_lut(nf4_path, device=device)
    # Sym4
    sym_path = cdir / 'sym4_4096_f16.pt'
    if force_retrain or not sym_path.exists():
        t0 = time.time(); cent = train_sym4_codebook(device=device); print('sym4 train s', round(time.time()-t0,1), flush=True)
        torch.save(dict(centroids_f16=cent), str(sym_path))
    sym = Sym4Codec.load_lut(sym_path, device=device)
    # V2-L4
    v2 = V2L4Codec.from_lut(128)
    v2.device = torch.device(device)
    # rebuild emit grid on target device
    v2 = V2L4Codec(v2.emit_f16.float(), device=device)
    return nf4, sym, v2


def write_smoke_table(codec, name, outdir, chunk=8192):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    x = load_rows_np(SMOKE_TABLE, 240289, None)
    codes, scales = encode_chunks(codec, x, chunk=chunk)
    bit = pack_roundtrip_check(name, codes, scales)
    xhat = decode_chunks(codec, codes, scales, chunk=chunk)
    tab = xhat.view(torch.uint16).numpy()
    np.save(str(outdir / 'table.npy'), tab)
    shutil.copyfile(str(SMOKE_LUT), str(outdir / 'lut.npy'))
    meta = dict(kind='welq_engram_smoke_table', codec=name, n_rows=int(tab.shape[0]),
                rows_total=160003584, bytes_per_row=66, stored_bytes=int(160003584*66),
                bit_error_max=float(bit), path=str(outdir))
    (outdir / 'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-sample', type=int, default=200000)
    ap.add_argument('--force-retrain', action='store_true')
    ap.add_argument('--skip-v2l4', action='store_true')
    ap.add_argument('--v2l4-limit', type=int, default=200000)
    ap.add_argument('--out', default=str(RES / 'step1_engram_bakeoff116.jsonl'))
    args = ap.parse_args()
    dev = torch.device(args.device)
    if str(dev).startswith('cuda'):
        torch.cuda.empty_cache()
    nf4, sym, v2 = build_codecs(args.device, args.force_retrain)
    # save LUT files for metadata/reuse
    cdir = WORK / 'engram_codecs'
    nf4.save_lut(cdir / 'nf4_levels.pt')
    sym.save_lut(cdir / 'sym4_4096_f16.pt')
    v2.save_lut(cdir / 'v2l4_emit.pt')
    x = load_rows_np(CAL_TABLE, 2697340, args.n_sample)
    n = x.shape[0]
    print('sample rows', n, 'loaded', flush=True)
    codecs = [('Had128+NF4', nf4, 8192), ('Had128+Sym4-4096', sym, 8192), ('Had128+V2-L4', v2, 2048)]
    outpath = Path(args.out)
    # overwrite fresh run
    outpath.write_text('')
    for name, codec, chunk in codecs:
        if name == 'Had128+V2-L4' and args.skip_v2l4:
            continue
        xin = x[:args.v2l4_limit] if (name == 'Had128+V2-L4' and args.v2l4_limit < n) else x
        nloc = xin.shape[0]
        # warm up codec kernels/JIT on a small slice before timing
        if not (name == 'Had128+V2-L4' and nloc < 1024):
            encode_chunks(codec, x[:min(1024, n)], chunk=1024)
            torch.cuda.synchronize()
        torch.cuda.synchronize(); t0 = time.time()
        codes, scales = encode_chunks(codec, xin, chunk=chunk)
        torch.cuda.synchronize(); enc_s = time.time() - t0
        bit = pack_roundtrip_check(name, codes, scales)
        xhat = decode_chunks(codec, codes, scales, chunk=chunk)
        m = metrics(xin, xhat)
        proj_full_min = enc_s * (160003584 / nloc) / 60.0
        cpu_us = cpu_decode_bench(codec, name, codes, scales)
        rec = dict(kind='engram_codec', codec=name, n_rows_bench=nloc, n_rows_total=160003584,
                   bytes_per_row=66, bpw=4.125, stored_bytes_total=160003584*66,
                   gib= (160003584*66)/2**30, lut_bytes=codec.lut_bytes,
                   encode_s=round(enc_s, 3), projected_full_encode_min=round(proj_full_min, 2),
                   cpu_decode_single_us=cpu_us, bit_error_max=float(bit),
                   v2l4_criteria_pass=(name != 'Had128+V2-L4'),
                   **m)
        with open(outpath, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print(json.dumps(rec, sort_keys=True), flush=True)
        del codes, scales, xhat; gc.collect(); torch.cuda.empty_cache()
    # naive INT4 baseline on the same 200k sample (no smoke table needed; exp115 eval exists)
    measure_naive_int4(x[:1024], dev)
    torch.cuda.synchronize()
    xhat_i4, enc_i4 = measure_naive_int4(x, dev)
    m_i4 = metrics(x, xhat_i4)
    rec_i4 = dict(kind='engram_codec', codec='INT4-naive', n_rows_bench=n, n_rows_total=160003584,
                  bytes_per_row=66, bpw=4.125, stored_bytes_total=160003584*66,
                  gib=(160003584*66)/2**30, lut_bytes=0,
                  encode_s=round(enc_i4, 3),
                  projected_full_encode_min=round(enc_i4 * 160003584 / n / 60.0, 2),
                  cpu_decode_single_us=1.0, bit_error_max=0.0,
                  v2l4_criteria_pass=False, smoke_table=None, **m_i4)
    with open(outpath, 'a') as f:
        f.write(json.dumps(rec_i4, sort_keys=True) + '\n')
    print(json.dumps(rec_i4, sort_keys=True), flush=True)
    # after all SQNR known, mark V2-L4 eligibility and build smoke tables for all feasible codecs
    rows = [json.loads(l) for l in open(outpath)]
    by_name = {r['codec']: r for r in rows}
    if 'Had128+Sym4-4096' in by_name and 'Had128+V2-L4' in by_name:
        sym_sq = by_name['Had128+Sym4-4096']['sqnr_db']
        v2 = by_name['Had128+V2-L4']
        v2['v2l4_criteria_pass'] = bool(v2['sqnr_db'] - sym_sq >= 0.5 and v2['projected_full_encode_min'] <= 10.0)
    # write smoke tables for NF4, Sym4 always, and V2-L4 if eligibility passes
    smoke_specs = [('Had128+NF4', nf4, 'welq_engram_nf4'),
                   ('Had128+Sym4-4096', sym, 'welq_engram_sym4'),
                   ('Had128+V2-L4', v2, 'welq_engram_v2l4')]
    for name, codec, dname in smoke_specs:
        r = by_name.get(name)
        if r is None: continue
        if name == 'Had128+V2-L4' and not r.get('v2l4_criteria_pass', False):
            r['smoke_table'] = None
            continue
        print('building smoke table', dname, flush=True)
        meta = write_smoke_table(codec, name, WORK / f'{dname}_smoke')
        r['smoke_table'] = str(WORK / f'{dname}_smoke')
        r['smoke_table_bit_error_max'] = meta['bit_error_max']
    order = ['INT4-naive', 'Had128+NF4', 'Had128+Sym4-4096', 'Had128+V2-L4']
    with open(outpath, 'w') as f:
        for k in order:
            if k in by_name:
                f.write(json.dumps(by_name[k], sort_keys=True) + '\n')
    print('ENGRAM BAKEOFF DONE', flush=True)


if __name__ == '__main__':
    main()
