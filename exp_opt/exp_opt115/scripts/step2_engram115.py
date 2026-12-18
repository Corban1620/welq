"""WELQ exact per-row INT4 Engram format audit + calibration-row distortion."""
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
EXP = ROOT / 'exp_opt/exp_opt115'; WORK = EXP / 'work'; RES = EXP / 'results'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(RES / 'step2_engram115.jsonl'))
    args = ap.parse_args()
    t0 = time.time()
    rows = 160003584
    dim = 128
    payload_bytes = rows * (dim * 4 // 8)  # packed int4: 64 B/row
    scale_bytes = rows * 2                  # fp16 row scale
    total_bytes = payload_bytes + scale_bytes
    bpw = total_bytes * 8.0 / (rows * dim)
    mia_file = 10560262040
    mia_stored = 10560240920
    assert total_bytes == 10560236544
    assert total_bytes <= mia_stored <= mia_file
    # distortion on the compact calibration rows actually used by layer-1 PLE
    meta = json.load(open(WORK / 'engram_compact115' / 'meta.json'))
    table = np.load(WORK / 'engram_compact115' / 'table.npy')
    n = int(table.shape[0])
    sig = 0.0; err = 0.0; mx = 0.0
    dev = torch.device('cuda:0')
    B = 65536
    for a in range(0, n, B):
        b = min(n, a + B)
        xb = torch.from_numpy(np.ascontiguousarray(table[a:b])).view(torch.bfloat16).to(dev)
        xf = xb.float()
        maxabs = xf.abs().amax(dim=-1, keepdim=True)
        scale = (maxabs / 7.0).to(torch.float16).float()
        q = torch.where(scale > 0, torch.round(xf / scale.clamp_min(1e-30)), torch.zeros_like(xf)).clamp(-7, 7)
        rec = q * scale
        d = rec - xf
        sig += float(xf.square().sum())
        err += float(d.square().sum())
        mx = max(mx, float(d.abs().max()))
    sqnr = 10.0 * np.log10(sig / max(err, 1e-30))
    rms_pct = 100.0 * np.sqrt(err / max(sig, 1e-30))
    rec = dict(kind='engram_welq_int4', format='per-row symmetric INT4 128-dim + fp16 scale',
               rows=rows, dim=dim, payload_bytes=payload_bytes, scale_bytes=scale_bytes,
               stored_bytes=total_bytes, gib=total_bytes / 2**30, bpw=bpw,
               bytes_per_row=66, mia_engram_file_bytes=mia_file, mia_engram_stored_bytes=mia_stored,
               bytes_le_mia_stored=bool(total_bytes <= mia_stored),
               bytes_le_mia_file=bool(total_bytes <= mia_file),
               compact_rows_checked=n, compact_tokens_checked=meta['n_tokens'],
               compact_signal_sum=sig, compact_error_sum=err,
               compact_sqnr_db=round(float(sqnr), 4), compact_rms_pct=round(float(rms_pct), 4),
               compact_max_abs=round(mx, 6), wall_s=round(time.time() - t0, 1))
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=1, sort_keys=True))

if __name__ == '__main__':
    main()
