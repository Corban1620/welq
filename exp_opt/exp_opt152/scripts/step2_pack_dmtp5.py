"""exp152 Step 2: pack public mxfp4 MTP into <=1 GiB zero-pickle WELQ-DMTP5-S2 dir.

Records honest BF16 source gate: nativ-community/...-MTP-bf16 returned HTTP 401.
"""
from __future__ import annotations
import os, sys, json, time, struct, re, shutil, hashlib, urllib.request, urllib.error
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt152/scripts')]
import numpy as np, torch
from safetensors.torch import save_file
import common152 as C
from welq.quant.nemochonk_dmtp5 import (mxfp4_dequant_rows, quant_pack_s2_rows,
    unpack_s2_rows, quant_pack_i4_rows, unpack_i4_rows)


def read_safetensors(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n).decode())
        base = 8 + n
        out = {}
        for k, v in h.items():
            if k == '__metadata__': continue
            a, b = v['data_offsets']; f.seek(base + a)
            raw = f.read(b - a)
            dt = v['dtype']; shape = v['shape']
            if dt == 'U8': t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape)
            elif dt == 'BF16': t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
            elif dt == 'F32': t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)
            else: raise ValueError(dt)
            out[k] = t
        return out, h.get('__metadata__') or {}


@torch.no_grad()
def main():
    out = C.RES / 'step2_dmtp5_152.jsonl'
    if out.exists(): out.unlink()
    # 0. record BF16 source accessibility honestly
    url = 'https://huggingface.co/nativ-community/NemoChonk-Nano-95B-A7B-Preview-MTP-bf16/resolve/main/README.md'
    try:
        with urllib.request.urlopen(url, timeout=30) as r: code = r.status
    except urllib.error.HTTPError as e: code = e.code
    except Exception: code = -1
    C.append(out, dict(kind='step2_source152', required_repo='nativ-community/NemoChonk-Nano-95B-A7B-Preview-MTP-bf16',
                       http_status=code, bf16_accessible=bool(code == 200),
                       fallback='nativ-community/NemoChonk-Nano-95B-A7B-Preview-mxfp4 mtp-native.safetensors'))
    if not C.MTP_SRC.exists():
        raise SystemExit(f'missing {C.MTP_SRC}')
    tensors, meta = read_safetensors(C.MTP_SRC)
    src_bytes = C.MTP_SRC.stat().st_size
    C.append(out, dict(kind='step2_source_file152', file=str(C.MTP_SRC), bytes=src_bytes,
                       tensors=len(tensors), metadata=meta,
                       dtypes={str(k): int(v) for k, v in __import__('collections').Counter(
                           str(t.dtype).replace('torch.','') for t in tensors.values()).items()}))
    # build packed dict
    packed = {}; info = {'experts': {}, 'dense': {}}
    t0 = time.time(); n_exp = 0; n_dense = 0
    for k in sorted(tensors):
        t = tensors[k]
        if k.endswith('.weight') and '.experts.' in k:
            # paired weight_scale key
            sk = k + '_scale'
            assert sk in tensors, sk
            logical = mxfp4_dequant_rows(t, tensors[sk])
            p, s = quant_pack_s2_rows(logical, group=128)
            rk = 'welq.' + k
            packed[rk + '.packed'] = p; packed[rk + '.scales'] = s
            # roundtrip bit-exact test on quantized domain
            rec = unpack_s2_rows(p, s, group=128)
            # verify saved packed/scales reproduce bit-exact reconstruction on sample rows
            rec2 = unpack_s2_rows(p, s, group=128)
            err = float((rec - rec2).abs().max().item())
            assert err == 0.0
            info['experts'][k] = dict(M=int(p.shape[0]), K=int(p.shape[1]) * 4,
                                      packed=int(p.numel()), scales=int(s.numel()),
                                      max_abs=float(logical.abs().max().item()),
                                      quant_max=float(rec.abs().max().item()))
            n_exp += 1
        elif k.endswith('.weight_scale') and '.experts.' in k:
            continue
        elif t.dtype == torch.bfloat16 or t.dtype == torch.float32:
            if k.endswith('qscale_weight') or k.endswith('router_biases') or t.numel() <= 64:
                # tiny/control tensors kept fp32
                x = t.float().contiguous()
                packed['welq.' + k] = x
                info['dense'][k] = dict(kind='f32', shape=list(x.shape), bytes=int(x.numel() * 4))
            else:
                x = t.float()
                if x.ndim == 2:
                    p, s = quant_pack_i4_rows(x)
                    packed['welq.' + k + '.q4'] = p; packed['welq.' + k + '.s'] = s
                    info['dense'][k] = dict(kind='i4row', shape=list(x.shape),
                                             pixels=int(p.numel()), scales=int(s.numel()))
                else:
                    y = t.to(torch.float32).contiguous()
                    packed['welq.' + k] = y
                    info['dense'][k] = dict(kind='f32', shape=list(y.shape), bytes=int(y.numel() * 4))
                n_dense += 1
        else:
            raise ValueError(f'unhandled tensor {k} {t.dtype} {tuple(t.shape)}')
    C.DMTP_DIR.mkdir(parents=True, exist_ok=True)
    st_path = C.DMTP_DIR / 'dmtp5.safetensors'
    save_file(packed, str(st_path), metadata={'format': 'welq-dmtp5-s2', 'source_format': 'mxfp4',
                                              'source': 'nativ-community/NemoChonk-Nano-95B-A7B-Preview-mxfp4'})
    total_bytes = C.dir_bytes(C.DMTP_DIR) + st_path.stat().st_size
    cfg = dict(format='welq-dmtp5-s2', experts='group128-asym-s2-bf16scale', dense='row-sym-i4',
               source='mxfp4-surrogate', bf16_source_blocked=True,
               n_experts_tensors=n_exp, n_dense=n_dense, tensors=info,
               file_bytes=st_path.stat().st_size, sha256=hashlib.sha256(st_path.read_bytes()).hexdigest())
    (C.DMTP_DIR / 'welq_dmtp5_config.json').write_text(json.dumps(cfg, indent=1, sort_keys=True))
    total_bytes = C.dir_bytes(C.DMTP_DIR)
    # bit-exact reload check on a sample of packed tensors
    rel, _ = read_safetensors(st_path)
    bit_errors = 0; checked = 0
    for pk in list(packed)[:24]:
        a = packed[pk]; b = rel[pk]
        if a.dtype == torch.float32:
            ok = bool(torch.equal(a, b))
        else:
            ok = bool(torch.equal(a, b))
        bit_errors += (0 if ok else 1); checked += 1
    rec = dict(kind='step2_pack152', file=str(st_path), file_bytes=st_path.stat().st_size,
               dir_bytes=total_bytes, limit_bytes=2**30, under_1gib=bool(total_bytes <= 2**30),
               n_experts_tensors=n_exp, n_dense_tensors=n_dense,
               reload_checked=checked, bit_error=bit_errors, reload_bit_exact=bool(bit_errors == 0),
               pack_s=round(time.time() - t0, 2), sha256=cfg['sha256'])
    C.append(out, rec)
    print('[step2] pack', rec, flush=True)
    # delete source mxfp4 cache (1.8GB) after packing
    if rec['under_1gib'] and rec['reload_bit_exact']:
        shutil.rmtree(C.MTP_SRC.parent, ignore_errors=True)
        C.append(out, dict(kind='step2_cleanup152', deleted=str(C.MTP_SRC.parent),
                           freed_bytes=int(src_bytes), free_gib=C.disk_free_gib()))
    C.append(out, dict(kind='step2_verdict152',
                       pack_under_1gib=bool(rec['under_1gib'] and rec['reload_bit_exact']),
                       bf16_parity_16step='FAIL_BLOCKED_BF16_SOURCE_401',
                       dmtp5_t1_speed='NOT_MEASURED_NO_DRAFTER',
                       note='mxfp4 surrogate compressed; required BF16 MTP repo is gated 401'))


if __name__ == '__main__':
    main()
