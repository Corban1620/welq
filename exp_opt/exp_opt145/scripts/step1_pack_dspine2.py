"""exp145 Step 1: pack Tencent/Qwen4-35B-A3B-DSpine2-b8 large linear projections
to 4.0-bpw WELQ Col256 zero-pickle safetensors (<=0.45 GiB), exact BF16/FP32 for
norms / CLSM gates / SDCB codebook & shortlist tables / Causal Tail Corrector.
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
from exp_opt.exp_opt145.scripts.common145 import (RES, WORK, DSPINE_BF16, DSPINE_PACKED, append,
                                                   sha256_file, disk_free_gib)
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from welq.quant.quantizer import quantize_one_matrix, decode_matrix_tensors
from welq.quant.config import preset

EXACT_PREFIXES = ('tail_corrector.',)
EXACT_SUBSTR = ('.clsm_gate.',)
EXACT_KEYS = {
    'bridge.centroids_raw', 'bridge.centroids_unit', 'bridge.cluster_token_ids',
    'bridge.cluster_valid_mask', 'bridge.cluster_is_novel', 'bridge.core_ids',
}
PACK_MIN_NUMEL = 20000
BPW = 4.0


def should_pack(key, shape):
    if key.startswith(EXACT_PREFIXES):
        return False
    if any(s in key for s in EXACT_SUBSTR):
        return False
    if key in EXACT_KEYS:
        return False
    if len(shape) != 2 or shape[0] * shape[1] < PACK_MIN_NUMEL:
        return False
    M, N = shape
    return (M % 256 == 0) and (N % 256 == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    out_dir = DSPINE_PACKED
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / 'dspine2_packed.safetensors'
    meta_path = out_dir / 'dspine2_packed_meta.json'
    progress_path = out_dir / 'pack_progress.json'
    cfg_src = json.loads((DSPINE_BF16 / 'config.json').read_text())
    src = DSPINE_BF16 / 'model.safetensors'
    assert src.exists()
    cfg = preset('fast', n_lut=1024, tb_mode=2, tb_wrap_steps=32, mult=1.08, su_mode='blend05')
    tensors = {}
    pmeta = {}
    exact_keys = []
    total_numel = 0; packed_numel = 0; exact_numel = 0
    t0 = time.time()
    with safe_open(str(src), framework='pt', device='cpu') as f:
        keys = sorted(f.keys())
        for i, k in enumerate(keys):
            t = f.get_tensor(k)
            sh = tuple(t.shape)
            if not should_pack(k, sh):
                tensors['e|' + k] = t.contiguous()
                exact_keys.append(k)
                exact_numel += t.numel()
                continue
            M, N = sh
            total_numel += t.numel()
            W = t.to('cuda:0', dtype=torch.float32)
            H = torch.eye(N, device='cuda:0', dtype=torch.float32)
            ts = time.time()
            pk, deq, meta = quantize_one_matrix(W, H, BPW, 'col256', cfg)
            bit_err = float(meta['bit_error_max'])
            assert bit_err == 0.0, (k, bit_err)
            assert float(meta['rms']) <= 0.36, (k, meta['rms'])
            # roundtrip verify reloaded payload words decode bit-exact vs deq
            W2 = decode_matrix_tensors(pk, meta, 'cuda:0', out_dtype=torch.bfloat16)
            maxd = float((W2.float() - deq.to('cuda:0').float()).abs().max())
            assert maxd == 0.0, (k, maxd)
            del W2, W, H
            tensors['p|' + k + '|payload'] = pk['packed'].contiguous()
            tensors['p|' + k + '|su'] = pk['su'].contiguous()
            tensors['p|' + k + '|sv'] = pk['sv'].contiguous()
            tensors['p|' + k + '|delta'] = pk['Delta'].contiguous()
            m = dict(meta)
            m.update(key=k, shape=list(sh))
            pmeta[k] = m
            packed_numel += t.numel()
            dt = time.time() - ts
            print(f'[pack {i+1}/{len(keys)}] {k} {sh} {dt:.1f}s rms={meta["rms"]:.4f} bit_err={bit_err}', flush=True)
            del pk, deq
            torch.cuda.empty_cache()
            progress_path.write_text(json.dumps(dict(done=i + 1, total=len(keys), key=k,
                                                     wall_s=time.time() - t0)))
    # hash payloads after save
    md = dict(format='welq_dspine2_4bpw_col256_v1', target_bpw=BPW, n_lut=1024,
              tb_mode=2, tb_wrap_steps=32, mult=1.08, su_mode='blend05')
    save_file(tensors, str(dst), metadata={'welq_dspine2_meta': json.dumps(md, sort_keys=True)})
    sha = sha256_file(dst)
    # recompute payload/su/sv/delta hashes directly from tensors
    for k, m in pmeta.items():
        import hashlib
        for part in ('payload', 'su', 'sv', 'delta'):
            h = hashlib.sha256()
            b = tensors['p|' + k + '|' + part].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            h.update(b)
            m[part + '_sha256'] = h.hexdigest()
    file_bytes = dst.stat().st_size
    meta_obj = dict(format='welq_dspine2_4bpw_col256_v1', target_bpw=BPW, source_sha256=sha256_file(src),
                    source_bytes=src.stat().st_size, file='dspine2_packed.safetensors',
                    file_bytes=file_bytes, file_sha256=sha,
                    packed_keys=sorted(pmeta.keys()), exact_keys=sorted(exact_keys),
                    packed_meta=pmeta, n_packed=len(pmeta), n_exact=len(exact_keys),
                    total_numel=total_numel + exact_numel, packed_numel=total_numel,
                    exact_numel=exact_numel, bit_error_max=0.0,
                    packed_bpw=BPW, config=cfg_src, exact_policy=dict(
                        prefixes=list(EXACT_PREFIXES), substr=list(EXACT_SUBSTR),
                        keys=sorted(EXACT_KEYS), min_numel=PACK_MIN_NUMEL,
                        ineligible_shape=True),
                    artifact_bytes=file_bytes,
                    artifact_gib=round(file_bytes / 2**30, 6))
    meta_path.write_text(json.dumps(meta_obj, indent=2, sort_keys=True))
    total_bytes = file_bytes + meta_path.stat().st_size
    rec = dict(kind='step1_pack', artifact_dir=str(out_dir), file_bytes=file_bytes,
               meta_bytes=meta_path.stat().st_size, artifact_bytes=total_bytes,
               artifact_gib=round(total_bytes / 2**30, 6), limit_gib=0.45,
               within_limit=bool(total_bytes / 2**30 <= 0.45),
               file_sha256=sha, source_sha256=meta_obj['source_sha256'],
               n_packed=len(pmeta), n_exact=len(exact_keys), packed_numel=total_numel,
               exact_numel=exact_numel, bit_error_max=0.0, packed_bpw=BPW,
               wall_s=round(time.time() - t0, 1), disk_free_gib=disk_free_gib())
    append(RES / 'step1_pack.jsonl', rec)
    print('PACK DONE', rec, flush=True)


if __name__ == '__main__':
    main()
