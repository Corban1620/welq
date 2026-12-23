"""exp147 Step 1: pack DSpine2-b8 BF16 weights to per-channel INT8 zero-pickle safetensors."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C
import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXACT_PREFIXES = ('tail_corrector.',)
EXACT_SUBSTR = ('.clsm_gate.',)
EXACT_KEYS = {
    'bridge.centroids_raw', 'bridge.centroids_unit', 'bridge.cluster_token_ids',
    'bridge.cluster_valid_mask', 'bridge.cluster_is_novel', 'bridge.core_ids',
}
MIN_NUMEL = 20000


def should_quant(key, shape, dtype):
    if not (len(shape) == 2 and shape[1] >= 128 and shape[1] % 128 == 0 and dtype in (torch.bfloat16, torch.float32)):
        return False
    if key.startswith(EXACT_PREFIXES) or any(s in key for s in EXACT_SUBSTR) or key in EXACT_KEYS:
        return False
    return shape[0] * shape[1] >= MIN_NUMEL


def main():
    src = C.DSPINE_BF16 / 'model.safetensors'
    assert src.exists(), src
    cfg_src = json.loads((C.DSPINE_BF16 / 'config.json').read_text())
    tensors = {}; qmeta = {}; exact_keys = []
    qparams = 0; exact_params = 0; qbytes = 0; ebytes = 0
    err_num = 0.0; err_den = 0.0; max_row_rel = 0.0
    t0 = time.time()
    with safe_open(str(src), framework='pt', device='cpu') as f:
        keys = sorted(f.keys())
        for i, k in enumerate(keys):
            t = f.get_tensor(k)
            sh = tuple(t.shape)
            if not should_quant(k, sh, t.dtype):
                tensors['e|' + k] = t.contiguous()
                exact_keys.append(k); exact_params += t.numel(); ebytes += t.numel() * t.element_size()
                continue
            M, N = sh
            NG = N // 128
            w = t.to('cuda:0', dtype=torch.float32).view(M, NG, 128)
            sc = (w.abs().amax(dim=2) / 127.0).clamp_min(1e-12)
            q = torch.clamp(torch.round(w / sc[:, :, None]), -127, 127).to(torch.int8)
            deq = q.float() * sc[:, :, None]
            diff = deq - w
            err_num += float(diff.pow(2).sum().item())
            err_den += float(w.pow(2).sum().item())
            rel = float((diff.pow(2).sum(dim=2).sum(dim=1).sqrt() / (w.pow(2).sum(dim=2).sum(dim=1).sqrt().clamp_min(1e-12))).max().item())
            max_row_rel = max(max_row_rel, rel)
            assert rel <= 0.15, (k, rel)
            q = q.reshape(M, N).contiguous()
            tensors['q|' + k] = q.cpu().contiguous()
            tensors['s|' + k] = sc.cpu().to(torch.float32).contiguous()
            qmeta[k] = dict(shape=list(sh), scale='group128_fp32', dtype='int8', groups=NG)
            qparams += t.numel(); qbytes += t.numel() + 4 * M * NG
            del w, sc, q, deq, diff
            torch.cuda.empty_cache()
    dst = C.DSPINE_INT8 / 'dspine2_int8.safetensors'
    save_file(tensors, str(dst), metadata={'welq_dspine2_int8': json.dumps(
        dict(format='dspine2_per_channel_int8_v147', exact_keys=sorted(exact_keys))) })
    sha = C.sha256_file(dst)
    file_bytes = dst.stat().st_size
    meta = dict(format='dspine2_per_channel_int8_v147', file=dst.name, file_bytes=file_bytes,
                file_sha256=sha, source_sha256=C.sha256_file(src),
                source_bytes=src.stat().st_size, config=cfg_src,
                exact_keys=sorted(exact_keys), quant_keys=sorted(qmeta.keys()),
                quant_meta=qmeta, n_exact=len(exact_keys), n_quant=len(qmeta),
                quant_params=qparams, exact_params=exact_params,
                total_params=qparams + exact_params,
                artifact_gib=round(file_bytes / 2**30, 6), limit_gib=0.65,
                within_limit=bool(file_bytes / 2**30 <= 0.65),
                quant_mse=err_num / max(1, qparams),
                rel_l2=__import__('math').sqrt(err_num / max(1e-30, err_den)),
                max_row_rel=max_row_rel, wall_s=round(time.time() - t0, 2))
    (C.DSPINE_INT8 / 'dspine2_int8_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True))
    rec = dict(kind='step1_pack_int8', file_bytes=file_bytes, meta_bytes=(C.DSPINE_INT8 / 'dspine2_int8_meta.json').stat().st_size,
               artifact_gib=round(file_bytes / 2**30, 6), within_limit=meta['within_limit'],
               n_exact=len(exact_keys), n_quant=len(qmeta), quant_params=qparams,
               exact_params=exact_params, total_params=qparams + exact_params,
               file_sha256=sha, source_sha256=meta['source_sha256'],
               rel_l2=meta['rel_l2'], max_row_rel=max_row_rel, wall_s=meta['wall_s'],
               disk_free_gib=C.disk_free_gib())
    C.append(C.RES / 'step1_pack_int8.jsonl', rec)
    print('PACK INT8 DONE', rec, flush=True)


if __name__ == '__main__':
    import math
    main()
