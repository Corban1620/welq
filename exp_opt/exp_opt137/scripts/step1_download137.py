"""exp137 Step 1: DFlash-2 artifact audit (downloaded dari-ai/Qwen4-35B-A3B-DFlash2-Agent)."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt137/scripts')]
from common137 import RES, DF_DIR, append
OUT = RES / 'step1_download137.jsonl'
REPO = 'dari-ai/Qwen4-35B-A3B-DFlash2-Agent'
REV = '3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9'
EXPECT_BYTES = 790326328
EXPECT_PARAMS = 395158784


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256(); n = 0
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b); n += len(b)
    return h.hexdigest(), n


def main():
    if OUT.exists(): OUT.unlink()
    # Download if absent (safe idempotent local_dir snapshot; license Apache-2.0).
    if not (DF_DIR / 'model.safetensors').exists() or not (DF_DIR / 'config.json').exists():
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REV, local_dir=str(DF_DIR),
                          allow_patterns=['config.json', 'model.safetensors', 'README.md', 'LICENSE'])
    from safetensors import safe_open
    cfg = json.loads((DF_DIR / 'config.json').read_text())
    dc = cfg['dflash_config']
    n_params = 0; n_tensors = 0; dtypes = set()
    with safe_open(str(DF_DIR / 'model.safetensors'), framework='pt', device='cpu') as sf:
        for k in sf.keys():
            s = sf.get_slice(k); shape = s.get_shape(); n = 1
            for x in shape: n *= int(x)
            n_params += n; n_tensors += 1; dtypes.add(s.get_dtype())
    sha, nbytes = sha256_file(DF_DIR / 'model.safetensors')
    rows = []
    rows.append(dict(kind='dflash_download137', repo=REPO, revision=REV, license='apache-2.0',
                     path=str(DF_DIR), file='model.safetensors', sha256=sha, bytes=nbytes,
                     n_tensors=n_tensors, n_params=n_params, dtypes=sorted(dtypes),
                     hidden_size=cfg['hidden_size'], layers=cfg['num_hidden_layers'],
                     q_heads=cfg['num_attention_heads'], kv_heads=cfg['num_key_value_heads'],
                     head_dim=cfg['head_dim'], block_size=dc['block_size'],
                     target_layers=dc['target_layer_ids'], sliding_window=cfg['sliding_window'],
                     mask_token_id=dc['mask_token_id'], selector_top_k=dc['selector_top_k'],
                     selector_rank=dc['selector_rank'], conv_kernel_size=dc['conv_kernel_size'],
                     conv_group_size=dc['conv_group_size'],
                     bf16_weight_gib=round(nbytes / 2**30, 4),
                     kv_bytes_per_token=cfg['num_hidden_layers'] * 2 * cfg['num_key_value_heads'] * cfg['head_dim'] * 2,
                     kv_bytes_window=cfg['num_hidden_layers'] * 2 * cfg['num_key_value_heads'] * cfg['head_dim'] * 2 * cfg['sliding_window'],
                     pass_all=bool(nbytes == EXPECT_BYTES and n_params == EXPECT_PARAMS and
                                   cfg['num_hidden_layers'] == 5 and dc['block_size'] == 8 and
                                   dc['target_layer_ids'] == [19, 23, 27, 31, 35] and
                                   cfg['sliding_window'] == 2048)))
    for r in rows: append(OUT, r)
    assert rows[-1]['pass_all'], rows[-1]
    print('STEP1 DOWNLOAD137 DONE', rows[-1]['sha256'][:16], flush=True)


if __name__ == '__main__':
    main()
