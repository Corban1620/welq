"""Repair fractional Col256 packed tensors saved with uint32 dtype in early builds:
cast exact integer values back to uint16 (lossless) so tensor bytes match metadata/ceiling."""
from __future__ import annotations
import os, sys, json, argparse, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import torch
import common144 as C
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, tensor_map, _sha256_file
from welq.quant.config import MATRIX_NAMES


def repair_dir(ckpt: Path, log):
    t0 = time.time(); changed = 0
    for L in range(36):
        p = ckpt / f'layer_{L:02d}.safetensors'
        raw = load_struct_safetensors(p)
        meta = raw['meta']; mm = meta['matrix_meta']
        mod = False
        for name in MATRIX_NAMES:
            mat = raw['matrices'][name]
            pk = mat['packed']
            k2 = int(mm[name].get('k_alt', 0) or 0)
            want = torch.uint16 if (mm[name]['block_mode'] == 'col256' and k2 > 0) or mm[name]['block_mode'] == 'col128' else torch.uint32
            if pk.dtype != want:
                assert pk.dtype == torch.uint32 and want == torch.uint16, (L, name, pk.dtype, want)
                assert int(pk.to(torch.int64).max().item()) <= 65535, (L, name, int(pk.to(torch.int64).max().item()))
                mat['packed'] = pk.to(torch.uint16).contiguous()
                mod = True; changed += 1
        # exact per-matrix stored bytes include fp32 Delta (4 B); idempotent
        for name in MATRIX_NAMES:
            t = raw['matrices'][name]
            actual_m = int(sum(t[kk].numel() * t[kk].element_size() for kk in ('packed', 'su', 'sv', 'Delta')))
            if 'stored_bytes' in mm[name]:
                mm[name]['stored_bytes'] = actual_m
        lmb = int(sum(int(raw['matrices'][n]['packed'].numel() * raw['matrices'][n]['packed'].element_size()) +
                      int(raw['matrices'][n]['su'].numel() * raw['matrices'][n]['su'].element_size()) +
                      int(raw['matrices'][n]['sv'].numel() * raw['matrices'][n]['sv'].element_size()) +
                      int(raw['matrices'][n]['Delta'].numel() * raw['matrices'][n]['Delta'].element_size())
                      for n in MATRIX_NAMES))
        meta['layer_matrix_bytes'] = lmb
        meta['slack_bytes'] = int(meta['matrix_ceiling_bytes']) - lmb
        meta['layer_tensor_bytes'] = lmb + int(meta['norm_bytes'])
        raw['meta'] = meta
        tm = tensor_map(raw)
        tbytes = sum(v.numel() * v.element_size() for v in tm.values())
        assert tbytes == int(meta['layer_tensor_bytes']), (L, tbytes, meta['layer_tensor_bytes'])
        if mod or True:
            tmp = p.parent / f'.layer_{L:02d}.safetensors.tmp'
            save_struct_safetensors(tmp, raw, metadata={'layer': str(L), 'model_family': 'qwen3_dense'})
            os.replace(tmp, p)
        del raw, tm
    # refresh welq_config layer summary, quantize_result totals, SHA256SUMS
    cfg_p = ckpt / 'welq_config.json'
    if cfg_p.exists():
        cfg = json.load(open(cfg_p))
        layers = cfg.get('layers', 36)
        lm = {}
        for L in range(int(layers)):
            raw = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
            m = raw['meta']
            lm[str(L)] = {k: m[k] for k in ('rates','layer_matrix_bytes','slack_bytes','matrix_ceiling_bytes',
                                            'layer_tensor_bytes','layer_tensor_ceiling_bytes','bit_error_max')}
            del raw
        cfg['layer_meta'] = lm
        cfg['total_layer_matrix_bytes'] = int(sum(v['layer_matrix_bytes'] for v in lm.values()))
        cfg['total_layer_tensor_bytes'] = int(sum(v['layer_tensor_bytes'] for v in lm.values()))
        cfg['total_slack_bytes'] = int(cfg['total_layer_ceiling'] - cfg['total_layer_matrix_bytes'])
        cfg['max_layer_slack_bytes'] = int(max(v['slack_bytes'] for v in lm.values()))
        cfg_p.write_text(json.dumps(cfg, indent=2, sort_keys=True, default=str))
    res_p = ckpt / 'quantize_result.json'
    if res_p.exists():
        res = json.load(open(res_p))
        res['total_layer_matrix_bytes'] = int(sum(v['layer_matrix_bytes'] for v in lm.values()))
        res['total_slack_bytes'] = int(res['total_layer_ceiling'] - res['total_layer_matrix_bytes'])
        res['max_layer_slack_bytes'] = int(max(v['slack_bytes'] for v in lm.values()))
        res['config_sha256'] = _sha256_file(cfg_p) if cfg_p.exists() else res.get('config_sha256')
        res_p.write_text(json.dumps(res, indent=2, sort_keys=True, default=str))
    lines = []
    for p in sorted(ckpt.glob('*.safetensors')):
        lines.append(f'{_sha256_file(p)}  {p.name}')
    for name in ('welq_config.json', 'allocation.json'):
        if (ckpt / name).exists():
            lines.append(f'{_sha256_file(ckpt / name)}  {name}')
    (ckpt / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    # verify layer tensor bytes & sizes
    ok = True; sizes = []
    for L in range(36):
        raw = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        tm = tensor_map(raw); tb = sum(v.numel() * v.element_size() for v in tm.values())
        if tb != int(raw['meta']['layer_tensor_bytes']): ok = False
        sizes.append(int((ckpt / f'layer_{L:02d}.safetensors').stat().st_size))
        del raw, tm
    rec = dict(ckpt=str(ckpt), changed_matrices=changed, all_tensor_bytes_match=ok,
               layer0_file_bytes=sizes[0], wall_s=round(time.time() - t0, 1))
    log(rec)
    assert ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', action='append', required=True)
    args = ap.parse_args()
    out = C.RES / 'repair_packed_dtype144.jsonl'
    for c in args.ckpt:
        repair_dir(Path(c), lambda rec: C.append(out, dict(kind='repair144', **rec)))


if __name__ == '__main__':
    main()
