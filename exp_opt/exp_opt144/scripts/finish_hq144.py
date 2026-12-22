"""Finish hq checkpoint after head OOM: rebuild memory-safe lm_head from saved H_head, then finalize."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import torch
import common144 as C
from welq.quant.config import preset
from welq.quant.quantizer import HFWeightStore, build_lm_head, run_quantize


def main():
    snap = C.find_snap(); hq = C.CKPTS / 'hq'
    hp = hq / '.head_H.pt'; assert hp.exists(), hp
    H_head = torch.load(str(hp), map_location='cpu', weights_only=False)['H_head']
    cfg = preset('hq', model_dir=str(snap), output_dir=str(hq), calibration_dir=str(C.CAL),
                 block_mode='col256', target_bpw=2.25, cold_floor_bpw=2.0,
                 noise_curve={float(k): float(v) for k, v in json.load(open(C.WORK / 'noise_col256.json')).items()})
    store = HFWeightStore(snap)
    t0 = time.time()
    info = build_lm_head(store, hq, cfg, H_head, 'cuda:0')
    store.close(); del H_head
    print('[finish_hq] head built', info['file'], info['meta']['format'], 'bytes', info['meta']['tensor_bytes'], 'wall', round(time.time()-t0,1), flush=True)
    # provisional config marker + finalize via complete-resume path
    prov = dict(kind='welq_qwen3_dense_v2', format_version=2, model_family='qwen3_dense',
                mode='hq', config=json.load(open(snap / 'config.json')), layers=36, stage3=None)
    (hq / 'welq_config.json').write_text(json.dumps(prov, indent=2, sort_keys=True, default=str))
    res = run_quantize(cfg, verbose=True)
    hp.unlink(missing_ok=True)
    print('[finish_hq] FINALIZED', {k: res[k] for k in ('mode','total_layer_matrix_bytes','total_slack_bytes','max_layer_slack_bytes','all_layer_ceilings_ok','all_slack_le_2mb','bit_error_max')}, flush=True)


if __name__ == '__main__':
    main()
