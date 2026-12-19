"""exp132 Step 2: extract Qwen 4 exact visual.* encoder weights from the local HF
snapshot into one shared BF16 artifact `exp_opt132/work/vision_welq.pt` (<= 0.85 GiB).
No backbone weights are touched; keys are stored without the `model.visual.` prefix."""
from __future__ import annotations
import json, glob, time, argparse
from pathlib import Path
import torch
from safetensors import safe_open

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
OUT = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
RES = ROOT / 'exp_opt/exp_opt132/results'
BUDGET = int(0.85 * 2**30)


def find_snapshot():
    pats = list((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').glob('*'))
    assert pats, 'local Qwen4 HF snapshot not found'
    return sorted(pats)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    snap = find_snapshot()
    cfg = json.load(open(snap / 'config.json'))
    idx = json.load(open(snap / 'model.safetensors.index.json'))['weight_map']
    vis_keys = sorted(k for k in idx if k.startswith('model.visual.'))
    assert len(vis_keys) == 333, len(vis_keys)
    by_shard = {}
    for k in vis_keys:
        by_shard.setdefault(idx[k], []).append(k)
    state = {}
    t0 = time.time()
    for sh, keys in sorted(by_shard.items()):
        with safe_open(str(snap / sh), framework='pt', device='cpu') as f:
            for k in keys:
                state[k[len('model.visual.'):]] = f.get_tensor(k).contiguous()
    n_params = 0; n_bytes = 0
    for k, v in state.items():
        assert v.dtype == torch.bfloat16, (k, v.dtype)
        n_params += v.numel(); n_bytes += v.numel() * 2
    assert n_bytes == 893142496, n_bytes
    obj = dict(format='welq_qwen4_vision_v1', source_visual_keys=len(vis_keys),
               bytes=n_bytes, params=n_params,
               config=cfg['vision_config'], state_dict=state)
    torch.save(obj, out)
    fsize = out.stat().st_size
    print('saved', out, 'bytes', fsize, 'GiB', round(fsize / 2**30, 6),
          'params', n_params, 'load_s', round(time.time() - t0, 2), flush=True)
    assert fsize <= BUDGET, (fsize, BUDGET)
    RES.mkdir(parents=True, exist_ok=True)
    rec = dict(kind='vision_build132', path=str(out.relative_to(ROOT)),
               file_bytes=int(fsize), file_gib=round(fsize / 2**30, 6),
               budget_bytes=BUDGET, budget_gib=0.85, raw_visual_bytes=int(n_bytes),
               n_tensors=len(state), n_params=int(n_params), dtype='bfloat16',
               shared_across=['v127', 'v128'], zero_backbone_changes=True,
               pass_size=bool(fsize <= BUDGET))
    with open(RES / 'vision_build132.jsonl', 'w') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, sort_keys=True))


if __name__ == '__main__':
    main()
