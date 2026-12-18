"""exp119 full Mia-11 streaming evaluator for surgical v119 packed checkpoint.

Reuses the verified exp118 layermajor evaluator (eval_packed118.py) but rebinds the
checkpoint directory to v119 and applies an optional zero-payload-byte Delta-scale sidecar
(delta_scale_sidecar.json) in exact packed decode order before building layers."""
from __future__ import annotations
import sys, os, json, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
import torch
import packed118
import qwen4_packed118

V119 = ROOT / 'exp_opt/exp_opt119/work/welq_qwen4_35b_12gb_v119'


def apply_sidecar_to_layer_data(ld, spec, layer_idx):
    if not spec:
        return ld
    dense = spec.get('dense', {}).get(str(layer_idx), {})
    for rel, alpha in dense.items():
        e = ld['tensors'].get(rel)
        if e is not None and e['kind'] == 'welq':
            e['Delta'] = (e['Delta'].float() * float(alpha)).contiguous()
    ex = spec.get('experts', {}).get(str(layer_idx), {})
    for direction in ('gateup', 'down'):
        alphas = ex.get(direction)
        if alphas is None:
            continue
        arr = [float(x) for x in alphas]
        assert len(arr) == 256
        for rate, grp in ld['experts'][direction].items():
            ids = grp['expert_ids']
            fac = torch.tensor([arr[i] for i in ids], dtype=torch.float32)
            grp['Delta'] = (grp['Delta'].float() * fac).contiguous()
    return ld


def make_decoder(ckpt_dir):
    sidecar_path = Path(ckpt_dir) / 'delta_scale_sidecar.json'
    spec = json.load(open(sidecar_path)) if sidecar_path.exists() else None
    orig = qwen4_packed118.decode_layer_state

    def decode_layer_state(layer_data, device='cuda:0', verbose=False):
        L = int(layer_data['layer'])
        ld = apply_sidecar_to_layer_data(layer_data, spec, L)
        return orig(ld, device=device, verbose=verbose)

    return decode_layer_state, spec is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['teacher_cache', 'welq'], required=True)
    ap.add_argument('--split', choices=['smoke', 'full'], default='full')
    ap.add_argument('--model-label', default='welq_v119')
    ap.add_argument('--manifest', default=str(ROOT / 'welq/eval/MANIFEST.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-padded', type=int, default=16000)
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--save-hidden', action='store_true')
    ap.add_argument('--ckpt', default=str(V119))
    args = ap.parse_args()
    ckpt = Path(args.ckpt)
    assert (ckpt / 'layer_00.pt').exists(), ckpt
    packed118.CKPT = ckpt
    import eval_packed118 as E
    E.CKPT = ckpt
    dec, has_side = make_decoder(ckpt)
    qwen4_packed118.decode_layer_state = dec
    if args.task == 'welq':
        print('eval_packed119 ckpt', ckpt, 'sidecar', has_side, flush=True)
    # forward only flags understood by eval_packed118.main()
    argv = sys.argv[:]
    out = []
    i = 1
    while i < len(argv):
        if argv[i] == '--ckpt':
            i += 2; continue
        out.append(argv[i]); i += 1
    sys.argv = [argv[0]] + out
    E.main()


if __name__ == '__main__':
    main()
