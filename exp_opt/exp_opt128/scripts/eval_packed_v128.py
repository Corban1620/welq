"""exp128 Step 2: full Mia-11 / smoke eval of packed v128 checkpoint with
TB_circ/v2 layer decoder and WELQ-Engram-v2 compact table (unchanged qwen4_stream)."""
import sys, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for p in [ROOT, ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts', ROOT/'exp_opt/exp_opt115/work/pydeps',
          ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts',
          ROOT/'exp_opt/exp_opt128/scripts']:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import torch
import packed118, qwen4_packed118
import eval_packed118 as E
from decode_v2_128 import decode_layer_state_v2
from common128 import COMPACT_FULL_V2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--engram-dir', default=str(COMPACT_FULL_V2))
    ap.add_argument('--split', default='full'); ap.add_argument('--model-label', default='welq_v128')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    ckpt = Path(args.ckpt); d = Path(args.engram_dir)
    assert (ckpt / 'layer_00.pt').exists() and (d / 'table.npy').exists()
    packed118.CKPT = ckpt; E.CKPT = ckpt
    E.CE_FULL_NF4 = d; E.CE_FULL_BF16 = d
    E.CE_SMOKE_NF4 = ROOT / 'exp_opt/exp_opt124/work/compact_smoke_v2'
    E.CE_SMOKE_BF16 = ROOT / 'exp_opt/exp_opt124/work/compact_smoke_v2'
    qwen4_packed118.CKPT = ckpt
    qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)
    sys.argv = [sys.argv[0], '--task', 'welq', '--split', args.split,
                '--model-label', args.model_label, '--out', args.out]
    E.main()


if __name__ == '__main__':
    main()
