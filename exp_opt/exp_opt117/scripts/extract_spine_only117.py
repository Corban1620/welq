"""exp117 Fix1: extract spine-only override dirs (expert/HC/router keys omitted -> base BF16) from final v2 overrides."""
from __future__ import annotations
import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from safetensors import safe_open
from safetensors.torch import save_file
from welq.quant.spine import SPINE_DENSE_MAP

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hybrid-src', default=str(ROOT / 'exp_opt/exp_opt117/work/v2_unif20'))
    ap.add_argument('--col256-src', default=str(ROOT / 'exp_opt/exp_opt117/work/v2_optmix'))
    ap.add_argument('--hybrid-out', default='/tmp/opencode/spine_only_hybrid')
    ap.add_argument('--col256-out', default='/tmp/opencode/spine_only_col256')
    args = ap.parse_args()
    for label, src, out in [('hybrid_match', args.hybrid_src, args.hybrid_out),
                            ('col256_4bpw', args.col256_src, args.col256_out)]:
        od = Path(out); od.mkdir(parents=True, exist_ok=True)
        for li in range(4):
            with safe_open(str(Path(src) / f'layer{li}.safetensors'), framework='pt', device='cpu') as fh:
                keys = [k for k in fh.keys() if k in SPINE_DENSE_MAP]
                assert keys
                sd = {k: fh.get_tensor(k) for k in keys}
            save_file(sd, str(od / f'layer{li}.safetensors'))
            print(label, 'layer', li, 'keys', len(keys), 'params', sum(v.numel() for v in sd.values()))
        print('wrote', od)
if __name__ == '__main__': main()
