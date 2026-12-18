"""exp117 Fix1: H-weighted quality comparison of the two spine recipes on cal512 dense Hessians."""
from __future__ import annotations
import sys, json, math, argparse, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from welq.quant.calib import load_dense
from welq.quant.spine import SPINE_DENSE_MAP
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'; HESS = WORK / 'cal512_hess'
SRC = Path('/tmp/opencode/lock_runtime_spine_src')  # unused placeholder
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spine-root', default=str(WORK / 'spine117'))
    ap.add_argument('--hybrid-dir', default=str(WORK / 'v2_unif20'))
    ap.add_argument('--col256-dir', default=str(WORK / 'v2_optmix'))
    ap.add_argument('--variants', default='hybrid_match,col256_4bpw')
    ap.add_argument('--out', default=str(RES / 'fix1_spine117.jsonl'))
    args = ap.parse_args()
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    recs = []
    for variant in [v.strip() for v in args.variants.split(',') if v.strip()]:
        t0 = time.time()
        fam = {}
        tot_sig = tot_err = tot_wsig = tot_werr = 0.0
        n_mat = 0
        spine_dir = Path(args.hybrid_dir if variant == 'hybrid_match' else args.col256_dir)
        for li in range(4):
            sd = load_file(str(spine_dir / f'layer{li}.safetensors'))
            dense = load_dense(HESS, li)
            prefix = f'model.language_model.layers.{li}'
            for rel, Wq in sd.items():
                if rel not in SPINE_DENSE_MAP: continue
                family, hkey = SPINE_DENSE_MAP[rel]
                k = f'{prefix}.{rel}'
                with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
                    W = fh.get_tensor(k).to(torch.float32)
                Wq = Wq.to(torch.float32)
                H = dense['hessians'][hkey].float()
                d = Wq - W
                sig = float(((W @ H) * W).sum())
                err = float(((d @ H) * d).sum())
                wsig = float(W.square().sum()); werr = float(d.square().sum())
                sqnr = 10 * math.log10(sig / max(err, 1e-30)) if err > 0 else 99.0
                wsqnr = 10 * math.log10(wsig / max(werr, 1e-30)) if werr > 0 else 99.0
                fr = fam.setdefault(family, dict(n=0, sig=0.0, err=0.0, wsig=0.0, werr=0.0))
                fr['n'] += 1; fr['sig'] += sig; fr['err'] += err; fr['wsig'] += wsig; fr['werr'] += werr
                tot_sig += sig; tot_err += err; tot_wsig += wsig; tot_werr += werr; n_mat += 1
                recs.append(dict(kind='fix1_spine_matrix', variant=variant, layer=li, key=rel, family=family,
                                 h_weighted_sqnr_db=round(sqnr, 4), h_weighted_rms_pct=round(100 * math.sqrt(err / max(sig, 1e-30)), 4),
                                 weight_sqnr_db=round(wsqnr, 4), weight_rms_pct=round(100 * math.sqrt(werr / max(wsig, 1e-30)), 4)))
                del W, Wq, H, d
            del sd, dense
        for family, fr in sorted(fam.items()):
            recs.append(dict(kind='fix1_spine_family', variant=variant, family=family, n_matrices=fr['n'],
                             h_weighted_sqnr_db=round(10 * math.log10(fr['sig'] / max(fr['err'], 1e-30)), 4),
                             h_weighted_rms_pct=round(100 * math.sqrt(fr['err'] / max(fr['sig'], 1e-30)), 4),
                             weight_sqnr_db=round(10 * math.log10(fr['wsig'] / max(fr['werr'], 1e-30)), 4),
                             weight_rms_pct=round(100 * math.sqrt(fr['werr'] / max(fr['wsig'], 1e-30)), 4)))
        recs.append(dict(kind='fix1_spine_total', variant=variant, n_matrices=n_mat,
                         h_weighted_sqnr_db=round(10 * math.log10(tot_sig / max(tot_err, 1e-30)), 4),
                         h_weighted_rms_pct=round(100 * math.sqrt(tot_err / max(tot_sig, 1e-30)), 4),
                         weight_sqnr_db=round(10 * math.log10(tot_wsig / max(tot_werr, 1e-30)), 4),
                         weight_rms_pct=round(100 * math.sqrt(tot_werr / max(tot_wsig, 1e-30)), 4),
                         wall_s=round(time.time() - t0, 2)))
        print(recs[-1], flush=True)
    with open(args.out, 'w') as f:
        for r in recs: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('FIX1 SPINE DONE', len(recs))

if __name__ == '__main__': main()
