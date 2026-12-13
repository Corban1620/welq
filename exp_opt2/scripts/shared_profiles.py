"""Measure cross-layer redundancy and shrinkage on captured activations.

No conversion, no GPU: reads the activation tensors already captured by the
stock conversion and compares per-channel scale estimates from few rows with
and without a prior pooled over the other layers.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import shared  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--max-layers", type=int, default=36)
    ap.add_argument("--few-rows", type=int, default=64)
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--out", default="results/shared_profiles.json")
    args = ap.parse_args()

    prof_few, prof_all = [], []
    with safe_open(args.ckpt, framework="pt") as f:
        for i in range(250):
            if len(prof_all) >= args.max_layers:
                break
            key = f"tensor.{i}"
            if key not in f.keys():
                continue
            x = f.get_tensor(key).float()
            if x.shape[-1] != args.width:
                continue
            x = x[0]
            prof_all.append(x.square().mean(0).sqrt())
            prof_few.append(x[:args.few_rows].square().mean(0).sqrt())
    if len(prof_all) < 2:
        raise RuntimeError("need at least two matching activation tensors")
    few = torch.stack(prof_few)            # (L, C), few-row estimates
    full = torch.stack(prof_all)           # (L, C), full-row "truth"
    corr = shared.profile_correlation(full)
    print(f"layers={len(full)} width={args.width} mean cross-layer corr={corr:.4f}")

    # Leave-one-out pooled prior built from the OTHER layers' few-row estimates.
    shrunk = torch.empty_like(few)
    for i in range(len(few)):
        other = torch.cat([few[:i], few[i + 1:]], 0)
        prior = other.median(0).values
        prior = prior / prior.mean()
        row = few[i] / few[i].mean()
        shrunk[i] = (1 - args.strength) * row + args.strength * prior

    def rel_err(est):
        e = est / est.mean(1, keepdim=True)
        t = full / full.mean(1, keepdim=True)
        return float(((e - t).square().mean() / t.square().mean()).sqrt())

    out = {
        "layers": len(full), "width": args.width,
        "few_rows": args.few_rows, "strength": args.strength,
        "cross_layer_correlation": round(corr, 4),
        "plain_rel_rmse": round(rel_err(few), 6),
        "shrunk_rel_rmse": round(rel_err(shrunk), 6),
    }
    out["gain_pct"] = round(100 * (1 - out["shrunk_rel_rmse"] / out["plain_rel_rmse"]), 2)
    print(json.dumps(out, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
