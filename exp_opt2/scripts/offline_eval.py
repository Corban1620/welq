"""Conversion-free quality screen on real Qwen3-8B weights and captured activations.

Uses the Hessians/activations already written by the running stock conversion
(exp_opt1 work dir) so no second conversion and no GPU work is started.

Example:

  python scripts/offline_eval.py \
      --ckpt ../exp_opt1/work/baseline/bpw_2.0/ckpt/state.safetensors \
      --model-dir ../exp_opt1/models/Qwen3-8B-BF16 \
      --key model.layers.0.self_attn.q_proj.weight \
      --activation-index 1 --rows 512 \
      --sensitivity work/sensitivity.pt \
      --out results/offline_q_proj.json
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import quantize as Q  # noqa: E402


def load_weight(model_dir: Path, key: str) -> torch.Tensor:
    for p in sorted(model_dir.glob("model-*.safetensors")):
        with safe_open(str(p), framework="pt") as f:
            if key in f.keys():
                return f.get_tensor(key).float()
    raise KeyError(key)


def load_activation(ckpt: Path, index: int) -> torch.Tensor:
    with safe_open(str(ckpt), framework="pt") as f:
        return f.get_tensor(f"tensor.{index}").float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--key", default="model.layers.0.self_attn.q_proj.weight")
    ap.add_argument("--activation-index", type=int, default=1)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--sensitivity", default="")
    ap.add_argument("--out", default="results/offline_eval.json")
    ap.add_argument("--codes", default="scalar2,e8p,e8p_nofb,e8p_global")
    args = ap.parse_args()

    X = load_activation(Path(args.ckpt), args.activation_index)[0, :args.rows]
    W = load_weight(Path(args.model_dir), args.key)
    k, n = W.shape
    assert X.shape[1] == k, f"activation {X.shape} does not match weight {W.shape}"
    t0 = time.time()
    H = (X.T @ X) / X.shape[0]
    H = (H + H.T) / 2
    print(f"H({k}) from {X.shape[0]} rows in {time.time()-t0:.1f}s", flush=True)

    sens = None
    if args.sensitivity and Path(args.sensitivity).exists():
        d = torch.load(args.sensitivity, map_location="cpu", weights_only=False)
        sens = d["per_key"].get(args.key.replace(".weight", ""))
        if sens is not None:
            print(f"sensitivity loaded, range [{sens.min():.3f}, {sens.max():.3f}]", flush=True)

    configs = {
        "scalar2": dict(code="scalar2", use_feedback=True),
        "e8p": dict(code="e8p", use_feedback=True),
        "e8p_nofb": dict(code="e8p", use_feedback=False),
        "e8p_global": dict(code="e8p", use_feedback=True),
        "e8p_refit": dict(code="e8p", use_feedback=True, refit=True),
        "e8p_global_refit": dict(code="e8p", use_feedback=True, refit=True),
        "e8p_noscales": dict(code="e8p", use_feedback=True, use_scales=False),
    }
    out = {"key": args.key, "shape": list(W.shape), "cal_rows": args.rows,
           "activation_index": args.activation_index, "commit": "ba4019097d2b117145d1830500af6686980c48e5"}
    for name in args.codes.split(","):
        cfg = configs[name]
        if name == "e8p_global" and sens is None:
            print("skip e8p_global (no sensitivity file)", flush=True)
            continue
        t0 = time.time()
        sens_here = sens if name in ("e8p_global", "e8p_global_refit") else None
        r = Q.quantize_weight(W, H, sensitivity=sens_here, **cfg)
        gc.collect()
        tp_val = (Q.weighted_proxy(r["W_q"] - W, W, H, sens)
                  if sens is not None else None)
        out[name] = {
            "sqnr_db": round(r["sqnr"], 4),
            "proxy": round(r["proxy"], 6),
            "target_proxy": None if tp_val is None else round(tp_val, 6),
            "mse": round(r["mse"], 6),
            "seconds": round(time.time() - t0, 2),
        }
        tp = tp_val
        print(f"{name:14s} SQNR {r['sqnr']:7.3f} dB  H-proxy {r['proxy']:.5f}  "
              f"KL-proxy {tp}  {time.time()-t0:.1f}s", flush=True)
        del r
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
