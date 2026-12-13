"""Stock EXL3 (QTIP trellis) baseline on the exact CSLQ screening matrices.

Calls the pinned engine's own ``quantize_exl3`` with a Hessian captured from the
same activations and the same number of rows as ``offline_eval.py``, then scores
the reconstructed weight with the identical H-proxy and KL-proxy functions.
No conversion is started: this quantises one tensor in memory.

Example:

  unset HSA_OVERRIDE_GFX_VERSION
  python scripts/offline_eval_exl3.py \
      --ckpt ../exp_opt1/work/baseline/bpw_2.0/ckpt/state.safetensors \
      --model-dir ../exp_opt1/models/Qwen3-8B-BF16 \
      --key model.layers.0.self_attn.q_proj.weight \
      --activation-index 1 --rows 512 --sensitivity work/sensitivity.pt \
      --out results/offline_exl3_L0.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--key", default="model.layers.0.self_attn.q_proj.weight")
    ap.add_argument("--activation-index", type=int, default=1)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--sensitivity", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", type=float, default=2.0)
    ap.add_argument("--with-global-target", action="store_true",
                    help="inject the same KL sensitivity into EXL3's out-scale hooks")
    ap.add_argument("--out", default="results/offline_exl3.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("stock EXL3 tile encoder needs a GPU")
    device = torch.device("cuda:0")

    with safe_open(args.ckpt, framework="pt") as f:
        X = f.get_tensor(f"tensor.{args.activation_index}")[0, :args.rows].float()
    W = load_weight(Path(args.model_dir), args.key)
    H = (X.T @ X) / X.shape[0]
    H = (H + H.T) / 2
    assert H.shape[0] == W.shape[0]

    sens = None
    if args.sensitivity and Path(args.sensitivity).exists():
        d = torch.load(args.sensitivity, map_location="cpu", weights_only=False)
        sens = d["per_key"].get(args.key.replace(".weight", ""))

    # The capture accumulator stores the SUM of x x^T and the row count;
    # finalize_capture_H divides by count and damps the diagonal itself.
    H_data = {
        "H": (H * args.rows).contiguous().to(device),
        "packed": False,
        "n": W.shape[0],
        "first_key": args.key,
        "count": args.rows,
        "finalized": False,
        "num_total": args.rows * W.shape[0],
        "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
        "device": device,
    }
    K = int(args.bits) if float(args.bits).is_integer() else args.bits
    quant_args = {
        "seed": args.seed,
        "K": K,
        "devices": [0],
        "apply_out_scales": None,
        "mul1": True,          # default EXL3 codebook
        "scaled_hessian": True,
        "key": args.key,
    }
    if args.with_global_target and sens is not None:
        # Same injection route CSLQ uses, so the target is compared on its own.
        quant_args["out_sensitivity"] = sens
        quant_args["out_hessian_diag"] = sens

    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    torch.manual_seed(args.seed)
    t0 = time.time()
    Wq, engine_proxy, tensors = quantize_exl3(
        W.to(device).contiguous(), H_data, quant_args,
        return_weight_q=True, verbose=False)
    secs = time.time() - t0
    Wq = Wq.float().cpu()
    del H_data
    gc.collect()
    torch.cuda.empty_cache()

    E = Wq - W
    num = Q.h_weighted_error(E, H)
    den = Q.h_weighted_error(W, H)
    h_proxy = num / max(den, 1e-12)
    kl_proxy = Q.weighted_proxy(E, W, H, sens) if sens is not None else None
    out = {
        "key": args.key, "shape": list(W.shape), "cal_rows": args.rows,
        "activation_index": args.activation_index, "bits": args.bits,
        "seed": args.seed, "codebook": "mul1 (stock trellis)",
        "global_target": bool(args.with_global_target and sens is not None),
        "commit": "ba4019097d2b117145d1830500af6686980c48e5",
        "engine_proxy": round(float(engine_proxy), 6),
        "h_proxy": round(h_proxy, 6),
        "h_sqnr_db": round(-10 * __import__("math").log10(h_proxy), 4),
        "kl_proxy": None if kl_proxy is None else round(kl_proxy, 6),
        "seconds": round(secs, 2),
        "stored_tensors": sorted(tensors.keys()),
    }
    print(json.dumps(out, indent=2), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
