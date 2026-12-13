"""Build the model-wide KL sensitivity table from cached teacher logits.

Usage (no GPU needed, no conversion):

  python scripts/make_sensitivity.py \
      --teacher-dir ../exp_opt1/work/eval/2.0 \
      --model-dir  ../exp_opt1/models/Qwen3-8B-BF16 \
      --out work/sensitivity.pt --rank 16 --max-windows 20

The output is a dict {s_res: tensor(4096), per_key: {...}} consumed by
``cslq.integrate.install`` during a later conversion.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import global_target as gt  # noqa: E402


def find_tensor(model_dir: Path, key: str):
    for p in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(p), framework="pt") as f:
            if key in f.keys():
                return f.get_tensor(key)
    raise KeyError(key)


def n_layers(model_dir: Path) -> int:
    cfg = json.loads((model_dir / "config.json").read_text())
    return int(cfg.get("num_hidden_layers", 36))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default="work/sensitivity.pt")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-windows", type=int, default=20)
    ap.add_argument("--with-mlp", action="store_true",
                    help="also register down_proj weights for gate/up sensitivity")
    args = ap.parse_args()

    head = find_tensor(Path(args.model_dir), "lm_head.weight").float()
    target = gt.GlobalTarget.from_teacher(
        args.teacher_dir, head, rank=args.rank, seed=args.seed,
        max_windows=args.max_windows)
    if args.with_mlp:
        for li in range(n_layers(Path(args.model_dir))):
            key = f"model.layers.{li}.mlp.down_proj.weight"
            target.register_down(key, find_tensor(Path(args.model_dir), key))

    keys = {}
    for li in range(n_layers(Path(args.model_dir))):
        for suffix in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                       "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            key = f"model.layers.{li}.{suffix}"
            kind = target.kind(key) if hasattr(target, "kind") else (
                "mlp" if ".mlp.gate" in key or ".mlp.up" in key else "residual")
            keys[key] = target.sensitivity(key, kind=kind)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "s_res": target.s_res,
        "per_key": keys,
        "rank": args.rank,
        "seed": args.seed,
        "source": str(args.teacher_dir),
    }, out)
    print(f"saved {out}: {len(keys)} tensor sensitivities, "
          f"s_res range [{target.s_res.min():.4f}, {target.s_res.max():.4f}]")


if __name__ == "__main__":
    main()
