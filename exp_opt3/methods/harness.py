"""Matched screening harness for exp_opt3.

The two matrices, Hessians, metrics and post-quant scale refit are exactly those
used by exp_opt2/scripts/offline_eval_exl3.py. Nothing here starts a conversion
or touches a GPU kernel source.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
EXP2 = str(ROOT.parent / "exp_opt2")
if EXP2 not in sys.path:
    sys.path.insert(0, EXP2)

from cslq import quantize as Q  # noqa: E402

BASE = Path("../exp_opt1")

LAYERS = {
    "L0": dict(key="model.layers.0.self_attn.q_proj.weight", act=1, rows=512),
    "L10": dict(key="model.layers.10.self_attn.q_proj.weight", act=100, rows=256),
}


@dataclass
class Case:
    tag: str
    W: torch.Tensor
    H: torch.Tensor
    sens: torch.Tensor
    key: str

    @property
    def k(self):
        return self.W.shape[0]

    @property
    def n(self):
        return self.W.shape[1]


def load_case(tag: str) -> Case:
    cfg = LAYERS[tag]
    ckpt = BASE / "work/baseline/bpw_2.0/ckpt/state.safetensors"
    if not (BASE / "work/sensitivity.pt").exists():
        # fall back to the exp_opt2 copy
        sens_path = EXP2 + "/work/sensitivity.pt"
    else:
        sens_path = str(BASE / "work/sensitivity.pt")
    with safe_open(str(ckpt), framework="pt") as f:
        X = f.get_tensor(f"tensor.{cfg['act']}")[0, :cfg["rows"]].float()
    model = BASE / "models/Qwen3-8B-BF16"
    W = None
    for p in sorted(model.glob("model-*.safetensors")):
        with safe_open(str(p), framework="pt") as f:
            if cfg["key"] in f.keys():
                W = f.get_tensor(cfg["key"]).float()
                break
    if W is None:
        raise KeyError(cfg["key"])
    H = (X.T @ X) / X.shape[0]
    H = (H + H.T) / 2
    d = torch.load(sens_path, map_location="cpu", weights_only=False)
    sens = d["per_key"][cfg["key"].replace(".weight", "")]
    return Case(tag, W, H, sens, cfg["key"])


def score(case: Case, Wq: torch.Tensor) -> dict:
    """Identical metrics to exp_opt2/scripts/offline_eval_exl3.py."""
    E = Wq - case.W
    num = Q.h_weighted_error(E, case.H)
    den = Q.h_weighted_error(case.W, case.H)
    hp = num / max(den, 1e-12)
    kl = Q.weighted_proxy(E, case.W, case.H, case.sens)
    return {"h_sqnr_db": -10 * math.log10(max(hp, 1e-30)), "kl_proxy": kl,
            "h_proxy": hp}


def refit(case: Case, Wq: torch.Tensor, su: torch.Tensor, sv: torch.Tensor,
          damping: float = 0.025) -> tuple:
    """The same free fp16-scale refit EXL3 applies after quantization."""
    H_damped = case.H + torch.eye(case.k) * damping * case.H.diag().mean()
    return Q.refit_scales(case.W, Wq, H_damped, su, sv, damping=damping)


def damped_hessian(H: torch.Tensor, damping: float = 0.025) -> torch.Tensor:
    return H + torch.eye(H.shape[0]) * damping * H.diag().mean()


def block_ldl(H: torch.Tensor, b: int) -> torch.Tensor:
    return Q.block_ldl(H, b)


@dataclass
class Budget:
    numel: int
    index_bits: int = 0
    scale_bits: int = 0
    meta_bits: int = 0

    @property
    def total_bpw(self) -> float:
        return (self.index_bits + self.scale_bits + self.meta_bits) / self.numel

    def as_dict(self):
        return {"index_bpw": round(self.index_bits / self.numel, 6),
                "scale_bpw": round(self.scale_bits / self.numel, 6),
                "meta_bpw": round(self.meta_bits / self.numel, 6),
                "effective_bpw": round(self.total_bpw, 6)}


def per_channel_fp16(k: int, n: int) -> int:
    return 16 * (k + n)


def stock_exl3(case: Case) -> dict:
    """Stock pinned EXL3 mul1 trellis + LDLQ + refit, timed exactly as in exp_opt2."""
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    device = torch.device("cuda:0")
    H_data = {
        "H": (case.H * case.W.shape[0]).contiguous().to(device),
        "packed": False, "n": case.k, "first_key": case.key, "count": case.W.shape[0],
        "finalized": False, "num_total": case.W.numel(),
        "inf_nan": torch.zeros(2, dtype=torch.long, device=device), "device": device,
    }
    qa = {"seed": 0, "K": 2, "devices": [0], "apply_out_scales": None,
          "mul1": True, "scaled_hessian": True, "key": case.key}
    torch.manual_seed(0)
    t0 = time.perf_counter()
    Wq, engine_proxy, tensors = quantize_exl3(case.W.to(device).contiguous(), H_data, qa,
                                              return_weight_q=True, verbose=False)
    secs = time.perf_counter() - t0
    Wq = Wq.float().cpu()
    out = score(case, Wq)
    out["seconds"] = secs
    out["budget"] = Budget(case.W.numel(), index_bits=2 * case.W.numel(),
                           scale_bits=per_channel_fp16(case.k, case.n),
                           meta_bits=32).as_dict()
    del H_data, tensors
    torch.cuda.empty_cache()
    return out


def save_json(path: str, obj: dict):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))
    return p
