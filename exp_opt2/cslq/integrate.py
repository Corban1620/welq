"""
Runtime integration with the pinned exllamav3 checkout.

No file in ``vendor/`` is modified.  A wrapper script imports this module
*before* ``exllamav3.conversion.convert_model`` and calls ``install(...)``; the
patches swap four module-level functions in the quantizer and one in the
converter.  Everything else (calibration, Hessian capture, LDLQ loop, packing
contract, model format, inference engine) is stock EXL3.

Inference compatibility requires rebuilding the extension with the E8P decode
kernel in ``cslq/kernel/e8p_decode.cuh`` and dispatching on the ``lattice``
marker tensor.  Until that patch is applied, a CSLQ model can be inspected with
``cslq.e8p.decode`` (the correctness oracle) but not generated from.
"""

from __future__ import annotations

import torch

from . import e8p, global_target
from .shared import shrink_profiles

__all__ = ["SharedSensitivity", "SensitivityTable", "install", "apply_rotation_to_linear"]


class SensitivityTable:
    """Adapter for a sensitivity file produced by scripts/make_sensitivity.py."""

    def __init__(self, per_key: dict, fallback: int = 4096):
        self.per_key = per_key
        self.fallback = fallback

    def sensitivity(self, key: str, kind: str = "residual") -> torch.Tensor:
        s = self.per_key.get(key)
        if s is None:
            s = torch.ones(self.fallback, dtype=torch.float32)
        return s


class SharedSensitivity:
    """Cross-layer shrinkage of globally-targeted channel sensitivities.

    Layers with the same output width share a prior.  The first few layers are
    noisier; shrinking toward the running median keeps the estimate stable
    without adding any per-layer calibration passes.
    """

    def __init__(self, target: global_target.GlobalTarget, strength: float = 0.35):
        self.target = target
        self.strength = strength
        self._seen: dict[int, list[torch.Tensor]] = {}
        self._cache: dict[str, torch.Tensor] = {}

    def kind(self, key: str) -> str:
        k = key.lower()
        if ".mlp.gate" in k or ".mlp.up" in k:
            return "mlp"
        return "residual"

    def get(self, key: str) -> torch.Tensor:
        if key in self._cache:
            return self._cache[key]
        s = self.target.sensitivity(key, kind=self.kind(key)).float()
        c = s.numel()
        hist = self._seen.setdefault(c, [])
        if hist:
            pooled = torch.stack(hist)
            shrunk, _ = shrink_profiles(torch.stack([s, pooled[-1]]), self.strength)
            s = shrunk[0]
        hist.append(s.detach().clone())
        s = global_target.normalise(s)
        self._cache[key] = s
        return s


def _lattice_markers(quant_args: dict) -> dict[str, torch.Tensor]:
    """Store the codebook identity next to the trellis (presence-only marker)."""
    marker = int.from_bytes(b"E8P1", "big")
    return {"lattice": torch.tensor(marker, dtype=torch.uint32).view(torch.int)}


def _is_lattice(quant_args: dict) -> bool:
    return bool(quant_args.get("cslq_lattice", True))


def install(global_sensitivity: SharedSensitivity | None = None,
            enabled: bool = True, lattice: bool = True) -> dict:
    """Patch the pinned EXL3 quantizer in place.  Returns a status dict.

    ``lattice=False`` keeps the stock QTIP trellis and only installs the shared
    cross-layer target (ideas 1 + 3).  This is the recommended path after the
    E8P screening loss.
    """
    from exllamav3.modules.quant import exl3_lib
    Q = exl3_lib.quantize
    from exllamav3.conversion import convert_model as CM

    if not enabled:
        return {"enabled": False}

    originals = {
        "codebook_scale": Q.codebook_scale,
        "quantize_tiles": Q.quantize_tiles,
        "pack_trellis": Q.pack_trellis,
        "codebook_markers": Q.codebook_markers,
        "make_quant_args": CM.make_quant_args,
    }

    # 1. Closed-form lattice replaces the Viterbi tile encoder.
    def quantize_tiles(tiles, quant_args_):
        if _is_lattice(quant_args_):
            return e8p.quantize_tiles_e8p(tiles, quant_args_)
        return originals["quantize_tiles"](tiles, quant_args_)

    def pack_trellis(encoded, quant_args_):
        if _is_lattice(quant_args_):
            return e8p.pack_trellis_e8p(encoded, quant_args_)
        return originals["pack_trellis"](encoded, quant_args_)

    def markers(quant_args_):
        if _is_lattice(quant_args_):
            return _lattice_markers(quant_args_)
        return originals["codebook_markers"](quant_args_)

    if lattice:
        Q.codebook_scale = e8p.E8P_RMS
        Q.quantize_tiles = quantize_tiles
        Q.pack_trellis = pack_trellis
        Q.codebook_markers = markers

    # 2. Global KL target: inject per-channel sensitivity into EXL3's existing
    #    out-scale machinery.  No change to regularize() or the LDLQ loop.
    orig_make = originals["make_quant_args"]

    def make_quant_args(args, idx, K, devices, device_ratios=None,
                        out_sensitivity=None, out_hessian_diag=None, key=None):
        qa = orig_make(args, idx, K, devices, device_ratios,
                       out_sensitivity, out_hessian_diag, key)
        qa["cslq_lattice"] = lattice
        if global_sensitivity is not None and key:
            s = global_sensitivity.get(key)
            if s.numel() > 1:
                qa["out_sensitivity"] = s
                qa["out_hessian_diag"] = s
        return qa

    CM.make_quant_args = make_quant_args

    return {
        "enabled": True,
        "lattice": lattice,
        "patched": list(originals) if lattice else ["make_quant_args"],
        "codebook_bytes": e8p.CODEBOOK_BYTES,
        "codebook_rms": e8p.E8P_RMS,
        "global_target": global_sensitivity is not None,
    }


def apply_rotation_to_linear(weight: torch.Tensor, R: torch.Tensor,
                             direction: str) -> torch.Tensor:
    """Fold a shared orthogonal basis into a linear at conversion time.

    direction='in'  -> W' = W R  (activations enter in R^T basis)
    direction='out' -> W' = R^T W (activations leave in R basis)
    Zero online cost when placed as in PLAN.md / exp_opt1's rotation contract.
    """
    return weight @ R if direction == "in" else R.T @ weight
