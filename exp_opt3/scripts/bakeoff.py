"""Fast, pure-PyTorch screening bake-off. No CUDA kernels, no conversion."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "exp_opt2"))

from methods import harness as H, compand, polar, leech  # noqa: E402

METHODS = [("QTIP (stock EXL3)", H.stock_exl3),
           ("NoHadamard+asinh", compand.run),
           ("64D polar/butterfly", polar.run),
           ("24D Leech/Golay", leech.run)]


def fmt(row):
    b = row["budget"]
    return (f"{row['h_sqnr_db']:8.3f}  {row['kl_proxy']:9.6f}  "
            f"{b['effective_bpw']:7.4f}  {row['seconds']:7.2f}s")


def main():
    results = {}
    for tag in H.LAYERS:
        print(f"\n=== {tag} ===", flush=True)
        case = H.load_case(tag)
        results[tag] = {}
        for name, fn in METHODS:
            t0 = time.time()
            try:
                row = fn(case)
            except Exception as ex:
                print(f"{name:22s} FAILED: {type(ex).__name__}: {ex}", flush=True)
                raise
            results[tag][name] = row
            print(f"{name:22s} {fmt(row)}  (wall {time.time()-t0:.1f}s)", flush=True)
            H.save_json(f"results/{tag}_{name.split()[0].lower()}.json", row)
    H.save_json("results/bakeoff.json", results)

    q0, q1 = results["L0"]["QTIP (stock EXL3)"], results["L10"]["QTIP (stock EXL3)"]
    print("\n=== matched comparison ===")
    print(f"{'method':22s} {'eff bpw':>8s} {'L0 dB':>8s} {'L0 KL':>10s} "
          f"{'L10 dB':>8s} {'L10 KL':>10s} {'speedup L0/L10':>16s}")
    for name, _ in METHODS:
        r0, r1 = results["L0"][name], results["L10"][name]
        sp0, sp1 = q0["seconds"] / r0["seconds"], q1["seconds"] / r1["seconds"]
        print(f"{name:22s} {r0['budget']['effective_bpw']:8.4f} "
              f"{r0['h_sqnr_db']:8.3f} {r0['kl_proxy']:10.6f} "
              f"{r1['h_sqnr_db']:8.3f} {r1['kl_proxy']:10.6f} "
              f"{sp0:7.2f}x/{sp1:7.2f}x")


if __name__ == "__main__":
    main()
