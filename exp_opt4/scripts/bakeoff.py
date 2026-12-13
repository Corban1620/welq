"""exp_opt4 matched screening: Leech shape-gain and polar SC-list with
Hadamard incoherence, block-LDLQ and post-quant scale refit. CPU only.
"""
from __future__ import annotations
import math, os, sys, time, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP3 = str(ROOT.parent / "exp_opt3")
EXP2 = str(ROOT.parent / "exp_opt2")
for p in (str(ROOT), EXP3, EXP2):
    if p not in sys.path: sys.path.insert(0, p)

from methods import harness as B3          # exp_opt3 harness (same matrices/metrics)
from cslq import quantize as CQ
from leech.shape_gain import LeechShapeGain
from polar.polar_scl import PolarSCList

HAD = CQ.hadamard(128)


def hadamard_pre(W, H):
    """EXL3-style blockwise Hadamard on both axes of W and conjugate H."""
    su = CQ.block_rms(W, dim=1).clamp_min(1e-8)
    sv = CQ.block_rms(W, dim=0).clamp_min(1e-8).reshape(1, -1)
    x = W / su / sv
    xr = CQ.preapply_had(CQ.preapply_had(x, 0), 1)
    Hr = CQ.preapply_had(CQ.preapply_had(H * su.reshape(-1) * su.reshape(-1)[:, None], 0), 1)
    return xr, Hr, su, sv


def quantize(rows, quant, block):
    """Apply a 24D/64D quantiser to each block of `rows` (k, n)."""
    k, n = rows.shape
    out = torch.empty_like(rows)
    for i in range(0, k, block):
        r = rows[i:i + block]
        if quant == "leech":
            Q = LEECH
            flat = r.T.reshape(-1, 24)          # (n/24, 24) per row-chunk
            idx, _, _ = Q.encode(flat, LEECH_SCALE)
            q = Q.decode(idx).reshape(n, block).T
        else:
            Q = POLAR
            flat = r.T.reshape(-1, 64)
            idx, qf = Q.encode(flat, POLAR_SCALE)
            q = qf.reshape(n, block).T
        out[i:i + block] = q
    return out


LEECH = POLAR = None
LEECH_SCALE, POLAR_SCALE = 1.0, 1.0


def run_method(case, name, block, scale):
    global LEECH, POLAR, LEECH_SCALE, POLAR_SCALE
    t0 = time.perf_counter()
    xr, Hr, su, sv = hadamard_pre(case.W, case.H)
    pad = (-case.k) % block
    if pad:
        xr = torch.nn.functional.pad(xr, (0, 0, 0, pad))
        Hr = torch.nn.functional.pad(Hr, (0, pad, 0, pad))
        Hr[-pad:, -pad:] = torch.eye(pad) * case.H.diag().mean()
        su = torch.nn.functional.pad(su, (0, 0, 0, pad), value=su.mean())
    Hr = Hr + torch.eye(Hr.shape[0]) * 0.025 * Hr.diag().mean()
    L = CQ.block_ldl(Hr, block)
    k, n = xr.shape
    q = torch.zeros_like(xr)
    for i0 in range(k // block - 1, -1, -1):
        rows = xr[i0 * block:(i0 + 1) * block]
        if i0 + 1 < k // block:
            err = xr[(i0 + 1) * block:] - q[(i0 + 1) * block:]
            rows = rows + L[(i0 + 1) * block:, i0 * block:(i0 + 1) * block].T @ err
        q[i0 * block:(i0 + 1) * block] = quantize(rows.contiguous(), name, block)
    if pad:
        q, su = q[:case.k], su[:case.k]
    Wq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
    Wq, su2, sv2 = B3.refit(case, Wq, su, sv)
    secs = time.perf_counter() - t0
    out = B3.score(case, Wq)
    out["seconds"] = secs
    out["bpw"] = 2.007814 if name == "leech" else 2.007814
    return out


def main():
    global LEECH, POLAR, LEECH_SCALE, POLAR_SCALE
    t = time.perf_counter()
    LEECH = LeechShapeGain("cpu")
    POLAR = PolarSCList(L=16)
    print("built tables", round(time.perf_counter() - t, 1), "s", flush=True)
    # tune radial scales on Gaussians
    torch.manual_seed(0)
    g = torch.randn(4000, 24)
    best = (1e9, 1.0)
    for s in (2.0, 2.5, 3.0, 3.5):
        idx, _, _ = LEECH.encode(g, s)
        mse = float((g - LEECH.decode(idx)).square().mean())
        if mse < best[0]: best = (mse, s)
    LEECH_SCALE = best[1]
    g = torch.randn(4000, 64)
    best = (1e9, 1.0)
    for s in (0.8, 0.9, 1.0, 1.1):
        _, y = POLAR.encode(g, s)
        mse = float((g - y).square().mean())
        if mse < best[0]: best = (mse, s)
    POLAR_SCALE = best[1]
    print("scales", LEECH_SCALE, POLAR_SCALE, flush=True)
    results = {}
    for tag in B3.LAYERS:
        case = B3.load_case(tag)
        results[tag] = {}
        for name, blk in (("QTIP", 16), ("leech", 24), ("polar", 64)):
            if name == "QTIP":
                r = B3.stock_exl3(case)
            else:
                r = run_method(case, name, blk, 0)
            results[tag][name] = r
            print(tag, name, "dB", round(r["h_sqnr_db"], 3), "KL", round(r["kl_proxy"], 6),
                  "sec", round(r["seconds"], 2), flush=True)
    B3.save_json("results/bakeoff.json", results)


if __name__ == "__main__":
    main()
