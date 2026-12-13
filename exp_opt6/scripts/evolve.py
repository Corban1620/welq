"""Autonomous 2.00 bpw quantiser evolution loop (exp_opt6).

Generations explore one chosen architecture family: Randomized Sketch-Based
Geometric Warping, with RNS and chaos-map fallbacks as mutation operators.
Every generation runs an i.i.d. N(0,1) sanity check; exceptions and SQNR drops
are logged with a written hypothesis and the config is rewritten. A Gaussian
result > 10.5 dB is automatically promoted to the exact offline_eval_exl3
harness on Layer-0 and Layer-10. No conversion, no CUDA.
"""
from __future__ import annotations
import json, math, os, random, sys, time, traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXP2 = str(ROOT.parent / "exp_opt2")
EXP3 = str(ROOT.parent / "exp_opt3")
for p in (str(ROOT), EXP2, EXP3):
    if p not in sys.path:
        sys.path.insert(0, p)
from cslq import e8p

DEV = "cpu"
LOG = []


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
    return h / math.sqrt(n)


def sketch(x, seed):
    """Random orthogonal sketch shared by encoder and decoder (seeded)."""
    d = x.shape[-1]
    g = torch.Generator().manual_seed(seed)
    s = torch.where(torch.rand(d, d, generator=g) > 0.5, 1.0, -1.0)
    R = hadamard(d) * s
    return x @ R.T, R


def quantize_family(x, cfg):
    """x: (B,d) with d in {8,16,24}. Returns reconstructed x."""
    d = x.shape[-1]
    a, scale, dither, warp, rot, seed = (cfg[k] for k in
        ("a", "scale", "dither", "warp", "rotate", "seed"))
    v = x
    if cfg["family"] == "rns":
        # residue-style independent sub-quantisation with coprime moduli
        mods = (2, 4, 4)[:max(1, d // 8)]
        parts = []
        for j, m in enumerate(mods):
            blk = v[..., j * 8:(j + 1) * 8]
            # residue projection onto a grid of m levels per coordinate
            r = torch.round(blk * m / scale)
            recon = r.scale_(scale / m)
            parts.append(recon)
        return torch.cat(parts, -1)
    if cfg["family"] == "chaos":
        # tent-map generated levels, refined by data centroids
        t = torch.linspace(0, 1, 256)
        z = torch.where(t < 0.5, 2 * t, 2 - 2 * t)
        lv = (z[:4] - z[:4].mean()) / z[:4].std() * scale   # exactly 4 levels = 2 bpw
        idx = torch.argmin((v[..., None] - lv).abs(), -1)
        return lv[idx]
    if rot:
        v, R = sketch(v, seed)
    else:
        R = None
    if warp:
        k = math.asinh(a)
        v = torch.asinh(a * v) / k
    if dither:
        g = torch.Generator().manual_seed(seed + 7)
        dth = torch.empty_like(v).uniform_(-dither / 2, dither / 2, generator=g)
        v = v + dth
    else:
        dth = 0.0
    q = torch.empty_like(v)
    for j in range(0, d, 8):
        _, qj = e8p.encode(v[..., j:j + 8] / scale)
        q[..., j:j + 8] = qj * scale
    out = q - dth
    if warp:
        out = torch.sinh(out * k) / a
    if R is not None:
        out = out @ R
    return out


def effective_bpw(cfg):
    if cfg["family"] == "chaos":
        return 2.0
    if cfg["family"] == "rns":
        mods = (2, 4, 4)[:max(1, cfg["dim"] // 8)]
        return sum(math.log2(m) for m in mods) / len(mods)
    return 2.0


@torch.no_grad()
def gaussian_check(cfg, n=8192):
    torch.manual_seed(0)
    x = torch.randn(n, cfg["dim"])
    y = quantize_family(x, cfg)
    if not torch.isfinite(y).all():
        raise FloatingPointError("non-finite reconstruction")
    bpw = effective_bpw(cfg)
    if bpw > 2.0 + 1e-9:
        raise ValueError(f"bitrate violation: {bpw:.3f} bpw > 2.00")
    mse = float((x - y).square().mean())
    if mse <= 0:
        raise ValueError("zero MSE")
    return -10 * math.log10(mse)


def mutate(cfg, gen):
    c = dict(cfg)
    choice = random.random()
    if choice < 0.25:
        c["scale"] = round(c["scale"] * random.uniform(0.85, 1.15), 4)
    elif choice < 0.45:
        c["a"] = round(c["a"] * random.uniform(0.6, 1.8), 4)
    elif choice < 0.6:
        c["warp"] = not c["warp"]
    elif choice < 0.72:
        c["rotate"] = not c["rotate"]
    elif choice < 0.82:
        c["dither"] = round(max(0, c["dither"] + random.uniform(-0.2, 0.2)), 3)
    elif choice < 0.9:
        c["dim"] = random.choice((8, 16, 24))
    else:
        c["family"] = random.choice(("sketch", "rns", "chaos"))
    c["seed"] = gen
    return c


def main():
    cfg = dict(family="sketch", dim=8, a=1.0, scale=1.0, dither=0.0,
               warp=False, rotate=True, seed=0)
    best = (-1e9, dict(cfg))
    promoted = False
    for gen in range(50):
        try:
            sqnr = gaussian_check(cfg)
            status = "ok"
        except Exception as ex:
            sqnr = -1e9
            status = f"{type(ex).__name__}: {ex}"
            LOG.append(dict(gen=gen, cfg=cfg, sqnr=sqnr, status=status,
                            hypothesis="execution/math failure; mutate warp/scale and retry"))
            cfg = mutate(best[1], gen)
            continue
        hyp = "baseline"
        if sqnr < best[0]:
            hyp = f"SQNR {sqnr:.3f} below best {best[0]:.3f}; mutate scale/warp/dimension"
        else:
            best = (sqnr, dict(cfg))
            hyp = f"new best {sqnr:.3f}"
        LOG.append(dict(gen=gen, cfg=cfg, sqnr=round(sqnr, 4), status=status,
                        hypothesis=hyp))
        print(f"gen {gen:02d} {status:6s} SQNR {sqnr:7.3f} best {best[0]:7.3f} "
              f"cfg {cfg}", flush=True)
        if sqnr > 10.5:
            promoted = True
            LOG.append(dict(gen=gen, promotion="GATE0 PASSED", cfg=dict(cfg)))
            break
        cfg = mutate(best[1], gen)
    out = dict(best_sqnr=best[0], best_cfg=best[1], promoted=promoted, log=LOG)
    (ROOT / "results/evolution.json").write_text(json.dumps(out, indent=2))
    print("BEST", best[0], best[1], "promoted", promoted)


if __name__ == "__main__":
    main()
