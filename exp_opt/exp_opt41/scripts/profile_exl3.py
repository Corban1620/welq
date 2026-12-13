"""Dequantise stock EXL3 2.0bpw and profile vs exp38 under identical Hessians.

EXL3 weights are reconstructed with the vendor-native LinearEXL3
get_weight_tensor() pathway (pinned commit ba401909).  exp38 weights are read
from work/model_uniform8d.  Hessians are captured exactly as in exp37/38
(fresh BF16 hooks, 512 subsampled rows, calibration tensor.0).
No new quantisation is performed.
"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("EXL3_RDNA_OCC_MAX", "1")
os.environ.setdefault("EXL3_QKV_SLICE", "0")
os.environ.setdefault("EXL3_INT8_GEMV", "0")
os.environ.setdefault("EXL3_INT8_PREFILL", "0")
os.environ.setdefault("EXL3_GRAPHS", "0")

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt1/vendor/exllamav3"),
          str(ROOT.parent / "exp_opt37/scripts"), str(ROOT.parent / "exp_opt35/scripts"),
          str(ROOT.parent / "exp_opt2"), str(ROOT.parent / "exp_opt3")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cslq import quantize as CQ
from sanitize import capture_activations, modules
from exllamav3.modules.quant.exl3 import LinearEXL3

BASE = ROOT.parent / "exp_opt1"
SRC = BASE / "models/Qwen3-8B-BF16"
EXL3 = BASE / "models/exl3/Qwen3-8B_2.0bpw/model.safetensors"
M38 = ROOT.parent / "exp_opt38/work/model_uniform8d"
REC38 = {r["key"]: r for r in json.load(open(ROOT.parent / "exp_opt38/results/summary.json"))["records"]}
DEV = "cuda:0"


@torch.no_grad()
def dequant(f, key):
    lin = LinearEXL3(None, f.get_slice(key + ".suh").get_shape()[0],
                     f.get_slice(key + ".svh").get_shape()[0],
                     suh=f.get_tensor(key + ".suh").to(DEV),
                     svh=f.get_tensor(key + ".svh").to(DEV),
                     trellis=f.get_tensor(key + ".trellis").to(DEV),
                     mul1=f.get_tensor(key + ".mul1").to(DEV), key=key)
    w = lin.get_weight_tensor().float().cpu()
    del lin
    return w


@torch.no_grad()
def metrics(Wt, Wq, H, dev=DEV):
    Wg = Wt.float().to(dev); Qg = Wq.float().to(dev); Hg = H.float().to(dev)
    E = Qg - Wg
    rms = float(E.square().mean().sqrt() / Wg.square().mean().sqrt().clamp_min(1e-12))
    num = CQ.h_weighted_error(E, Hg)
    den = CQ.h_weighted_error(Wg, Hg)
    hp = num / max(den, 1e-12)
    corr = float((Wg * Qg).mean() / (Wg.square().mean().sqrt() * Qg.square().mean().sqrt()))
    rowmax = E.abs().amax(dim=1)
    return dict(raw_rms_rel=round(rms, 6),
                h_sqnr_db=round(-10 * math.log10(max(hp, 1e-30)), 4),
                correlation=round(corr, 6),
                max_abs_delta=float(E.abs().max()),
                worst_row_max_abs=float(rowmax.max()),
                row_max_abs_mean=float(rowmax.mean()),
                weight_rms=float(Wg.square().mean().sqrt()))


def main():
    t0 = time.time()
    print("capturing Hessians...", flush=True)
    cap = capture_activations(DEV)
    print(f"captured {len(cap)} in {time.time()-t0:.1f}s", flush=True)
    mods = modules()
    out_path = ROOT / "results/metrics_comparison.jsonl"
    records = []
    done38, done_src = {}, {}
    with safe_open(str(EXL3), framework="pt") as fx:
        for shard in sorted(SRC.glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt") as fs, \
                 safe_open(str(M38 / shard.name), framework="pt") as f38:
                todo = [(k, kind) for k, kind in mods if (k + ".weight") in fs.keys()]
                for key, kind in todo:
                    Wt = fs.get_tensor(key + ".weight").float().T.contiguous()
                    W38 = f38.get_tensor(key + ".weight").float().T.contiguous()
                    Wex = dequant(fx, key)
                    X = cap[key]
                    H = (X.T @ X) / X.shape[0]
                    H = (H + H.T) / 2
                    m_ex = metrics(Wt, Wex, H)
                    m_38 = metrics(Wt, W38, H)
                    layer = int(key.split(".")[2])
                    rec = dict(key=key, kind=kind, layer=layer, shape_engine=list(Wt.shape),
                               exl3=m_ex, exp38=m_38,
                               exp38_recorded=dict(
                                   raw_rms_rel=REC38[key]["raw_rms_rel"],
                                   h_sqnr_db=REC38[key]["h_sqnr_db"],
                                   kl_proxy=REC38[key]["kl_proxy"]),
                               delta=dict(
                                   sqnr_gain_exl3_db=round(m_ex["h_sqnr_db"] - m_38["h_sqnr_db"], 4),
                                   rms_gap_ex38_minus_exl3=round(m_38["raw_rms_rel"] - m_ex["raw_rms_rel"], 6),
                                   corr_gap=round(m_ex["correlation"] - m_38["correlation"], 6)))
                    records.append(rec)
                    if len(records) % 18 == 0 or len(records) <= 7:
                        print(f"{len(records):3d} {key} exl3 sqnr={m_ex['h_sqnr_db']:.2f} "
                              f"rms={m_ex['raw_rms_rel']:.3f} | exp38 sqnr={m_38['h_sqnr_db']:.2f} "
                              f"rms={m_38['raw_rms_rel']:.3f} | gain={rec['delta']['sqnr_gain_exl3_db']:.2f}dB "
                              f"{time.time()-t0:.1f}s", flush=True)
                    del Wt, W38, Wex, H, X
                    if key in cap:
                        del cap[key]
            torch.cuda.empty_cache()
    with open(out_path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    def agg(sel, which):
        if not sel:
            return {}
        return dict(n=len(sel),
                    rms_mean=round(sum(r[which]["raw_rms_rel"] for r in sel) / len(sel), 6),
                    rms_max=round(max(r[which]["raw_rms_rel"] for r in sel), 6),
                    sqnr_mean=round(sum(r[which]["h_sqnr_db"] for r in sel) / len(sel), 4),
                    sqnr_min=round(min(r[which]["h_sqnr_db"] for r in sel), 4),
                    corr_mean=round(sum(r[which]["correlation"] for r in sel) / len(sel), 6))
    gains = sorted(r["delta"]["sqnr_gain_exl3_db"] for r in records)
    def pct(q):
        return gains[min(len(gains) - 1, max(0, int(q * len(gains))))]
    top15 = sorted(records, key=lambda r: -r["delta"]["sqnr_gain_exl3_db"])[:15]
    summary = dict(
        n=len(records), elapsed_s=round(time.time() - t0, 1),
        exl3=agg(records, "exl3"), exp38=agg(records, "exp38"),
        sqnr_gain_exl3=dict(mean=round(sum(gains) / len(gains), 4),
                            median=round(pct(0.5), 4), p25=round(pct(0.25), 4),
                            p75=round(pct(0.75), 4), min=round(gains[0], 4),
                            max=round(gains[-1], 4),
                            frac_gt_2db=round(sum(g > 2 for g in gains) / len(gains), 4),
                            frac_gt_3db=round(sum(g > 3 for g in gains) / len(gains), 4),
                            frac_gt_5db=round(sum(g > 5 for g in gains) / len(gains), 4)),
        by_kind={k: dict(exl3=agg([r for r in records if r["kind"] == k], "exl3"),
                         exp38=agg([r for r in records if r["kind"] == k], "exp38")) for k in ("attn", "gate_proj", "up_proj", "down_proj")},
        by_layer_band={b: dict(exl3=agg([r for r in records if lo <= r["layer"] <= hi], "exl3"),
                               exp38=agg([r for r in records if lo <= r["layer"] <= hi], "exp38"))
                       for b, (lo, hi) in {"0-8": (0, 8), "9-17": (9, 17), "18-26": (18, 26), "27-35": (27, 35)}.items()},
        outlier_counts=dict(
            exp38_rms_gt_035=int(sum(r["exp38"]["raw_rms_rel"] > 0.35 for r in records)),
            exl3_rms_gt_035=int(sum(r["exl3"]["raw_rms_rel"] > 0.35 for r in records)),
            exp38_sqnr_lt_15=int(sum(r["exp38"]["h_sqnr_db"] < 15 for r in records)),
            exl3_sqnr_lt_15=int(sum(r["exl3"]["h_sqnr_db"] < 15 for r in records))),
        top15_by_sqnr_gain=[dict(key=r["key"], kind=r["kind"], layer=r["layer"],
                                 gain_db=r["delta"]["sqnr_gain_exl3_db"],
                                 exl3=r["exl3"], exp38=r["exp38"]) for r in top15])
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("exl3", "exp38", "sqnr_gain_exl3", "outlier_counts")}, indent=2))
    print("TOP15")
    for r in top15:
        print(f"{r['delta']['sqnr_gain_exl3_db']:7.2f}dB {r['key']} "
              f"exl3 {r['exl3']['h_sqnr_db']:.2f}dB/{r['exl3']['raw_rms_rel']:.3f} "
              f"exp38 {r['exp38']['h_sqnr_db']:.2f}dB/{r['exp38']['raw_rms_rel']:.3f}")


if __name__ == "__main__":
    main()
