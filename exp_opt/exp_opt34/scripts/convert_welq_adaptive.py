"""End-to-end WELQ-Adaptive conversion + paired EXL3 evaluation (preflight-gated).

Target: Qwen4-35B-A3B at a strict 2.00 bpw network average. Will not start a
conversion unless required assets exist and no other convert.py is running.
"""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP1 = ROOT.parent / "exp_opt1"
Q4 = Path("/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b")
SRC = Q4 / "models/Qwen4-35B-A3B-BF16"
BASELINE = Q4 / "models/Qwen4-35B-A3B-EXL3-2.00bpw"
WORK = ROOT / "work/q4_35b"; WORK.mkdir(parents=True, exist_ok=True)
FB, ALPHA, TARGET_AVG = 1.4483, 0.2167, 2.00


def preflight():
    errs = []
    if not SRC.exists(): errs.append(f"unquantised BF16 source missing: {SRC}")
    elif not (SRC / "config.json").exists(): errs.append("source config.json missing")
    if not BASELINE.exists(): errs.append(f"stock EXL3 2.00bpw baseline missing: {BASELINE}")
    out = subprocess.run(["bash", "-lc", "ps -eo args | grep -E 'python.*convert[.]py' | grep -v grep | wc -l"],
                         capture_output=True, text=True).stdout.strip()
    if out and out != "0": errs.append(f"another convert.py running (count={out})")
    if not (EXP1 / ".venv/bin/python").exists(): errs.append("pinned venv missing")
    return errs


def discover_tensors():
    idx = SRC / "model.safetensors.index.json"
    if not idx.exists(): return []
    return sorted(set(json.loads(idx.read_text()).get("weight_map", {}).keys()))


def classify(key):
    k = key.lower()
    if any(t in k for t in ("q_proj", "k_proj", "v_proj", "o_proj")): return "attention"
    if "down_proj" in k: return "mlp_down"
    if "gate_proj" in k or "up_proj" in k: return "mlp_other"
    return "other"


def allocate(tensors):
    groups = {k: [t for t in tensors if classify(t) == k]
              for k in ("attention", "mlp_down", "mlp_other", "other")}
    bits = {t: 2.0 for t in tensors}
    for t in groups["attention"]: bits[t] = 2.5
    for t in groups["mlp_down"]: bits[t] = 1.5
    avg = sum(bits.values()) / max(len(bits), 1)
    while avg > TARGET_AVG and groups["attention"]:
        t = groups["attention"].pop(0); bits[t] = 2.0
        avg = sum(bits.values()) / max(len(bits), 1)
    return bits, avg, {k: len(v) for k, v in groups.items()}


def main():
    errs = preflight(); tensors = discover_tensors()
    report = dict(model=str(SRC), baseline=str(BASELINE), blockers=errs,
                  tensor_count=len(tensors), fb=FB, alpha=ALPHA)
    if not errs and tensors:
        bits, avg, groups = allocate(tensors)
        report.update(allocation=dict(groups=groups, average_bpw=avg,
                                      attention_bpw=2.5, mlp_down_bpw=1.5,
                                      within_budget=avg <= TARGET_AVG + 1e-9))
        report["conversion"] = "BLOCKED: WELQ codebook inference kernel not implemented"
        report["evaluation"] = "BLOCKED: no converted model yet"
    (WORK / "preflight.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
