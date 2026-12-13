#!/usr/bin/env python3
"""Append one Stage 0 result row to results/baseline.csv from the evaluator outputs."""
import argparse
import csv
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = [
    "timestamp", "commit", "patch_set", "model", "bitrate", "head_bits", "seed",
    "cal_rows", "cal_cols", "eval_rows", "eval_len", "sc_sum_kld",
    "wt2_teacher_ppl", "wt2_student_ppl", "wt2_kld_nats", "wt2_kld_stderr",
    "decode_tps", "context", "kv_precision", "notes",
]


def load(path):
    return json.load(open(path)) if path and os.path.exists(path) else {}


def patch_set():
    env = json.load(open(os.path.join(ROOT, "results", "env.json"))) \
        if os.path.exists(os.path.join(ROOT, "results", "env.json")) else {}
    present = env.get("rdna4_flags_present", {})
    enabled = sorted(k for k, v in present.items() if v and os.environ.get(k, "0") not in ("0", ""))
    return ",".join(enabled) if enabled else "upstream-defaults"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--sc", default=None)
    ap.add_argument("--bench", default=None)
    ap.add_argument("--bitrate", required=True)
    ap.add_argument("--seed", default=os.environ.get("EVAL_SEED", "0"))
    ap.add_argument("--notes", default="")
    ap.add_argument("--csv", default=os.path.join(ROOT, "results", "baseline.csv"))
    args = ap.parse_args()

    ev = load(args.eval)
    sc = load(args.sc)
    bench = load(args.bench)
    sc_sum = sum(r["levels"][0]["kld"] for r in sc.get("results", [])) if sc else ""

    row = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": os.environ.get("EXLLAMA_COMMIT", ""),
        "patch_set": patch_set(),
        "model": ev.get("student_model", ""),
        "bitrate": args.bitrate,
        "head_bits": os.environ.get("HEAD_BITS", ""),
        "seed": args.seed,
        "cal_rows": os.environ.get("CAL_ROWS", ""),
        "cal_cols": os.environ.get("CAL_COLS", ""),
        "eval_rows": ev.get("protocol", {}).get("rows", ""),
        "eval_len": ev.get("protocol", {}).get("length", ""),
        "sc_sum_kld": f"{sc_sum:.8f}" if isinstance(sc_sum, float) else "",
        "wt2_teacher_ppl": ev.get("wt2_teacher_ppl", ""),
        "wt2_student_ppl": ev.get("wt2_student_ppl", ""),
        "wt2_kld_nats": ev.get("wt2_kld_nats", ""),
        "wt2_kld_stderr": ev.get("wt2_kld_stderr", ""),
        "decode_tps": bench.get("decode_tps", ""),
        "context": bench.get("context", ""),
        "kv_precision": bench.get("kv_precision", ""),
        "notes": args.notes,
    }

    with open(args.csv, "r", newline="") as f:
        first_line = f.readline().strip()
        f.seek(0)
        existing = list(csv.DictReader(f))
    with open(args.csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if first_line != ",".join(FIELDS):
            writer.writeheader()
        writer.writerow(row)

    print("Appended:")
    print(json.dumps(row, indent=2))
    print(f"Total rows: {len(existing) + 1}")


if __name__ == "__main__":
    main()
