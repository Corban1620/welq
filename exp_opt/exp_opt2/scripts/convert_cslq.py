"""CSLQ conversion entrypoint.

Applies the conversion-side patches in-process, then hands off to the pinned
EXL3 ``convert.py`` logic.  This script does NOT start anything on import.

DO NOT RUN while another conversion is in progress.  Check with:

    ps aux | grep '[c]onvert.py'

Example (after the running stock conversion has finished):

  set -a; . ../exp_opt1/configs/baseline.env; set +a
  python scripts/convert_cslq.py --sensitivity work/sensitivity.pt \
      -i "$MODEL_HF_DIR" -o "$OUT_ROOT/Qwen3-8B_2.0bpw-cslq" \
      -w work/convert_cslq -b 2.0 -hb 6 -cr 250 -cc 2048
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import integrate  # noqa: E402

from exllamav3.conversion.convert_model import parser, prepare, main  # noqa: E402


def main_cslq():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--sensitivity", required=True)
    ap.add_argument("--share-strength", type=float, default=0.35)
    ap.add_argument("--no-global-target", action="store_true")
    ap.add_argument("--no-lattice", action="store_true",
                    help="keep stock QTIP trellis; install only ideas 1 + 3 (recommended)")
    ours, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    d = torch.load(ours.sensitivity, map_location="cpu", weights_only=False)
    target = integrate.SensitivityTable(d["per_key"])
    shared = None if ours.no_global_target else integrate.SharedSensitivity(
        target, strength=ours.share_strength)
    status = integrate.install(shared, enabled=True, lattice=not ours.no_lattice)
    print(f"CSLQ install: {status}", flush=True)

    args = parser.parse_args()
    in_args, job_state, ok, err = prepare(args)
    if not ok:
        print(f" !! Error: {err}")
        sys.exit(1)
    main(in_args, job_state)


if __name__ == "__main__":
    main_cslq()
