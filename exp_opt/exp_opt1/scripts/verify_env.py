#!/usr/bin/env python3
"""Dump the reproducible environment: torch/ROCm, GPU, commit, RDNA4 flag availability."""
import argparse
import json
import os
import subprocess
import sys

RDNA4_FLAGS = [
    "EXL3_QKV_SLICE", "EXL3_INT8_GEMV", "EXL3_INT8_PREFILL", "EXL3_RDNA_OCC_MAX",
    "EXL3_GRAPHS", "EXL3_DEC_GROUP", "EXL3_GEMV_WMMA", "EXL3_BC_MLP_MAX_ROWS",
    "EXL3_GEMV_MAX_M", "EXL3_GDN_SUB_CHUNK", "EXL3_BC_ATTN", "EXL3_QC_STAGING",
]
SCAN_EXT = (".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".md")


def available_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) * 1024 / 1024**3, 2)
    except OSError:
        pass
    return None


def git_head(path):
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def probe_flags(path):
    found = {flag: False for flag in RDNA4_FLAGS}
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "build", "dist")]
        for name in files:
            if not name.endswith(SCAN_EXT):
                continue
            try:
                with open(os.path.join(root, name), "r", errors="ignore") as f:
                    text = f.read()
            except OSError:
                continue
            for flag in RDNA4_FLAGS:
                if not found[flag] and flag in text:
                    found[flag] = True
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exllama-dir", default=os.environ.get("EXLLAMA_DIR", ""))
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_HF_DIR", ""))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
        "ram_available_gb": available_ram_gb(),
        "exllama_dir": args.exllama_dir,
        "exllama_commit": git_head(args.exllama_dir) if args.exllama_dir else None,
        "expected_commit": os.environ.get("EXLLAMA_COMMIT"),
        "rdna4_flags_present": probe_flags(args.exllama_dir) if args.exllama_dir else {},
        "env_flags": {k: v for k, v in os.environ.items() if k.startswith("EXL3_")},
    }

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            info["devices"].append({
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "vram_total_gb": round(total / 1024**3, 2),
                "vram_free_gb": round(free / 1024**3, 2),
            })

    if args.model_dir:
        info["model_dir"] = args.model_dir
        info["model_files"] = sorted(
            f for f in os.listdir(args.model_dir)
            if f in ("config.json", "tokenizer.json", "tokenizer_config.json")
            or f.endswith(".safetensors")
        ) if os.path.isdir(args.model_dir) else []

    text = json.dumps(info, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text + "\n")

    if info["expected_commit"] and info["exllama_commit"] != info["expected_commit"]:
        print(f"WARNING: commit mismatch ({info['exllama_commit']} != {info['expected_commit']})",
              file=sys.stderr)


if __name__ == "__main__":
    main()
