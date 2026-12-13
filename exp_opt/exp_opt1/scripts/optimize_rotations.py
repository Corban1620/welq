#!/usr/bin/env python3
"""Cayley-SGD optimisation of R1 (residual) and per-layer R2_l (V->O) on a BF16 model.

Weights stay frozen; only R tensors are trainable. The folded weights are computed
functionally by rot_lib.patch_for_optimisation so autograd reaches R. Fake quant is
a straight-through screening proxy; the real Stage 1 gate is the paired EXL3 eval.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

# The hub RoPE/RMSNorm kernels assume specific q/k shapes that our functional
# folded-weight forwards do not satisfy during training; use plain torch ops.
os.environ.setdefault("USE_HUB_KERNELS", "0")

# Use the plain torch RoPE: the hub kernel assumes a different q/k layout than
# the functional folded-weight forwards produce during training.
import transformers.models.qwen3.modeling_qwen3 as _qwen3_modeling  # noqa: E402


def _plain_rotary(q, k, cos, sin, unsqueeze_dim=1, **kwargs):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    def rotate_half(x):
        a, b = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-b, a), dim=-1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


_qwen3_modeling.apply_rotary_pos_emb = _plain_rotary

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rot_lib import (cayley_step, ensure_rotation_metadata,  # noqa: E402
                     init_rotations, patch_for_optimisation)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_HF_DIR"), required=True)
    ap.add_argument("--cal-dir", default=os.environ.get("ROT_CAL_DIR"), required=True)
    ap.add_argument("--rotations", default=os.environ.get("ROT_CHECKPOINT"))
    ap.add_argument("--out", default=os.environ.get("ROT_CHECKPOINT"), required=True)
    ap.add_argument("--iters", type=int, default=int(os.environ.get("ROT_ITERS", 100)))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("ROT_LR", 1.5)))
    ap.add_argument("--cayley-iters", type=int, default=int(os.environ.get("ROT_CAYLEY_ITERS", 8)))
    ap.add_argument("--fake-bits", type=int, default=int(os.environ.get("ROT_FAKE_BITS", 2)))
    ap.add_argument("--dtype", default=os.environ.get("ROT_DTYPE", "bfloat16"))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("ROT_CAL_SEED", 0)))
    ap.add_argument("--save-every", type=int, default=int(os.environ.get("ROT_SAVE_EVERY", 10)))
    ap.add_argument("--device", default=os.environ.get("ROT_DEVICE", ""),
                    help="empty = device_map auto; e.g. cuda:0 for a small proxy")
    return ap.parse_args()


def load_calibration(args):
    meta = json.load(open(os.path.join(args.cal_dir, "meta.json")))
    windows, teachers = [], []
    for i in range(meta["rows"]):
        d = torch.load(os.path.join(args.cal_dir, f"teacher_{i:05d}.pt"),
                       map_location="cpu", weights_only=True)
        windows.append(d["input_ids"])
        logits = d["logits"][:, :meta["vocab_size"]].float()
        teachers.append(torch.softmax(logits, dim=-1))
    return windows, teachers, meta


def save_rotations(path, R, args):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
               for k, v in R.items()}
    payload.update({"iters_done": args.iters_done, "lr": args.lr,
                    "fake_bits": args.fake_bits, "seed": args.seed})
    torch.save(payload, path)


def main():
    args = get_args()
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, args.dtype)
    windows, teachers, meta = load_calibration(args)
    print(f"-- Loading model {args.model} ({len(windows)} calibration windows)", flush=True)
    kwargs = dict(torch_dtype=dtype, low_cpu_mem_usage=True,
                  attn_implementation="eager", use_kernels=False)
    if args.device:
        kwargs["device_map"] = {"": args.device}
    else:
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    if args.rotations and os.path.exists(args.rotations):
        R = torch.load(args.rotations, map_location="cpu", weights_only=True)
        R = ensure_rotation_metadata({k: v for k, v in R.items()
                                      if isinstance(v, torch.Tensor)}, cfg)
        print(f"-- Resuming rotations from {args.rotations}", flush=True)
    else:
        R = init_rotations(cfg, device="cpu", seed=args.seed)
        print("-- Initialised random-Hadamard rotations", flush=True)
    R["R1"].requires_grad_(True)
    R["R2"].requires_grad_(True)

    restore = patch_for_optimisation(model, R, cfg, fake_bits=args.fake_bits)
    vocab = meta["vocab_size"]
    args.iters_done = 0

    try:
        for it in range(1, args.iters + 1):
            t0 = time.perf_counter()
            R["R1"].grad = None
            R["R2"].grad = None
            total_loss = 0.0
            for x_cpu, p_cpu in zip(windows, teachers):
                ids = x_cpu.to(model.device)
                with torch.enable_grad():
                    logits = model(input_ids=ids, use_cache=False).logits[0, :-1, :vocab]
                student = F.log_softmax(logits.float(), dim=-1)
                teacher = p_cpu.to(student.device)
                loss = F.kl_div(student, teacher, reduction="batchmean")
                loss.backward()
                total_loss += loss.item()
                del logits, student, teacher, loss, ids
                gc.collect()

            g1 = R["R1"].grad
            g2 = R["R2"].grad
            if g1 is None or g2 is None:
                raise RuntimeError("no gradient reached rotation tensors; check patching")
            cayley_step(R["R1"], g1, args.lr, args.cayley_iters)
            for li in range(R["R2"].shape[0]):
                for j in range(R["R2"].shape[1]):
                    cayley_step(R["R2"][li, j], g2[li, j], args.lr, args.cayley_iters)

            args.iters_done = it
            print(f"-- iter {it}/{args.iters}: KL {total_loss / len(windows):.6f} "
                  f"in {time.perf_counter() - t0:.1f}s", flush=True)
            if it % args.save_every == 0:
                save_rotations(args.out, R, args)
        save_rotations(args.out, R, args)
    finally:
        restore()

    print(json.dumps({"saved": args.out, "iterations": args.iters_done,
                      "lr": args.lr, "fake_bits": args.fake_bits}, indent=2))


if __name__ == "__main__":
    main()
